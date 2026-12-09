"""
por_replica.py — análisis de una réplica del piloto o de la producción v2.1. Es independiente entre réplicas (se paraleliza por réplica:
`run_analysis.py`); la agregación entre réplicas va aparte (`studies/wp9_piloto_resumen.py` en
el piloto).

`analizar(ruta, opciones, k, rep, escenario)` devuelve (ventanas, largas, arreglos):

- **ventanas** de W ∈ `opciones.ventanas`, desplazadas W/2, sobre [0, T): D′_i (M4, T̄_i nido →
  nido de los períodos que terminan en la ventana, variante por abeja), Φ_i y R₁,i (firma
  estática, ρ > 2) de la trayectoria y del **nulo de individuo intercambiable**
  (`analysis/exchangeable.py`) de la misma réplica y ventana, con w de la colonia y |Σ w_j ê_j|²;
  umbral = cuantil q del nulo sobre las abejas de la ventana (q ∈ `opciones.cuantiles`; 0.95 es
  el principal, columnas `D_q95`, `D_frac`, …; los demás, `D_q90`, `D_frac_q90`, …) y fracción
  de abejas sobre él; **medidas por ciclo** de los viajes que salen en la ventana: Λ (|Λ|, arg,
  λ_P = Re Λ), λ₁ con la celda real, κ y la fracción de viajes consecutivos al mismo parche
  (`q_mismo_parche`); reparto por parche dominante. Sin nulo: `C-b`, `C-b-E`, la geometría `legacy`
  (la rotación no es exacta) y las ventanas sin viajes con destino (`sin_destino`);
- **ventana larga** [t_est, T_c), T_c ∈ `opciones.trunc`: T̄, σ_W², σ_B² (ANOVA), τ_c (renovación,
  función característica, forma completa de C y semianchura espectral; solo I1 e I2 con recursos
  infinitos), meseta del MSD en [2T̄, 4T̄) y 2⟨Var_i⟩, R_k y S₄, A₉₅ y e^H con igual esfuerzo
  (hipergeométrica multivariada sobre las cuentas del mapa), pico/fondo y concentración de la
  línea de la presencia en el parche dominante (Welch, nperseg de §9.1; recursos infinitos),
  agotamientos por parche (recursos finitos); con el último T_c, la comprobación del piso angular;
- ΔS∪(M) por abeja con los primeros `n_viajes_ds` viajes desde t_est.

Con submuestra de posiciones (`tracked_bees`), las métricas por abeja usan las abejas guardadas
(viajes reasignados a su columna) y w sale de los viajes de toda la colonia.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import exchangeable as ex
from analysis.cycles import (anova_components, completed_trips, directional_eigenvalue, fit_correlation,
                             patch_persistence, spectral_halfwidth, tau_c_characteristic, tau_c_renewal)
from analysis.fidelity import bee_periods, fidelity_index, required_max_lag, static_signature
from analysis.msd_lag import position_correlation, tamsd, window_starts
from analysis.spatial_v2 import (angular_moments, angular_moments_map, new_cells, occupancy_concentration,
                                 occupancy_concentration_map, occupancy_map)
from analysis.spectrum import band_power, peak_statistic, welch
from model.flower_patch import FlowerPatch

SEED0 = 2026_09_30
SIN_NULO = ("C-b", "C-b-E")
BLOQUE = 125      # abejas por bloque en la ventana larga (memoria)
COLS_VIAJES = ["bee", "start", "end", "duration", "result", "start_state", "target_patch", "forage_patch", "forage_x",
               "forage_y", "t_forage", "load"]


@dataclass(frozen=True)
class Opciones:
    ventanas: tuple                       # W a analizar
    trunc: tuple                          # fines T_c de la ventana larga
    t_est: int = 20_000                   # inicio de la ventana larga (estacionaria en R∞)
    cuantiles: tuple = (0.95,)            # umbrales del nulo; 0.95 es el principal
    n_eq: int = 1_000_000                 # igual esfuerzo: posiciones fuera del nido
    n_rep_eq: int = 5
    n_viajes_ds: int = 50
    nperseg: dict = field(default_factory=lambda: {"instant": 512, "incremental": 1024})


def _qtag(q):
    return "" if q == 0.95 else f"_q{int(round(100 * q))}"


def _bloques(N):
    return [slice(a, min(a + BLOQUE, N)) for a in range(0, N, BLOQUE)]


def _media_bloques(fn, X):
    """Promedio sobre abejas de fn(X[:, bloque]) (fn devuelve el promedio del bloque)."""
    N = X.shape[1]
    return sum(fn(X[:, b]) * (b.stop - b.start) for b in _bloques(N)) / N


def _presence(X, cells):
    """(W, n, 2) int8: x = 1 si la abeja está en alguna celda del parche (serie de presencia)."""
    c = np.asarray(cells, np.int64)
    lo = c.min(axis=0)
    grid = np.zeros(tuple(c.max(axis=0) - lo + 3), bool)
    grid[c[:, 0] - lo[0] + 1, c[:, 1] - lo[1] + 1] = True
    ix = np.clip(X[..., 0].astype(np.int64) - lo[0] + 1, 0, grid.shape[0] - 1)
    iy = np.clip(X[..., 1].astype(np.int64) - lo[1] + 1, 0, grid.shape[1] - 1)
    Y = np.zeros(X.shape[:2] + (2,), np.int8)
    Y[..., 0] = grid[ix, iy]
    return Y


def _periods(trips):
    """Tabla de períodos nido → nido (completed_trips) ordenada por el fin del período."""
    c = completed_trips(trips)
    end = (c.start + c.period).to_numpy(np.int64)
    o = np.argsort(end, kind="stable")
    return {"end": end[o], "bee": c.bee.to_numpy(np.int64)[o], "period": c.period.to_numpy(float)[o]}


def _periods_in(P, t0, t1, N):
    """T̄ de la colonia y T̄_i (media de los períodos que terminan en [t0, t1)); = bee_periods."""
    a, b = np.searchsorted(P["end"], [t0, t1])
    bee, per = P["bee"][a:b], P["period"][a:b]
    n = np.bincount(bee, minlength=N)
    with np.errstate(invalid="ignore", divide="ignore"):
        Tb = np.bincount(bee, weights=per, minlength=N) / n
    return (float(per.mean()) if per.size else float("nan")), np.where(n > 0, Tb, np.nan), per, bee


def _sw_e2(w, centers):
    e = np.array([np.array(c, float) / np.hypot(*c) for c in centers])
    return float(np.sum((np.asarray(w)[:, None] * e).sum(axis=0) ** 2))


def _dominant_dest(tw, N):
    """Parche de destino más frecuente de cada abeja entre los viajes dados (−1 sin destino)."""
    d = ex.trip_destination(tw)
    ok = d >= 0
    cnt = np.zeros((N, 4), np.int64)
    np.add.at(cnt, (tw.bee.to_numpy()[ok], d[ok]), 1)
    dom = cnt.argmax(axis=1)
    return np.where(cnt.sum(axis=1) > 0, dom, -1)


# --- transición desde t = 0: bloques de viajes ---------------------------------------

B_TRANSICION = (250, 1000)        # viajes por bloque (250 = N/4: el principal; 1000 como control)
T_TRANSICION = 10_000             # los bloques se calculan desde t = 0 hasta aquí


def bloques_transicion(X, trips, B, t_max) -> pd.DataFrame:
    """Viajes que salen en [0, t_max) y llegan antes de t_max, ordenados por salida, en bloques de
    B: fracción de viajes informados y R₄, S₄ de sus posiciones fuera del nido (ρ > 2)."""
    from analysis.spatial_v2 import _trip_samples
    t = trips[(trips.start < t_max) & (trips.end >= 0) & (trips.end < min(t_max, X.shape[0]))]
    t = t.sort_values("start", kind="stable").reset_index(drop=True)
    rows = []
    for b in range(len(t) // B):
        g = t.iloc[b * B:(b + 1) * B]
        _, _, _, xy = _trip_samples(X, g)
        am = angular_moments(xy)
        rows.append({"B": B, "bloque": b, "t_ini": int(g.start.min()), "t_fin": int(g.start.max()),
                     "t_centro": float(g.start.median()),
                     "frac_informados": float((g.start_state == "searching informed").mean()),
                     "R4": float(am["R"][3]), "S4": am["S4"]})
    return pd.DataFrame(rows)


def ventanas(X, trips, P, centers, con_nulo, k, rep, W, T, margen, cuantiles, trips_colonia=None, starts=None):
    """Tabla por ventana y arreglos (n_ventanas, N) por abeja (trayectoria y nulo), alineados
    con `t0` (NaN donde no se calcula). `trips_colonia`: viajes de toda la colonia para w (con
    submuestra); por defecto, los mismos `trips`. `starts`: inicios de las ventanas (por defecto,
    cada W/2 sobre [0, T); otros inicios, p. ej. alineados a un agotamiento)."""
    N = X.shape[1]
    starts = window_starts(T, W, W // 2) if starts is None else np.asarray(starts, np.int64)
    tstart = trips.start.to_numpy()
    o = np.argsort(tstart, kind="stable")
    ts = trips.iloc[o].reset_index(drop=True)
    tss = tstart[o]
    rows, arrs = [], {n: [] for n in ("D", "Phi", "R1", "Dn", "Phin", "R1n", "dom")}
    for t0 in starts:
        t0 = int(t0)
        Tc, Tb, _, _ = _periods_in(P, t0, t0 + W, N)
        row = {"t0": int(t0), "W": W, "T_colonia": Tc}
        a, b = np.searchsorted(tss, [t0 - margen, t0 + W])
        tw = ts.iloc[a:b]
        tin = tw[tw.start >= t0]
        dom = _dominant_dest(tin, N)
        nan = np.full(N, np.nan)
        cur = {"D": nan, "Phi": nan, "R1": nan, "Dn": nan, "Phin": nan, "R1n": nan, "dom": dom}
        if not np.isfinite(Tc):
            rows.append(row)
            for n in arrs:
                arrs[n].append(cur[n])
            continue
        ml = min(W - 1, required_max_lag(np.r_[Tc, Tb]))
        D = fidelity_index(tamsd(X, ml, t0=t0, window=W, per_bee=True), Tb)
        s = static_signature(X, t0=t0, window=W)
        vals = {"D": D, "Phi": s["Phi"], "R1": s["R1"]}
        for st, v in vals.items():
            row[f"{st}_mediana"] = float(np.nanmedian(v))
        row["n_validas"] = int(np.isfinite(D).sum())
        try:                                       # medidas por ciclo
            de = directional_eigenvalue(tin, centers, T_mean=Tc)
            row.update({"Lambda_abs": de.get("abs_Lambda", np.nan), "Lambda_arg": de.get("arg_Lambda", np.nan),
                        "lambda_P": de.get("lambda_P", np.nan),
                        "lambda_1": float(de["lambda_n"][0]) if "lambda_n" in de else np.nan,
                        "kappa_directo": de.get("kappa_directo", np.nan)})
            row["q_mismo_parche"] = patch_persistence(tin)["q"]
        except Exception:
            pass
        for j in range(4):
            row[f"frac_dom_{j}"] = float(np.mean(dom == j))
        tdest = tin if trips_colonia is None else trips_colonia[(trips_colonia.start >= t0) &
                                                                 (trips_colonia.start < t0 + W)]
        row["sin_destino"] = not bool((ex.trip_destination(tdest) >= 0).any())
        if con_nulo and not row["sin_destino"]:
            rng = np.random.default_rng(np.random.SeedSequence([SEED0, k, rep, W, t0]))
            w = None if trips_colonia is None else ex.colony_allocation(tdest, t0, t0 + W, len(centers))
            nul = ex.exchangeable_null(X, tw, rng, centers, t0=t0, window=W, w=w)
            Xn = nul["X"]
            Dn = fidelity_index(tamsd(Xn, ml, per_bee=True), Tb)
            sn = static_signature(Xn)
            nvals = {"D": Dn, "Phi": sn["Phi"], "R1": sn["R1"]}
            row.update({f"w{j}": float(nul["w"][j]) for j in range(4)})
            row["Sw_e2"] = _sw_e2(nul["w"], centers)
            for st in vals:
                v = vals[st][np.isfinite(vals[st])]
                for q_ in cuantiles:
                    q = float(np.nanquantile(nvals[st], q_))
                    tag = _qtag(q_)
                    row[f"{st}_q{int(round(100 * q_))}"] = q
                    row[f"{st}_frac{tag}"] = float(np.mean(v > q)) if v.size else np.nan
                    if q_ == 0.95:                 # resuelto por parche dominante (Rk)
                        for j in range(4):
                            m = (dom == j) & np.isfinite(vals[st])
                            row[f"{st}_frac_p{j}"] = float(np.mean(vals[st][m] > q)) if m.any() else np.nan
                row[f"{st}_nulo_mediana"] = float(np.nanmedian(nvals[st]))
            cur.update({"Dn": Dn, "Phin": sn["Phi"], "R1n": sn["R1"]})
        cur.update({"D": D, "Phi": s["Phi"], "R1": s["R1"]})
        for n in arrs:
            arrs[n].append(cur[n])
        rows.append(row)
    return pd.DataFrame(rows), {n: np.array(v, np.float32) for n, v in arrs.items()}


def largas(X, trips, P, ev, centers, cells, esc, modo, finito, k, rep, Tc_end, op, ultimo, entregado=None,
           trips_all=None, fpp=None):
    """Métricas de la ventana larga [t_est, Tc_end)."""
    N = X.shape[1]
    T_EST = op.t_est
    Wl = Tc_end - T_EST
    out = {"T_c": Tc_end}
    Tm, _, per, bee = _periods_in(P, T_EST, Tc_end, N)
    an = anova_components(per, bee)
    out.update({"T_medio": Tm, "sigma": float(per.std()), "CV": float(per.std() / Tm), "sigma_W2": an["sigma_W2"],
                "sigma_B2": an["sigma_B2"], "n_periodos": int(per.size),
                "tau_c_renovacion": tau_c_renewal(Tm, an["sigma_W2"]), "tau_c_caracteristica": tau_c_characteristic(per)})
    Ti = int(round(Tm))
    ml = min(Wl - 1, 4 * Ti + 10)
    msd = _media_bloques(lambda x: tamsd(x, ml, t0=T_EST, window=Wl), X)
    xw = X[T_EST:Tc_end]
    var2 = 0.0
    for a in range(0, N, 100):                          # 2⟨Var_i⟩ por bloques (memoria)
        xc = xw[:, a:a + 100].astype(float)
        var2 += float(xc.var(axis=0).sum())
    out.update({"meseta": float(msd[2 * Ti:4 * Ti].mean()), "dos_var": 2 * var2 / N})
    out["meseta_rel"] = out["meseta"] / out["dos_var"]
    if not finito and esc in ("Rinf-I1", "Rinf-I2"):    # τ_c (solo con fidelidad en R∞)
        Lc = min(Wl - 1, int(25 * Tm))
        Cc = _media_bloques(lambda x: position_correlation(x, Lc, t0=T_EST, window=Wl, center=True), X)
        fc = fit_correlation(Cc, Tm)
        sh = spectral_halfwidth(X, Tm, t0=T_EST, window=Wl)
        out.update({"tau_c_forma": fc["tau_c"], "tau_c_forma_ok": fc["success"], "tau_c_espectral": sh["tau_c"],
                    "tau_c_espectral_ok": sh["success"], "tau_c_espectral_degenerado": sh["degenerado"],
                    "periodo_forma": fc["period"]})
        if ultimo:                                       # piso angular del destino disperso
            tau = out["tau_c_renovacion"]
            # cola de Ĉ en [10τ_c, 20τ_c]; con ciclo determinista (σ_W = 0, legacy) τ_c = ∞: la
            # segunda mitad de la ventana
            lo_, hi_ = (int(10 * tau), int(20 * tau)) if np.isfinite(tau) else (Wl // 2, Wl - 1)
            hi_ = min(Wl - 1, hi_)
            lo_ = min(lo_, hi_ - 1)
            Cu = _media_bloques(lambda x: position_correlation(x, hi_, t0=T_EST, window=Wl), X)
            parts = [static_signature(X[:, b], rho_min=-np.inf, t0=T_EST, window=Wl) for b in _bloques(N)]
            sa = {kk: np.concatenate([q[kk] for q in parts]) for kk in ("Phi", "r_media", "r2_media")}
            Cinf_tail = float(Cu[lo_:hi_].mean())
            Cinf_r = float(np.mean(np.sum(sa["r_media"] ** 2, axis=1)))
            tw = trips[(trips.start >= T_EST) & (trips.start < Tc_end)]
            de = directional_eigenvalue(tw, centers, T_mean=Tm)
            o = {"C0": float(Cu[0]), "Cinf_cola": Cinf_tail, "Cinf_rmedia": Cinf_r,
                 "Finf_cola": Cinf_tail / Cu[0], "Phi_todas_colonia": float(np.sum(np.sum(sa["r_media"] ** 2, 1)) /
                                                                            np.sum(sa["r2_media"])),
                 "Phi_todas_mediana": float(np.nanmedian(sa["Phi"])), "kappa_directo": de.get("kappa_directo", np.nan),
                 "kappa_ajuste": de.get("kappa", np.nan), "Lambda_abs": de.get("abs_Lambda", np.nan), "lags_cola": f"{lo_}-{hi_}"}
            for lab, ci in (("cola", Cinf_tail), ("rmedia", Cinf_r)):
                f = (Cu[:Ti + 4] - ci) / (Cu[0] - ci)
                o[f"Fosc_T_{lab}"] = float(f[Ti])
                o[f"Fosc_maxT3_{lab}"] = float(f[Ti - 3:Ti + 4].max())
                o[f"Fosc_lagmax_{lab}"] = int(Ti - 3 + np.argmax(f[Ti - 3:Ti + 4]))
            out.update({f"O32_{kk}": v for kk, v in o.items()})
    # espacio: R_k, S₄, A₉₅, e^H
    half = int(np.abs(xw).max())
    occ = {"counts": sum(occupancy_map(X[:, b], T_EST, Tc_end, half=half)["counts"] for b in _bloques(N)),
           "origin": -half}
    am = angular_moments_map(occ)
    out.update({"R1_ang": float(am["R"][0]), "R2_ang": float(am["R"][1]), "R4": float(am["R"][3]), "S4": am["S4"]})
    raw = occupancy_concentration_map(occ)
    out.update({"A95_bruto": raw["A95"], "eH_bruto": raw["eH"], "n_fuera": raw["n"]})
    ij = np.argwhere(occ["counts"] > 0)
    pts = ij + occ["origin"]
    cnt = occ["counts"][ij[:, 0], ij[:, 1]].astype(np.int64)
    fuera = np.hypot(pts[:, 0], pts[:, 1]) > 2
    pts, cnt = pts[fuera], cnt[fuera]
    rng = np.random.default_rng(np.random.SeedSequence([SEED0, 1, k, rep, Tc_end]))
    vals = []
    for _ in range(op.n_rep_eq):
        sub = rng.multivariate_hypergeometric(cnt, op.n_eq, method="marginals") if cnt.sum() > op.n_eq else cnt
        c = occupancy_concentration(pts, sub, rho_min=-np.inf)
        vals.append((c["A95"], c["eH"]))
    vals = np.array(vals, float)
    out.update({"A95": float(vals[:, 0].mean()), "eH": float(vals[:, 1].mean()),
                "A95_sd_sub": float(vals[:, 0].std(ddof=1)), "eH_sd_sub": float(vals[:, 1].std(ddof=1)),
                "igual_esfuerzo_ok": bool(cnt.sum() > op.n_eq)})
    # pico/fondo de la serie de presencia (§9.1)
    if esc not in SIN_NULO and not finito:
        nps = min(op.nperseg[modo], Wl)                 # solo acota en pruebas (Wl ≫ nperseg)
        hts, bps = [], []
        for j in range(4):
            h_, b_ = [], []
            for bl in _bloques(N):
                Y = _presence(xw[:, bl], cells[j])
                with np.errstate(invalid="ignore", divide="ignore"):
                    spec = welch(Y, nps, per_bee=True)
                    h_.append(peak_statistic(spec, Tm)["height"])
                b_.append(band_power(spec, 0.8 / Tm, 1.2 / Tm))
            hts.append(np.concatenate(h_))
            bps.append(np.concatenate(b_))
        hts, bps = np.array(hts), np.array(bps)
        pres = np.array([_presence(xw[::10], cells[j])[..., 0].sum(axis=0) for j in range(4)])
        dom = pres.argmax(axis=0)
        idx = np.arange(N)
        f = np.arange(nps // 2 + 1) / nps
        with np.errstate(invalid="ignore", divide="ignore"):
            out.update({"pico_fondo": float(np.nanmedian(hts[dom, idx])),
                        "concentracion_linea": float(np.nanmedian(bps[dom, idx] / bps.sum(axis=0))),
                        "nperseg": nps, "bins_banda": int(np.sum((f >= 0.8 / Tm) & (f <= 1.2 / Tm)))})
    if finito:                                           # agotamientos por parche
        ag = ev[(ev.kind == "agotamiento") & (ev.t < Tc_end)]
        out["n_agotamientos"] = int(len(ag))
        out["n_agot_min_parche"] = int(ag.groupby("patch").size().reindex(range(4), fill_value=0).min())
        agw = ag[ag.t >= T_EST]
        out["n_agot_min_parche_ventana"] = int(agw.groupby("patch").size().reindex(range(4), fill_value=0).min())
        iv = [np.diff(np.sort(g.t.to_numpy())) for _, g in ag.groupby("patch")]
        iv = np.concatenate(iv) if iv else np.zeros(0)
        out["ciclo_agotamiento_medio"] = float(iv.mean()) if iv.size else np.nan
        out["t_primer_agotamiento"] = float(ag.t.min()) if len(ag) else np.nan
    return out


def cargar(ruta: Path):
    """Posiciones, viajes, eventos y metadatos de una réplica (`.npz` + parquet)."""
    from analysis.io import leer_npz
    d = leer_npz(ruta)
    meta = {"X": d["all_positions"], "fpp": d["fieles_por_paso"], "mem": d["memoria_final_parche"],
            "T": int(d["max_steps"]), "n_bees": int(d["n_bees"]),
            "centers": [tuple(map(int, c)) for c in d["patches_centers"]], "side": int(d["patch_side"]),
            "geometria": str(d["geometria_parches"]), "finito": str(d["food_mode"]) == "finite",
            "tracked": d.get("tracked_bees"), "memoria": d.get("memoria_por_paso"),
            "entregado": d.get("entregado_acumulado")}
    meta["trips"] = pd.read_parquet(ruta.with_name(ruta.stem + "_ciclos.parquet"), columns=COLS_VIAJES)
    meta["ev"] = pd.read_parquet(ruta.with_name(ruta.stem + "_eventos.parquet"))
    return meta


def analizar(ruta: Path, op: Opciones, k: int, rep: int, esc: str, modo: str, T: int = None):
    """Análisis de una réplica: (tabla de ventanas, tabla de la ventana larga, arreglos por
    abeja). `T` (por defecto el de la réplica) acota el análisis a [0, T)."""
    m = cargar(Path(ruta))
    X, trips_all, ev = m["X"], m["trips"], m["ev"]
    T = m["T"] if T is None else min(T, m["T"])
    if max(op.trunc) > T:
        raise ValueError(f"T_c = {max(op.trunc)} supera T = {T}")
    N_col = m["n_bees"]
    centers = m["centers"]
    cells = [FlowerPatch._generate_cells(c, m["side"], m["geometria"]) for c in centers]
    con_nulo = esc not in SIN_NULO and m["geometria"] == "simetrica" and ex.rotation_is_exact(cells, centers)
    trips_colonia = None
    if m["tracked"] is not None and len(m["tracked"]) < N_col:      # submuestra: viajes → columnas
        col = pd.Series(np.arange(len(m["tracked"])), index=m["tracked"])
        trips = trips_all[trips_all.bee.isin(m["tracked"])].copy()
        trips["bee"] = col.reindex(trips.bee.to_numpy()).to_numpy()
        trips_colonia = trips_all
    else:
        trips = trips_all
    N = X.shape[1]
    P = _periods(trips)
    t1 = min(T, 50_600)
    _, Tb, _, _ = _periods_in(P, t1 - 600, t1, N)                    # comprobación: = bee_periods
    np.testing.assert_allclose(Tb, bee_periods(trips, N, t1 - 600, t1), rtol=0, atol=1e-12)
    s = trips.sort_values(["bee", "start"])
    g = np.diff(s.start.to_numpy())[s.bee.to_numpy()[1:] == s.bee.to_numpy()[:-1]]
    # viajes que pueden cubrir el inicio de una ventana: salen a lo sumo `margen` pasos antes
    margen = int(max(g.max(), s.groupby("bee").start.min().max())) + 1
    res, tabs = {}, []
    for W in op.ventanas:
        tab, arr = ventanas(X, trips, P, centers, con_nulo, k, rep, W, T, margen, op.cuantiles, trips_colonia)
        tabs.append(tab)
        for n, v in arr.items():
            res[f"W{W}_{n}"] = v
        res[f"W{W}_t0"] = tab.t0.to_numpy()
    win = pd.concat(tabs, ignore_index=True)
    lg = [largas(X, trips, P, ev, centers, cells, esc, modo, m["finito"], k, rep, Tc, op, Tc == op.trunc[-1],
                 m["entregado"], trips_all, m["fpp"]) for Tc in op.trunc]
    # transición desde t = 0: bloques de viajes
    trans = pd.concat([bloques_transicion(X, trips, B, min(T, T_TRANSICION)) for B in B_TRANSICION],
                      ignore_index=True)
    late = trips[(trips.start >= op.t_est) & (trips.start < T)].sort_values(["bee", "start"])
    late = late[late.groupby("bee").cumcount() < op.n_viajes_ds]
    ds = new_cells(X[:T + 1], late, "abeja")
    pick = lambda M: float(ds[M - 1]) if ds.size >= M else np.nan  # noqa: E731
    extra = {"margen": margen, "con_nulo": con_nulo, "dS_M1": pick(1), "dS_M5": pick(5), "dS_M10": pick(10),
             "dS_M50": pick(op.n_viajes_ds)}
    return win, pd.DataFrame(lg).assign(**extra), res, trans


def guardar(cache: Path, key: str, win, lg, res, trans=None):
    """Escritura atómica en la caché: el .npz (marca de réplica terminada) va al final."""
    cache.mkdir(parents=True, exist_ok=True)
    if trans is not None:
        trans.to_parquet(cache / f"{key}_transicion.parquet")
    win.to_parquet(cache / f"{key}_ventanas.parquet")
    lg.to_parquet(cache / f"{key}_largas.parquet")
    np.savez_compressed(cache / f"{key}.tmp.npz", **res)
    (cache / f"{key}.tmp.npz").rename(cache / f"{key}.npz")
