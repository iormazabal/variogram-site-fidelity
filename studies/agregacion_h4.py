"""
agregacion_h4.py — agregación de la tanda 2 de producción v2.1 (bloque de inspección; docs/DOSIER_ESTADISTICO.md A2).

Configuraciones: `Rk-I1` y `Rk-I2` instant, K ∈ {100, 220, 1000} × n_insp ∈ {0, 3, 6, 12} más la celda
de frontera K = 300, n_insp = 12 (tanda 2, 10 réplicas); (K = 1000, n_insp = 0) es la matriz base
de la tanda 1 (20 réplicas). Lee en solo lectura los datos crudos (viajes, eventos y posiciones).

Por réplica (ventana [20 000, 50 000), como el resto de la producción):
- episodios de inspección (`inspection.inspection_episodes`) y **fracción de recuperación** =
  fracción de episodios cerrados que terminan en reactivación (`inspection.recuperacion`; principal
  de `H4-P`; sensibilidad por agotamiento y en todo [0, T));
- llegadas Δ_k de los episodios (K = 1000, n_insp = 12: sin reactivación posible, n* ≈ 40), con
  las que se predice la fracción de recuperación de cada celda: P(Δ_n ≥ K + 1) (`frontier`);
- ciclo de inspección: frente al de recolección (`ciclos_inspeccion`) y ciclo medio del
  k-ésimo viaje tras el inicio del episodio (`ciclos_por_indice`);
- firmas tras el agotamiento: fidelidad alineada a cada agotamiento de un parche j (t_a en [20 600, 48 200]): ventanas
  de W = 600 (mínimo de la regla de W; resuelve la inspección, ≤ 12 × 24.6 ≈ 300
  pasos) en t_a − 600, t_a, t_a + 600 y t_a + 1200, con D′_i, Φ_i y R₁,i y el umbral q95 del nulo de
  individuo intercambiable de la misma ventana (`por_replica.ventanas`, como en la producción).
  **Cohorte** = abejas cuyo destino dominante en la ventana previa es j. Se reporta la fracción de
  la cohorte sobre el umbral (D′ y Φ), la fracción **fiel al sitio agotado** (Φ sobre el umbral y
  destino dominante j en la ventana) y la fracción de la colonia sobre el umbral.

Contrastes (un solo modo, instant):
- **`H4-P` (principal):** `Rk-I1`, K = 220, fracción de recuperación, n_insp = 12 frente a 6;
  Mann–Whitney exacta (2/C con separación completa), bilateral; prueba única (sin Holm).
- **`H4-C1` (secundario confirmatorio, jerárquico):** K = 300, n_insp = 12, observada − predicha desde
  las llegadas de K = 1000, n_insp = 12 (mismo nivel, todas las réplicas juntas); t de una muestra,
  en I1 y en I2; Holm sobre las 2. Sensibilidad: Welch de las observadas frente a las predicciones
  de cada réplica de K = 1000.
- **Exploratorios (sin corrección):** el mismo `H4-P` en `Rk-I2`; K = 100, n_insp = 6 frente a 3 (I1, I2).
- firmas tras el agotamiento y ciclo de inspección: descriptivos con IC 95 % (no tienen contraste en la tabla de §8).

Salida (outputs/<dataset>/agregacion/): `h4_por_replica.csv`, `h4_eventos_fidelidad.csv`,
`h4_frontera.csv`, `h4_contrastes.csv`, `h4_fidelidad.csv`, `h4_ciclos.csv`, `h4_ciclos_indice.csv`,
`h4_complemento.csv`, `h4_log.txt` y figuras `fig_h4_frontera.png`, `fig_h4_fidelidad.png`,
`fig_h4_ciclos.png`, `fig_h4a_rk_i2.png`. Caché por réplica en `agregacion/h4_cache/`.

Lectura de las firmas tras el agotamiento: D′, Φ y R₁ sobre el umbral = análisis previsto,
reportado tal como salió (no discrimina: sin sitio); la fracción fiel al sitio agotado = diagnóstico
de validación exploratorio; en `Rk-I2` la lectura de las firmas tras el agotamiento no aplica y se reportan como descriptivas las medianas
de D′ y la medida del sitio (columnas `rol_firmas`, `rol_sitio` de `h4_fidelidad.csv`).

Uso:  python studies/agregacion_h4.py --dataset prod_v2.1 [--workers 5]
"""

import argparse
import json
import pickle
import sys
from multiprocessing import get_context

# procesos con "spawn" en todas las plataformas: el método con que se produjeron los resultados (macOS) y sin el
# riesgo de bloqueo de "fork" en un proceso con varios hilos (Linux)
Pool = get_context("spawn").Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis import agregacion as ag  # noqa: E402
from analysis.inspection import (ciclos_inspeccion, ciclos_por_indice, frontier, inspection_episodes,  # noqa: E402
                                 n_estrella, recuperacion)

T_EST, T_FIN = 20_000, 50_000
W_A = 600
OFFSETS = (-600, 0, 600, 1200)
KS, NS = (100, 220, 300, 1000), (0, 3, 6, 12)
CELDAS = [(K, n) for K in (100, 220, 1000) for n in NS] + [(300, 12)]
K_MAX = 16
# Lectura de las firmas tras el agotamiento: las firmas sin sitio (D′, Φ, R₁)
# miden fidelidad a algún sitio, no a cuál; la medida específica del sitio cuenta los retornos que
# impone la regla (n_insp) y solo valida la implementación.
LECTURA_H4A = {
    "Rk-I1": {"rol_firmas": "preregistrado; no discrimina (desviación: sin sitio, registra la fidelidad nueva)",
              "rol_sitio": "diagnóstico de validación, exploratorio"},
    "Rk-I2": {"rol_firmas": "descriptivo; H4(a) no aplica (fracción sobre q95 ≈ 0.5 antes del agotamiento)",
              "rol_sitio": "descriptivo; H4(a) no aplica"},
}


def tareas(dataset):
    man = json.loads((paths.dataset_dir(dataset) / f"plan_{dataset}.json").read_text())["tareas"]
    return [t for t in man if t["bloque"] == "inspeccion" or
            (t["tanda"] == 1 and t["modo"] == "instant" and t["escenario"] in ("Rk-I1", "Rk-I2"))]


def clave(t):
    return f"{t['grupo']}__{t['escenario']}__r{t['replica']}"


def fidelidad_alineada(r, trips, ev, t, centers):
    """Firmas tras el agotamiento: ventanas de W_A alineadas a cada agotamiento (ver el encabezado)."""
    from analysis import exchangeable as ex
    from analysis.io import leer_npz
    from analysis.por_replica import _periods, ventanas
    from model.flower_patch import FlowerPatch
    X = leer_npz(r)["all_positions"]
    T = X.shape[0] - 1
    s = trips.sort_values(["bee", "start"])
    g = np.diff(s.start.to_numpy())[s.bee.to_numpy()[1:] == s.bee.to_numpy()[:-1]]
    margen = int(max(g.max(), s.groupby("bee").start.min().max())) + 1
    agot = ev[(ev.kind == "agotamiento") & (ev.t >= T_EST - OFFSETS[0]) & (ev.t <= T_FIN - OFFSETS[-1] - W_A)]
    agot = agot[["t", "patch"]].to_numpy()
    if not len(agot):
        return pd.DataFrame()
    starts = np.array([ta + o for ta, _ in agot for o in OFFSETS])
    cells = [FlowerPatch._generate_cells(c, int(t["config"]["patch_side"]), "simetrica") for c in centers]
    con_nulo = ex.rotation_is_exact(cells, centers)
    tab, arr = ventanas(X, trips, _periods(trips), centers, con_nulo, t["k"], t["replica"], W_A, T, margen, (0.95,),
                        starts=starts)
    rows = []
    for e, (ta, j) in enumerate(agot):
        i_pre = e * len(OFFSETS)
        coh = arr["dom"][i_pre] == j
        for m, o in enumerate(OFFSETS):
            i = i_pre + m
            row = {"key": clave(t), "t_agot": int(ta), "patch": int(j), "offset": o, "n_cohorte": int(coh.sum()),
                   "sin_destino": bool(tab.sin_destino.iloc[i])}
            for st in ("D", "Phi", "R1"):
                q = tab[f"{st}_q95"].iloc[i] if f"{st}_q95" in tab else np.nan
                v = arr[st][i]
                sobre = v > q
                row[f"{st}_q95"] = float(q)
                row[f"{st}_frac_cohorte"] = float(np.mean(sobre[coh & np.isfinite(v)])) if coh.any() else np.nan
                row[f"{st}_frac_colonia"] = float(np.mean(sobre[np.isfinite(v)]))
                if st in ("D", "Phi"):                   # trayectorias descriptivas
                    vc = v[coh & np.isfinite(v)]
                    row[f"{st}_mediana_cohorte"] = float(np.median(vc)) if vc.size else np.nan
                    row[f"{st}_mediana_colonia"] = float(np.nanmedian(v))
            phi = arr["Phi"][i]
            fiel = (phi > row["Phi_q95"]) & (arr["dom"][i] == j)
            row["sitio_frac_cohorte"] = float(np.mean(fiel[coh & np.isfinite(phi)])) if coh.any() else np.nan
            row["dom_j_frac_cohorte"] = float(np.mean(arr["dom"][i][coh] == j)) if coh.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def una(job):
    raw, cache, t = job
    key = clave(t)
    f = cache / f"{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    r = raw / t["ruta"]
    cfg = t["config"]
    cols = ["bee", "start", "end", "duration", "result", "start_state", "target_patch", "forage_patch", "forage_x",
            "forage_y", "t_forage", "load", "target_cheb"]
    trips = pd.read_parquet(r.with_name(r.stem + "_ciclos.parquet"), columns=cols)
    ev = pd.read_parquet(r.with_name(r.stem + "_eventos.parquet"))
    with np.load(r) as z:
        centers = [tuple(map(int, c)) for c in z["patches_centers"]]
    K, n = int(cfg["reactivation_period"]), int(cfg["n_insp"])
    row = {"key": key, "esc": t["escenario"], "K": K, "n_insp": n, "rep": t["replica"], "seed": t["seed"],
           "tanda": t["tanda"]}
    ag_ = ev[ev.kind == "agotamiento"]
    row["n_agot_ventana"] = int(((ag_.t >= T_EST) & (ag_.t < T_FIN)).sum())
    row["n_reactivaciones_ventana"] = int(((ev.kind == "reactivacion") & (ev.t >= T_EST) & (ev.t < T_FIN)).sum())
    out = {"fila": row, "llegadas": None, "indice": None, "eventos": None}
    if n > 0:
        ep = inspection_episodes(ev, trips)
        row.update(recuperacion(ep, T_EST, T_FIN))
        row.update({f"{k}_todo": v for k, v in recuperacion(ep, 0, T_FIN).items()
                    if k in ("frac_recuperacion", "n_episodios")})
        row.update(ciclos_inspeccion(trips, ev, T_EST, T_FIN))
        out["indice"] = ciclos_por_indice(trips, ep, T_EST, T_FIN, K_MAX)
        w = ep[(ep.t_inicio >= T_EST) & (ep.t_inicio < T_FIN) & (ep.reactivado >= 0)]
        if K == 1000 and n == 12:
            out["llegadas"] = {m: np.array([ll[m - 1] for ll in w.llegadas if len(ll) >= m]) for m in (1, 3, 6, 12)}
            for Kp in (100, 220, 300):
                for m in (3, 6, 12):
                    row[f"pred_K{Kp}_n{m}"] = frontier(w, Kp, m)
    else:
        row.update({k: v for k, v in ciclos_inspeccion(trips, ev, T_EST, T_FIN).items() if k in ("ciclo_recol", "n_recol")})
    out["eventos"] = fidelidad_alineada(r, trips, ev, t, centers)
    tmp = cache / f"{key}.tmp"
    tmp.write_bytes(pickle.dumps(out))
    tmp.rename(f)
    return out


# ------------------------------------------------------------------------------- agregación

def _g(rep, esc, K, n, m="frac_recuperacion"):
    return rep[(rep.esc == esc) & (rep.K == K) & (rep.n_insp == n)][m].to_numpy(float)


def prediccion_agrupada(lleg, esc):
    """P(Δ_n ≥ K + 1) con las llegadas de todas las réplicas de K = 1000, n_insp = 12 del nivel."""
    L = [x for x in lleg if x["esc"] == esc]
    out = {}
    for m in (1, 3, 6, 12):
        out[m] = np.concatenate([x["llegadas"][m] for x in L])
    return out


def frontera(rep, lleg):
    rows = []
    for esc in ("Rk-I1", "Rk-I2"):
        P = prediccion_agrupada(lleg, esc)
        base = rep[(rep.esc == esc) & (rep.n_insp > 0)]
        d1, ci = float(np.mean(P[1])), float(base.ciclo_insp.mean())
        for K, n in CELDAS:
            v = _g(rep, esc, K, n)
            r = ag.ic_media(v) if v.size else {"media": np.nan, "sd": np.nan, "n": 0, "semiancho": np.nan}
            pred = float(np.mean(P[n] >= K + 1)) if n > 0 else np.nan
            rows.append({"esc": esc, "K": K, "n_insp": n, "n_replicas": len(v), "obs_media": r["media"],
                         "obs_sd": r["sd"], "obs_ic95_inf": r["media"] - r["semiancho"],
                         "obs_ic95_sup": r["media"] + r["semiancho"],
                         "obs_min": float(np.min(v)) if v.size and n > 0 else np.nan,
                         "obs_max": float(np.max(v)) if v.size and n > 0 else np.nan, "pred_llegadas": pred,
                         "n_llegadas_pred": int(P[n].size) if n > 0 else 0,
                         "n_estrella": float(n_estrella(K, d1, ci)), "delta1": d1, "ciclo_insp": ci,
                         "K_equivalente_insp": K / ci, "regimen": ("n_insp > n*" if n > n_estrella(K, d1, ci) else
                                                                  "n_insp < n*") if n > 0 else "sin inspección"})
    return pd.DataFrame(rows)


def contrastes(rep, lleg):
    from studies.agregacion_produccion import _fila, dos_grupos_mw
    F = []
    for esc, rol, cid, fam in (("Rk-I1", "principal", "H4-P", "H4-P"), ("Rk-I2", "exploratorio", "H4-E1", "sin corrección")):
        a, b = _g(rep, esc, 220, 12), _g(rep, esc, 220, 6)
        F.append(_fila("H4", cid, rol, "instant", f"{esc}, K = 220: n = 12 vs 6", "fracción de recuperación",
                       "Mann–Whitney exacta, bilateral", dos_grupos_mw(a, b), f"{len(a)} y {len(b)}",
                       f"medias {a.mean():.4f} y {b.mean():.4f}; diferencia de medias (IC de Welch)", fam))
    for esc in ("Rk-I1", "Rk-I2"):
        a, b = _g(rep, esc, 100, 6), _g(rep, esc, 100, 3)
        F.append(_fila("H4", "H4-E2", "exploratorio", "instant", f"{esc}, K = 100: n = 6 vs 3",
                       "fracción de recuperación", "Mann–Whitney exacta, bilateral", dos_grupos_mw(a, b),
                       f"{len(a)} y {len(b)}", f"medias {a.mean():.4f} y {b.mean():.4f}", "sin corrección"))
    for esc in ("Rk-I1", "Rk-I2"):
        P = prediccion_agrupada(lleg, esc)
        pred = float(np.mean(P[12] >= 301))
        obs = _g(rep, esc, 300, 12)
        r = ag.t_una(obs, pred)
        prr = rep[(rep.esc == esc) & (rep.K == 1000) & (rep.n_insp == 12)].pred_K300_n12.to_numpy(float)
        w = ag.welch(obs, prr)
        F.append(_fila("H4", "H4-C1", "confirmatorio", "instant", f"{esc}, K = 300, n = 12",
                       "observada − predicha (llegadas de K = 1000, n = 12)", "t de una muestra (H₀: 0)", r,
                       len(obs), f"observada {obs.mean():.4f}, predicha {pred:.4f} ({P[12].size} episodios); "
                       f"sensibilidad Welch frente a las {len(prr)} predicciones por réplica "
                       f"({prr.mean():.4f} ± {prr.std(ddof=1):.4f}): {w['estadistico']:+.4f} "
                       f"[{w['ic_inf']:.4f}, {w['ic_sup']:.4f}], p = {w['p']:.3g}", "H4-sec-instant"))
    from studies.agregacion_produccion import corregir
    c = pd.DataFrame(F)
    c = corregir(c)
    return c


def fidelidad(evf, rep):
    m = evf.merge(rep[["key", "esc", "K", "n_insp"]], on="key")
    met = ["D_frac_cohorte", "Phi_frac_cohorte", "R1_frac_cohorte", "sitio_frac_cohorte", "dom_j_frac_cohorte",
           "D_frac_colonia", "Phi_frac_colonia", "D_mediana_cohorte", "Phi_mediana_cohorte", "D_mediana_colonia",
           "Phi_mediana_colonia"]
    por_rep = m.groupby(["esc", "K", "n_insp", "key", "offset"])[met].mean().reset_index()
    rows = []
    for (esc, K, n, o), g in por_rep.groupby(["esc", "K", "n_insp", "offset"]):
        row = {"esc": esc, "K": K, "n_insp": n, "offset": o, "n_replicas": len(g),
               "n_eventos": int(len(m[(m.esc == esc) & (m.K == K) & (m.n_insp == n) & (m.offset == o)]))}
        for x in met:
            r = ag.ic_media(g[x])
            row[x] = r["media"]
            row[f"{x}_ic95"] = r["semiancho"]
        row.update(LECTURA_H4A[esc])
        rows.append(row)
    return pd.DataFrame(rows), por_rep


def ciclos(rep):
    rows = []
    for (esc, K, n), g in rep[rep.n_insp > 0].groupby(["esc", "K", "n_insp"]):
        row = {"esc": esc, "K": K, "n_insp": n, "n_replicas": len(g)}
        for x in ("ciclo_insp", "ciclo_recol", "acortamiento", "frac_ciclo_insp_2d3", "d_insp", "d_recol"):
            r = ag.ic_media(g[x])
            row[x] = r["media"]
            row[f"{x}_ic95"] = r["semiancho"]
        rows.append(row)
    return pd.DataFrame(rows)


def complemento(rep):
    """Regla de complemento en la métrica principal del diseño de inspección (fracción de recuperación,
    índice acotado: semianchura con la cota del 80 % de s < 0.05), en cada configuración con
    inspección."""
    rows = []
    for (esc, K, n), g in rep[rep.n_insp > 0].groupby(["esc", "K", "n_insp"]):
        r = ag.criterio_semianchura(g.frac_recuperacion.to_numpy(float), True)
        rows.append({"esc": esc, "K": K, "n_insp": n, **r})
    return pd.DataFrame(rows)


def figuras(fr, fid, cyc_idx, rep, out):
    from studies.agregacion_produccion import _plt
    plt = _plt()
    col = {3: "#9ec2ef", 6: "#2a78d6", 12: "#173f73"}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, esc in zip(axs, ("Rk-I1", "Rk-I2")):
        f = fr[(fr.esc == esc) & (fr.n_insp > 0)]
        Kc = np.linspace(80, 1050, 400)
        P = f.iloc[0]
        for n in (3, 6, 12):
            g = f[(f.n_insp == n)].sort_values("K")
            ax.errorbar(g.K, g.obs_media, yerr=g.obs_media - g.obs_ic95_inf, fmt="o", color=col[n], ms=6, capsize=3,
                        label=f"observada, n_insp = {n}")
            ax.plot(g.K, g.pred_llegadas, "x", color=col[n], ms=9, mew=1.6)
            ax.axvline(P.delta1 - 1 + (n - 1) * P.ciclo_insp, color=col[n], lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xticks([100, 220, 300, 1000], ["100", "220", "300", "1000"])
        ax.set_xlabel("K (pasos)")
        ax.set_title(f"{esc}: fracción de recuperación (× = predicha por las llegadas;\n"
                     f"punteada = K en que n* = n_insp)", fontsize=8.5)
    axs[0].set_ylabel("fracción de episodios con recuperación")
    axs[0].legend(fontsize=7, frameon=False, loc="center left")
    fig.tight_layout()
    fig.savefig(out / "fig_h4_frontera.png")
    plt.close(fig)
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), sharey=True, sharex=True)
    tono = {0: "#8a8a8a", 3: "#9ec2ef", 6: "#2a78d6", 12: "#173f73"}
    for i, esc in enumerate(("Rk-I1", "Rk-I2")):
        for j, (x, nom) in enumerate((("D_frac_cohorte", "D′ sobre q95"), ("Phi_frac_cohorte", "Φ sobre q95"),
                                      ("sitio_frac_cohorte", "fiel al sitio agotado (Φ y destino j)"))):
            ax = axs[i, j]
            for K, ls in ((1000, "-"), (220, "--"), (100, ":")):
                for n in NS:
                    g = fid[(fid.esc == esc) & (fid.K == K) & (fid.n_insp == n)].sort_values("offset")
                    if len(g):
                        ax.errorbar(g.offset + W_A / 2 + (n - 6) * 8, g[x], yerr=g[f"{x}_ic95"], ls=ls,
                                    color=tono[n], marker="o", ms=3, lw=1.2, capsize=2,
                                    label=f"K = {K}, n = {n}" if (i, j) == (0, 0) else None)
            ax.axvline(0, color="#52514e", lw=0.8)
            ax.set_title(f"{esc}: cohorte del parche agotado, {nom}", fontsize=8.5)
            ax.set_ylim(-0.03, 1.03)
            if i == 1:
                ax.set_xlabel("centro de la ventana de 600 − t del agotamiento")
    axs[0, 0].legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_h4_fidelidad.png")
    plt.close(fig)
    # `Rk-I2`: trayectorias descriptivas de la mediana de D′ y de la medida del sitio
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, (x, nom) in zip(axs, (("D_mediana_cohorte", "mediana de D′ de la cohorte"),
                                  ("sitio_frac_cohorte", "fracción fiel al sitio agotado (Φ y destino j)"))):
        for K, ls in ((1000, "-"), (220, "--"), (100, ":")):
            for n in NS:
                g = fid[(fid.esc == "Rk-I2") & (fid.K == K) & (fid.n_insp == n)].sort_values("offset")
                if len(g):
                    ax.errorbar(g.offset + W_A / 2 + (n - 6) * 8, g[x], yerr=g[f"{x}_ic95"], ls=ls, color=tono[n],
                                marker="o", ms=3, lw=1.2, capsize=2, label=f"K = {K}, n = {n}")
        ax.axvline(0, color="#52514e", lw=0.8)
        ax.set_title(f"Rk-I2 (descriptivo; H4(a) no aplica): {nom}", fontsize=8.5)
        ax.set_xlabel("centro de la ventana de 600 − t del agotamiento")
    axs[0].legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_h4a_rk_i2.png")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, esc in zip(axs, ("Rk-I1", "Rk-I2")):
        for K, ls in ((1000, "-"), (220, "--"), (100, ":")):
            for n in (3, 6, 12):
                c = cyc_idx.get((esc, K, n))
                if c is not None:
                    ax.plot(np.arange(1, K_MAX + 1), c, ls=ls, color=tono[n], marker="o", ms=3,
                            label=f"K = {K}, n = {n}")
        cr = rep[(rep.esc == esc) & (rep.n_insp > 0)].ciclo_recol.mean()
        ax.axhline(cr, color="#52514e", lw=0.8, ls="--")
        ax.set_xlabel("k-ésimo viaje desde el inicio del episodio")
        ax.set_title(f"{esc}: ciclo medio (raya = ciclo de recolección informada)", fontsize=8.5)
    axs[0].set_ylabel("ciclo (pasos)")
    axs[0].legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_h4_ciclos.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prod_v2.1")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    raw = paths.dataset_dir(a.dataset)
    out = paths.output_dir(a.dataset, "agregacion")
    cache = out / "h4_cache"
    cache.mkdir(exist_ok=True)
    ts = tareas(a.dataset)
    with Pool(a.workers) as pool:
        res = pool.map(una, [(raw, cache, t) for t in ts], chunksize=1)
    rep = pd.DataFrame([r["fila"] for r in res])
    lleg = [{"esc": r["fila"]["esc"], "llegadas": r["llegadas"]} for r in res if r["llegadas"] is not None]
    evf = pd.concat([r["eventos"] for r in res if r["eventos"] is not None and len(r["eventos"])], ignore_index=True)
    idx = {}
    for (esc, K, n), g in rep[rep.n_insp > 0].groupby(["esc", "K", "n_insp"]):
        idx[(esc, K, n)] = np.nanmean([r["indice"] for r in res if r["fila"]["key"] in set(g.key)], axis=0)
    rep.to_csv(out / "h4_por_replica.csv", index=False)
    evf.to_csv(out / "h4_eventos_fidelidad.csv", index=False)
    fr = frontera(rep, lleg)
    fr.to_csv(out / "h4_frontera.csv", index=False)
    c = contrastes(rep, lleg)
    c.to_csv(out / "h4_contrastes.csv", index=False)
    fid, fid_rep = fidelidad(evf, rep)
    fid.to_csv(out / "h4_fidelidad.csv", index=False)
    cy = ciclos(rep)
    cy.to_csv(out / "h4_ciclos.csv", index=False)
    pd.DataFrame([{"esc": e, "K": K, "n_insp": n, **{f"k{k + 1}": v for k, v in enumerate(c_)}}
                  for (e, K, n), c_ in idx.items()]).to_csv(out / "h4_ciclos_indice.csv", index=False)
    cp = complemento(rep)
    cp.to_csv(out / "h4_complemento.csv", index=False)
    figuras(fr, fid, idx, rep, out)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 200)
    cols = ["contraste", "rol", "escenario", "metrica", "n", "estadistico", "ic95_inf", "ic95_sup", "p", "metodo_p",
            "p_ajustado", "rechaza", "correccion"]
    log = [f"Agregación de H4 ({a.dataset}, tanda 2 + base K = 1000, n = 0 de la tanda 1): {len(rep)} réplicas.", "",
           "Contrastes:", c[cols].to_string(index=False), "", "Notas:", c[["contraste", "escenario", "nota"]].to_string(index=False),
           "", "Frontera:", fr.round(4).to_string(index=False), "", "H4(a), fidelidad alineada al agotamiento:",
           fid.round(4).to_string(index=False), "", "H4(c), ciclos:", cy.round(4).to_string(index=False), "",
           "Regla de complemento:", cp.round(4).to_string(index=False)]
    (out / "h4_log.txt").write_text("\n".join(log) + "\n")
    print(f"{len(rep)} réplicas; tablas y figuras en {out}")


if __name__ == "__main__":
    main()
