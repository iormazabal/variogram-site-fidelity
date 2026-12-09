"""
agregacion_tanda3.py — agregación de la tanda 3 de producción v2.1. Bloques: distancia (R∞, instant, I1 e I2),
control positivo de σ_B (`Rinf-I1`, ambos modos) y robustez con α = 0.5 (`Rinf-I0` instant). Las referencias de
la matriz base (c = 10, α = 1) son las réplicas de la tanda 1.

Lee la caché del análisis por réplica y, en solo lectura, los datos crudos que la caché no guarda
(con la caché propia en `agregacion/tanda3_cache/`):

- **Distancia**: los **ciclos nido → nido de los viajes con recolección** (parche y carga) que terminan en
  [20 000, 50 000), con d = distancia de Chebyshev de la celda de recolección (`forage_cheb`), para T(d).
- **σ_B**: desfase realizado o_i (`desfase_reposo`); C(Δ) de la colonia (centrada) en [20 000, 50 000),
  amplitudes del fundamental (`cycles.fundamental_amplitudes`) y ajuste de la envolvente (`cycles.fit_envelope`)
  frente a la predicha (`cycles.envelope_prediction` con σ̂_W², σ̂_B², T̄ y |Λ| medidos); EB(W) en el lag Δ = T̄
  (`diagnostics.eb_at_lag`, media sobre las ventanas disjuntas de cada W); D′_i con el T_i de cada abeja y con
  el T̄ de la colonia (`fidelity.fidelity_from_positions`) en las ventanas de análisis disjuntas de
  [20 000, 50 000).

Definiciones fijadas antes de calcular (las del encabezado de cada función):
- n_max de la envolvente = número de armónicos n = 1..8 con envolvente predicha ≥ 0.01, mínimo 4 (con
  3 armónicos el ajuste de 3 parámetros es exacto); además del ajuste libre (A₀, a, b) se ajusta b
  con a fijado en la predicción (σ_W² del ANOVA) y se dan los cocientes A_n/A₁ medidos frente a los
  predichos;
- EB(W): W ∈ {600, 1200, 2400, 4800, 9600, 15 000, 30 000}; pendiente de log EB frente a log W con
  W ≥ 2400 (≈ −1 sin heterogeneidad; → 0 con meseta).

Roles: σ_B, α y T(d) son exploratorios o descriptivos.

Salida (outputs/<dataset>/agregacion/): `t3_por_replica.csv`, `t3_Td.csv`, `t3_sigma_B_por_replica.csv`,
`t3_sigma_B.csv`, `t3_o47_envolvente.csv`, `t3_alfa.csv`, `t3_contrastes.csv`, `t3_complemento.csv`,
`t3_log.txt` y figuras `fig_t3_Td.png` y `fig_t3_sigma_B.png`.

Uso:  python studies/agregacion_tanda3.py --dataset prod_v2.1 [--workers 5]
      (o python studies/agregacion_produccion.py --dataset prod_v2.1 --tanda 3)
"""

import argparse
import json
import sys
from multiprocessing import get_context

# procesos con "spawn" en todas las plataformas: el método con que se produjeron los resultados (macOS) y sin el
# riesgo de bloqueo de "fork" en un proceso con varios hilos (Linux)
Pool = get_context("spawn").Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis import agregacion as ag  # noqa: E402

T_EST, T_FIN = 20_000, 50_000
B = 250
COLS = ["bee", "start", "end", "duration", "result", "start_state", "forage_patch", "forage_cheb", "t_forage", "load"]
W_EB = (600, 1200, 2400, 4800, 9600, 15_000, 30_000)
W_EB_PEND = 2400
N_ARM_MAX, ENV_MIN, N_ARM_MIN = 8, 0.01, 4
DIST = {"instant_N1000_c8": 8, "instant_N1000": 10, "instant_N1000_c15": 15, "instant_N1000_c20": 20}
VENT_MET = ["D_mediana", "Phi_mediana", "R1_mediana", "D_frac", "Phi_frac", "R1_frac", "lambda_P", "Lambda_abs",
            "q_mismo_parche"]
LARG_MET = ["T_medio", "CV", "sigma_W2", "sigma_B2", "tau_c_renovacion", "tau_c_forma", "tau_c_espectral",
            "tau_c_espectral_degenerado", "meseta", "dos_var", "meseta_rel", "R4", "S4", "A95", "eH",
            "n_agotamientos", "n_agot_min_parche_ventana"]


def clave(t):
    return f"{t['grupo']}__{t['escenario']}__r{t['replica']}"


def plan(dataset):
    return json.loads((paths.dataset_dir(dataset) / f"plan_{dataset}.json").read_text())["tareas"]


def seleccion(man):
    """Tareas de la tanda 3 más las referencias de la tanda 1 que usa (instant: `Rinf-I0`, `Rinf-I1` y `Rinf-I2` y
    `Rk-I1` y `Rk-I2` de la matriz base)."""
    base = {("instant_N1000", e) for e in ("Rinf-I0", "Rinf-I1", "Rinf-I2", "Rk-I1", "Rk-I2")}
    return [t for t in man if t["tanda"] == 3 or (t["grupo"], t["escenario"]) in base]


# ------------------------------------------------------------------------------- caché por réplica

def fila_cache(cache, t):
    key = clave(t)
    lg = pd.read_parquet(cache / f"{key}_largas.parquet")
    lg = lg[lg.T_c == T_FIN].iloc[0]
    v = pd.read_parquet(cache / f"{key}_ventanas.parquet")
    v = v[(v.W == t["W"]) & (v.t0 >= T_EST) & (v.t0 + v.W <= T_FIN)]
    row = {"key": key, "grupo": t["grupo"], "modo": t["modo"], "esc": t["escenario"], "bloque": t["bloque"],
           "tanda": t["tanda"], "rep": t["replica"], "W": t["W"], "n_ventanas": len(v),
           "frac_sin_destino": float(v.sin_destino.mean()) if "sin_destino" in v and len(v) else np.nan}
    row.update({m: float(v[m].mean()) if m in v and len(v) else np.nan for m in VENT_MET})
    for m in LARG_MET:
        x = lg[m] if m in lg else np.nan
        row[m] = float(x) if pd.notna(x) else np.nan
    row["tau_c_forma_aplicable"] = bool(np.isfinite(row["tau_c_forma"]))
    return row


# ------------------------------------------------------------------------------- barridos (datos crudos)

def barrido_replica(job):
    """Ciclos de recolección de una réplica de la distancia (o de su referencia c = 10) para T(d), que la
    caché no guarda. Caché propia: <key>.json (escalares)."""
    raw, cache_t3, t = job
    key = clave(t)
    fj = cache_t3 / f"{key}.json"
    if fj.exists():
        return json.loads(fj.read_text())
    from analysis.cycles import completed_trips
    r = raw / t["ruta"]
    trips = pd.read_parquet(r.with_name(r.stem + "_ciclos.parquet"), columns=COLS)
    out = {"key": key}
    # ciclos de recolección para T(d)
    c = completed_trips(trips, T_EST, T_FIN)
    c = c[(c.forage_patch >= 0) & (c.load > 0)]
    out["n_ciclos_recoleccion"] = int(len(c))
    out["frac_viajes_con_recoleccion_ventana"] = float(
        ((trips.start >= T_EST) & (trips.start < T_FIN) & (trips.forage_patch >= 0) & (trips.load > 0)).sum()
        / max(1, ((trips.start >= T_EST) & (trips.start < T_FIN)).sum()))
    if len(c) >= 10:
        d, p = c.forage_cheb.to_numpy(float), c.period.to_numpy(float)
        out.update({"T_recoleccion": float(p.mean()), "d_media": float(d.mean()), "d_sd": float(d.std()),
                    "abejas_recolectoras": int(c.bee.nunique())})
        if d.std() > 0:
            sl, ic = np.polyfit(d, p, 1)
            out.update({"pendiente_intra": float(sl), "ordenada_intra": float(ic)})
    fj.write_text(json.dumps(out))
    return out


# ------------------------------------------------------------------------------- σ_B (posiciones)

def _corr_colonia(X, L, t0, W):
    from analysis.msd_lag import position_correlation
    N = X.shape[1]
    return sum(position_correlation(X[:, a:a + 125], L, t0=t0, window=W, center=True) * X[:, a:a + 125].shape[1]
               for a in range(0, N, 125)) / N


def sigma_b_replica(job):
    raw, cache_pr, cache_t3, t = job
    key = clave(t)
    fj = cache_t3 / f"{key}.json"
    if fj.exists():
        return json.loads(fj.read_text())
    from analysis.cycles import envelope_prediction, fit_envelope, fundamental_amplitudes
    from analysis.diagnostics import eb_at_lag
    from analysis.fidelity import fidelity_from_positions
    from analysis.io import leer_npz
    r = raw / t["ruta"]
    d = leer_npz(r)
    X = d["all_positions"]
    o = np.asarray(d["desfase_reposo"], float) if "desfase_reposo" in d else np.zeros(t["n_bees"])
    trips = pd.read_parquet(r.with_name(r.stem + "_ciclos.parquet"), columns=COLS)
    lg = pd.read_parquet(cache_pr / f"{key}_largas.parquet")
    lg = lg[lg.T_c == T_FIN].iloc[0]
    v = pd.read_parquet(cache_pr / f"{key}_ventanas.parquet")
    v = v[(v.W == t["W"]) & (v.t0 >= T_EST) & (v.t0 + v.W <= T_FIN)]
    Tm, sW2, sB2 = float(lg.T_medio), float(lg.sigma_W2), float(lg.sigma_B2)
    lam = float(v.Lambda_abs.mean()) if "Lambda_abs" in v else 1.0
    out = {"key": key, "o_media": float(o.mean()), "o_var": float(o.var(ddof=1)), "o_min": float(o.min()),
           "T_medio": Tm, "sigma_W2": sW2, "sigma_B2": sB2, "Lambda_abs": lam}
    # envolvente
    pr = envelope_prediction(Tm, sW2, sB2, lam)
    n = np.arange(1, N_ARM_MAX + 1)
    env = np.exp(-pr["a"] * n * Tm - pr["b"] * (n * Tm) ** 2)
    nmax = int(min(N_ARM_MAX, max(N_ARM_MIN, np.sum(env >= ENV_MIN))))
    L = int(np.ceil((N_ARM_MAX + 0.5) * Tm)) + 2
    C = _corr_colonia(X, L, T_EST, T_FIN - T_EST)
    amps_todas = fundamental_amplitudes(C, Tm, N_ARM_MAX)
    amps = amps_todas[:nmax]
    fq = fit_envelope(amps, Tm, quadratic=True)
    fe = fit_envelope(amps, Tm, quadratic=False)
    lnA = np.log(amps)
    D = n[:nmax] * Tm
    res_q = lnA - (np.log(fq["A0"]) - fq["a"] * D - fq["b"] * D ** 2)
    res_e = lnA - (np.log(fe["A0"]) - fe["a"] * D)
    # b con a fijado en la predicción: ln A_n + a_pred·nT̄ = ln A₀ − b·(nT̄)²
    cf, *_ = np.linalg.lstsq(np.c_[np.ones(nmax), -D ** 2], lnA + pr["a"] * D, rcond=None)
    rel_obs = amps[1:] / amps[0]
    rel_pred = env[1:nmax] / env[0]
    out.update({"n_max": nmax, "a_pred": pr["a"], "b_pred": pr["b"], "a_ajuste": fq["a"], "b_ajuste": fq["b"],
                "b_ajuste_a_fija": float(cf[1]), "A2_sobre_A1_obs": float(rel_obs[0]), "A2_sobre_A1_pred": float(rel_pred[0]),
                "An_sobre_A1_obs_pred": [float(x) for x in rel_obs / rel_pred], "amplitudes_8": [float(x) for x in amps_todas],
                "a_ajuste_exp": fe["a"], "rss_cuad": float(np.sum(res_q ** 2)), "rss_exp": float(np.sum(res_e ** 2)),
                "amplitudes": [float(x) for x in amps], "A0_ajuste": fq["A0"],
                "Delta_B": float(Tm ** 2 / (np.sqrt(2) * np.pi * np.sqrt(sB2))) if sB2 > 0 else np.inf,
                "tau_c": float(Tm ** 3 / (2 * np.pi ** 2 * sW2))})
    # EB(W) en Δ = T̄
    lag = int(round(Tm))
    eb = []
    for W in W_EB:
        t0s = np.arange(T_EST, T_FIN - W + 1, W)
        eb.append(float(np.mean([eb_at_lag(X, lag, int(a), W) for a in t0s])))
    out["EB"] = eb
    m = np.array(W_EB) >= W_EB_PEND
    out["EB_pendiente"] = float(np.polyfit(np.log(np.array(W_EB)[m]), np.log(np.array(eb)[m]), 1)[0])
    # D′ con T_i y con T̄ (ventanas de análisis disjuntas)
    W = t["W"]
    t0s = np.sort(v.t0.to_numpy())
    t0s = t0s[::2] if len(t0s) > 1 and t0s[1] - t0s[0] < W else t0s
    rows = []
    for a in t0s:
        f = fidelity_from_positions(X, trips, t0=int(a), window=W)
        Di, Dc = f["D_abeja_T"], f["D_colonia_T"]
        rows.append({"t0": int(a), "Di_mediana": float(np.nanmedian(Di)), "Dc_mediana": float(np.nanmedian(Dc)),
                     "Di_media": float(np.nanmean(Di)), "Dc_media": float(np.nanmean(Dc)),
                     "cache_D_mediana": float(v[v.t0 == a].D_mediana.iloc[0]) if (v.t0 == a).any() else np.nan})
    dd = pd.DataFrame(rows)
    out.update({f"{k}": float(dd[k].mean()) for k in ("Di_mediana", "Dc_mediana", "Di_media", "Dc_media")})
    out["n_ventanas_D"] = int(len(dd))
    out["max_dif_cache_D"] = float(np.nanmax(np.abs(dd.Di_mediana - dd.cache_D_mediana)))
    fj.write_text(json.dumps(out))
    return out


def envolvente_exacta(raw, t, r):
    """Envolvente predicha con la dispersión de fases exacta de los desfases realizados (en lugar de
    la gaussiana): |⟨e^{2πiΔ/T_i}⟩_i|·e^{−a_pred·Δ}, con T_i = T̄ − ⟨o⟩ + o_i y Δ = nT̄. Con N finito y
    o_i enteros tiene un piso ≈ 1/√N y una cola más pesada que la gaussiana. Devuelve los cocientes
    (A_n/A₁) medido / predicho exacto, n = 2..n_max."""
    with np.load(raw / t["ruta"]) as z:
        o = z["desfase_reposo"].astype(float)
    Ti = r["T_medio"] - o.mean() + o
    n = np.arange(1, int(r["n_max"]) + 1)
    D = n * r["T_medio"]
    env = np.abs(np.exp(2j * np.pi * D[:, None] / Ti[None, :]).mean(axis=1)) * np.exp(-r["a_pred"] * D)
    amps = np.asarray(r["amplitudes"])
    return (amps[1:] / amps[0]) / (env[1:] / env[0])


def envolvente_empirica(job):
    """Envolvente predicha con la función característica empírica de los T_i
    realizados, |(1/N)·Σ_i e^{2πiΔ/T_i}|·e^{−2π²σ_W²Δ/T̄³} (versión exacta de la que la gaussiana de
    la gaussiana es la aproximación de segundo orden), con T_i = período medio nido → nido de cada
    abeja en [20 000, 50 000) (`fidelity.bee_periods`) y σ_W² del ANOVA. Se compara con la envolvente
    medida en los mismos lags Δ = nT̄, n = 1..n_max: cocientes (A_n/A₁) medido / predicho, n = 2..n_max.
    Criterio fijado antes de calcular: la explica si |cociente − 1| ≤ 0.10 en todo n y el IC 95 % entre
    réplicas contiene 1."""
    raw, t, r = job
    from analysis.fidelity import bee_periods
    rr = raw / t["ruta"]
    trips = pd.read_parquet(rr.with_name(rr.stem + "_ciclos.parquet"), columns=COLS)
    Ti = bee_periods(trips, t["n_bees"], T_EST, T_FIN)
    Ti = Ti[np.isfinite(Ti)]
    n = np.arange(1, int(r["n_max"]) + 1)
    D = n * r["T_medio"]
    env = np.abs(np.exp(2j * np.pi * D[:, None] / Ti[None, :]).mean(axis=1)) * \
        np.exp(-2 * np.pi ** 2 * r["sigma_W2"] * D / r["T_medio"] ** 3)
    amps = np.asarray(r["amplitudes"])
    # misma proyección que la medida: C_pred(Δ) = ⟨cos(2πΔ/T_i)·e^{−2π²σ_W²Δ/T̄³}⟩_i y `fundamental_amplitudes`
    from analysis.cycles import fundamental_amplitudes
    lags = np.arange(int(np.ceil((int(r["n_max"]) + 0.5) * r["T_medio"])) + 2)
    Cp = np.cos(2 * np.pi * lags[:, None] / Ti[None, :]).mean(axis=1) * \
        np.exp(-2 * np.pi ** 2 * r["sigma_W2"] * lags / r["T_medio"] ** 3)
    ap = fundamental_amplitudes(Cp, r["T_medio"], int(r["n_max"]))
    return {"key": r["key"], "Ti_var": float(Ti.var(ddof=1)), "env_empirica": [float(x) for x in env],
            "An_sobre_A1_obs_empirica": [float(x) for x in (amps[1:] / amps[0]) / (env[1:] / env[0])],
            "An_sobre_A1_obs_proyectada": [float(x) for x in (amps[1:] / amps[0]) / (ap[1:] / ap[0])]}


# ------------------------------------------------------------------------------- tablas

def _g(rep, grupo, esc, m):
    return rep[(rep.grupo == grupo) & (rep.esc == esc)][m].to_numpy(float)


def tabla_Td(rep):
    """T(d): T̄ de recolección frente a ⟨d⟩ por réplica, c ∈ {8, 10, 15, 20};
    recta, término cuadrático y comparación con 2⟨d⟩ + 6 (instant)."""
    g = rep[rep.grupo.isin(DIST) & rep.esc.isin(["Rinf-I1", "Rinf-I2"]) & rep.T_recoleccion.notna()].copy()
    g["c"] = g.grupo.map(DIST)
    # en c = 20 con I1 no hay forrajeo de la colonia (≤ 3 abejas recolectoras, < 0.2 % de los
    # viajes): no entra en el ajuste; se lista en la tabla por c como referencia
    residual = g[(g.c == 20) & (g.esc == "Rinf-I1")]
    g = g.drop(residual.index)
    x, y = g.d_media.to_numpy(float), g.T_recoleccion.to_numpy(float)
    Xl = np.c_[np.ones_like(x), x]
    Xq = np.c_[Xl, x ** 2]
    rows = []
    for nom, Xm in (("lineal", Xl), ("cuadratico", Xq)):
        beta, rss, *_ = np.linalg.lstsq(Xm, y, rcond=None)
        res = y - Xm @ beta
        gl = len(y) - Xm.shape[1]
        s2 = float(res @ res / gl)
        cov = s2 * np.linalg.inv(Xm.T @ Xm)
        se = np.sqrt(np.diag(cov))
        tq = stats.t.ppf(0.975, gl)
        for j, nb in enumerate(["ordenada", "pendiente", "cuadratico"][:Xm.shape[1]]):
            rows.append({"modelo": nom, "coef": nb, "valor": beta[j], "ic95_inf": beta[j] - tq * se[j],
                         "ic95_sup": beta[j] + tq * se[j], "p": float(2 * stats.t.sf(abs(beta[j] / se[j]), gl)),
                         "n_replicas": len(y), "gl": gl, "rss": float(res @ res),
                         "r2": float(1 - res @ res / np.sum((y - y.mean()) ** 2))})
    por_c = g.groupby(["c", "esc"]).agg(n=("T_recoleccion", "size"), T_recoleccion=("T_recoleccion", "mean"),
                                        T_sd=("T_recoleccion", "std"), d_media=("d_media", "mean"),
                                        pendiente_intra=("pendiente_intra", "mean"),
                                        pendiente_intra_sd=("pendiente_intra", "std")).reset_index()
    if len(residual):
        por_c = pd.concat([por_c, pd.DataFrame([{
            "c": 20, "esc": "Rinf-I1 (forrajeo residual, fuera del ajuste)", "n": len(residual),
            "T_recoleccion": residual.T_recoleccion.mean(), "T_sd": residual.T_recoleccion.std(),
            "d_media": residual.d_media.mean(), "pendiente_intra": residual.pendiente_intra.mean(),
            "pendiente_intra_sd": residual.pendiente_intra.std()}])], ignore_index=True)
    por_c["T_pred_2d_mas_6"] = 2 * por_c.d_media + 6
    return pd.DataFrame(rows), por_c


def tabla_sigma_b(sb):
    rows = []
    base = {m: sb[(sb.modo == m) & (sb.j == 0)] for m in ("instant", "incremental")}
    for (modo, j), g in sb.groupby(["modo", "j"]):
        b0 = base[modo]
        s = float(g.sigma_B_imp.iloc[0])
        excess = g.sigma_B2.to_numpy() - b0.sigma_B2.mean()
        dif = g.sigma_B2.to_numpy() - b0.sigma_B2.mean() - g.o_var.to_numpy()
        ti = ag.t_una(dif) if j > 0 else {}
        wW = ag.welch(g.sigma_W2, b0.sigma_W2) if j > 0 else {}
        rat_b = g.b_ajuste_a_fija.to_numpy() / g.b_pred.to_numpy()
        tb = ag.t_una(rat_b, 1.0) if j > 0 else {}
        rat_bl = g.b_ajuste.to_numpy() / g.b_pred.to_numpy()
        tbf = ag.t_una(g.b_ajuste_a_fija.to_numpy())
        rat_a = g.a_ajuste.to_numpy() / g.a_pred.to_numpy()
        ta = ag.t_una(rat_a, 1.0)
        tb0 = ag.t_una(g.b_ajuste.to_numpy())
        dD = g.Di_media.to_numpy() - g.Dc_media.to_numpy()
        tD = ag.t_una(dD)
        cvb = np.sqrt(g.sigma_B2.to_numpy()) / g.T_medio.to_numpy()
        pred_fac = np.exp(-2 * np.pi ** 2 * cvb ** 2)
        eb30 = np.array([e[-1] for e in g.EB])
        eb30_0 = np.array([e[-1] for e in b0.EB])
        rows.append({
            "modo": modo, "j": j, "sigma_B": s, "n": len(g), "T_medio": g.T_medio.mean(),
            "o_var_realizada": g.o_var.mean(), "sigma_B2_mas_1_12": s ** 2 + 1 / 12 if s > 0 else 0.0,
            "sigma_B2_anova": g.sigma_B2.mean(), "sigma_B2_anova_sd": g.sigma_B2.std(ddof=1),
            "exceso_sobre_base": excess.mean(), "exceso_menos_o_var": dif.mean(),
            "exceso_menos_o_var_ic_inf": ti.get("ic_inf", np.nan), "exceso_menos_o_var_ic_sup": ti.get("ic_sup", np.nan),
            "p_exceso_igual_o_var": ti.get("p", np.nan),
            "sigma_W2": g.sigma_W2.mean(), "sigma_W2_menos_base": wW.get("estadistico", np.nan),
            "sigma_W2_ic_inf": wW.get("ic_inf", np.nan), "sigma_W2_ic_sup": wW.get("ic_sup", np.nan),
            "p_sigma_W2": wW.get("p", np.nan),
            "tau_c": g.tau_c.mean(), "Delta_B": g.Delta_B.mean(), "Delta_B_sobre_tau_c": (g.Delta_B / g.tau_c).mean(),
            "n_max": g.n_max.median(), "a_pred": g.a_pred.mean(), "a_ajuste": g.a_ajuste.mean(),
            "a_ajuste_sobre_pred": rat_a.mean(), "a_ic_inf": ta.get("ic_inf", np.nan) + 1, "a_ic_sup": ta.get("ic_sup", np.nan) + 1,
            "b_pred": g.b_pred.mean(), "b_ajuste": g.b_ajuste.mean(), "b_ajuste_ic_inf": tb0["ic_inf"],
            "b_ajuste_ic_sup": tb0["ic_sup"], "p_b_ajuste_cero": tb0["p"],
            "b_a_fija": g.b_ajuste_a_fija.mean(), "b_a_fija_ic_inf": tbf["ic_inf"], "b_a_fija_ic_sup": tbf["ic_sup"],
            "p_b_a_fija_cero": tbf["p"], "b_libre_sobre_pred": rat_bl.mean() if j > 0 else np.nan,
            "A2_sobre_A1_obs": g.A2_sobre_A1_obs.mean(), "A2_sobre_A1_pred": g.A2_sobre_A1_pred.mean(),
            "An_sobre_A1_obs_pred": " ".join(f"{x:.3f}" for x in np.mean(np.array(g.An_sobre_A1_obs_pred.tolist()), 0)),
            "An_sobre_A1_obs_exacta": " ".join(f"{x:.3f}" for x in np.mean(np.array(g.An_sobre_A1_obs_exacta.tolist()), 0)),
            "b_ajuste_sobre_pred": rat_b.mean() if j > 0 else np.nan,
            "b_ic_inf": tb.get("ic_inf", np.nan) + 1 if j > 0 else np.nan,
            "b_ic_sup": tb.get("ic_sup", np.nan) + 1 if j > 0 else np.nan, "p_b_igual_pred": tb.get("p", np.nan),
            "rss_cuad": g.rss_cuad.mean(), "rss_exp": g.rss_exp.mean(),
            "EB_pendiente": g.EB_pendiente.mean(), "EB_pendiente_sd": g.EB_pendiente.std(ddof=1),
            "EB_W30000": eb30.mean(), "EB_W30000_sobre_base": eb30.mean() / eb30_0.mean(),
            "Di_media": g.Di_media.mean(), "Dc_media": g.Dc_media.mean(), "Di_mediana": g.Di_mediana.mean(),
            "Dc_mediana": g.Dc_mediana.mean(), "Di_menos_Dc": dD.mean(), "Di_menos_Dc_ic_inf": tD["ic_inf"],
            "Di_menos_Dc_ic_sup": tD["ic_sup"], "p_Di_Dc": tD["p"],
            "Dc_sobre_Di_medido": (g.Dc_media / g.Di_media).mean(), "Dc_sobre_Di_predicho": pred_fac.mean(),
            "max_dif_cache_D": g.max_dif_cache_D.max(), "Phi_frac": g.Phi_frac.mean(), "D_frac": g.D_frac.mean()})
    return pd.DataFrame(rows)


def tabla_o47(sb):
    """Por σ_B y modo: cociente (A_n/A₁) medido / predicho con la envolvente empírica, n = 2..n_max
    (media entre réplicas e IC 95 % de t), y el veredicto con el criterio de `envolvente_empirica`."""
    rows = []
    for (modo, j), g in sb.groupby(["modo", "j"]):
        R = np.array(g.An_sobre_A1_obs_empirica.tolist())
        G = np.array(g.An_sobre_A1_obs_pred.tolist())
        P = np.array(g.An_sobre_A1_obs_proyectada.tolist())
        for k in range(R.shape[1]):
            r = ag.t_una(R[:, k], 1.0)
            rp = ag.t_una(P[:, k], 1.0)
            rows.append({"modo": modo, "j": j, "sigma_B": g.sigma_B_imp.iloc[0], "n": k + 2, "replicas": len(g),
                         "cociente_empirica": R[:, k].mean(), "ic95_inf": r["ic_inf"] + 1, "ic95_sup": r["ic_sup"] + 1,
                         "p_igual_1": r["p"], "cociente_gaussiana": G[:, k].mean(),
                         "dentro_10pct": bool(abs(R[:, k].mean() - 1) <= 0.10),
                         "ic_contiene_1": bool(r["ic_inf"] + 1 <= 1 <= r["ic_sup"] + 1),
                         "cociente_proyectada": P[:, k].mean(), "proy_ic95_inf": rp["ic_inf"] + 1,
                         "proy_ic95_sup": rp["ic_sup"] + 1, "proy_dentro_10pct": bool(abs(P[:, k].mean() - 1) <= 0.10)})
    o = pd.DataFrame(rows)
    # veredicto: banda de ±10 % sobre la predicción proyectada como la medida. El criterio prefijado
    # (además, IC 95 % con 1) no discrimina: lo falla el control σ_B = 0 por desvíos sistemáticos de 1–2 %
    # con IC de ±0.001 (declarado de antemano; columna `explica_criterio_IC`)
    v = o.groupby(["modo", "j"]).apply(lambda h: bool(h.proy_dentro_10pct.all()),
                                       include_groups=False).rename("explica").reset_index()
    w = o.groupby(["modo", "j"]).apply(lambda h: bool(h.dentro_10pct.all() and h.ic_contiene_1.all()),
                                       include_groups=False).rename("explica_criterio_IC").reset_index()
    return o.merge(v, on=["modo", "j"]).merge(w, on=["modo", "j"])


def tabla_alfa(rep):
    a = rep[(rep.grupo == "instant_N1000_alfa0.5")]
    b = rep[(rep.grupo == "instant_N1000") & (rep.esc == "Rinf-I0")]
    rows = []
    for m in ("meseta_rel", "Phi_frac", "R1_frac", "D_frac", "Phi_mediana", "R1_mediana", "D_mediana", "T_medio",
              "R4", "A95"):
        w = ag.welch(a[m], b[m])
        mw = ag.mann_whitney(a[m], b[m])
        rows.append({"metrica": m, "alfa_0.5": a[m].mean(), "alfa_0.5_sd": a[m].std(ddof=1), "alfa_1": b[m].mean(),
                     "alfa_1_sd": b[m].std(ddof=1), "diferencia": w["estadistico"], "ic95_inf": w["ic_inf"],
                     "ic95_sup": w["ic_sup"], "p_welch": w["p"], "p_mann_whitney": mw["p"], "metodo_mw": mw["metodo"],
                     "n": f"{len(a)} y {len(b)}"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- contrastes y complemento

def _fila(hip, cid, rol, esc, metrica, prueba, r, n, nota, familia, modo="instant"):
    return {"hipotesis": hip, "contraste": cid, "rol": rol, "modo": modo, "escenario": esc, "metrica": metrica,
            "prueba": prueba, "n": n, "estadistico": r.get("estadistico"), "ic95_inf": r.get("ic_inf"),
            "ic95_sup": r.get("ic_sup"), "ic90_inf": r.get("ic90_inf"), "ic90_sup": r.get("ic90_sup"),
            "margen": r.get("margen"), "p": r.get("p"), "familia": familia, "nota": nota}


def contrastes_t3(rep, Td, sbt, al, o47=None):
    F = []
    # T(d)
    lin = Td[0][(Td[0].modelo == "lineal")].set_index("coef")
    cua = Td[0][(Td[0].modelo == "cuadratico")].set_index("coef")
    F.append(_fila("H1", "H1(e) T(d)", "exploratorio", "R∞ I1 e I2, c ∈ {8, 10, 15, 20}", "pendiente de T̄ frente a ⟨d⟩",
                   "mínimos cuadrados sobre réplicas (pendiente; predicha 2)",
                   {"estadistico": lin.loc["pendiente", "valor"], "ic_inf": lin.loc["pendiente", "ic95_inf"],
                    "ic_sup": lin.loc["pendiente", "ic95_sup"], "p": np.nan}, int(lin.loc["pendiente", "n_replicas"]),
                   f"ordenada {lin.loc['ordenada', 'valor']:.3f} [{lin.loc['ordenada', 'ic95_inf']:.3f}, "
                   f"{lin.loc['ordenada', 'ic95_sup']:.3f}] (predicha 6); término cuadrático "
                   f"{cua.loc['cuadratico', 'valor']:.2e} (p = {cua.loc['cuadratico', 'p']:.2g}); R² = "
                   f"{lin.loc['pendiente', 'r2']:.6f}; en c = 20 con I1 no hay forrajeo de la colonia (≤ 3 abejas "
                   f"recolectoras por réplica; fuera del ajuste)", "sin corrección"))
    # α = 0.5
    a = rep[rep.grupo == "instant_N1000_alfa0.5"]
    F.append(_fila("H1", "H1-R1 (α = 0.5)", "exploratorio", "R∞-I0, α = 0.5", "meseta_rel − 1",
                   "TOST de una muestra, ±0.01", ag.tost_una(a.meseta_rel, 0.01, 1.0), len(a),
                   "robustez de H1-C5 (decisión 19); rechaza = equivalencia establecida", "sin corrección"))
    for k, (m, lab) in enumerate((("Phi_frac", "Φ"), ("R1_frac", "R₁"), ("D_frac", "D′"))):
        x = al[al.metrica == m].iloc[0]
        F.append(_fila("H1", f"H1-R{2 + k} (α = 0.5)", "exploratorio", "R∞-I0: α = 0.5 vs α = 1",
                       f"fracción sobre q95, {lab}", "Mann–Whitney (Welch para el IC)",
                       {"estadistico": x.diferencia, "ic_inf": x.ic95_inf, "ic_sup": x.ic95_sup, "p": x.p_mann_whitney},
                       x.n, f"α = 0.5: {x['alfa_0.5']:.4f} ± {x['alfa_0.5_sd']:.4f}; α = 1: {x.alfa_1:.4f} ± "
                            f"{x.alfa_1_sd:.4f} (nivel nominal 0.05); Welch p = {x.p_welch:.2g}; {x.metodo_mw} "
                            f"(decisión 28 d)", "sin corrección"))
    # σ_B (exploratorios del dosier A2)
    for r in sbt[sbt.j > 0].itertuples():
        F.append(_fila("H1", "H1-E σ_B ANOVA", "exploratorio", f"R∞-I1, σ_B = {r.sigma_B}", "σ̂_B²(σ_B) − σ̂_B²(0) − Var(o_i)",
                       "t de una muestra (H₀: 0)", {"estadistico": r.exceso_menos_o_var, "ic_inf": r.exceso_menos_o_var_ic_inf,
                                                    "ic_sup": r.exceso_menos_o_var_ic_sup, "p": r.p_exceso_igual_o_var},
                       r.n, f"σ̂_B² = {r.sigma_B2_anova:.3f}; σ_B² + 1/12 = {r.sigma_B2_mas_1_12:.3f}; "
                            f"Var(o_i) realizada = {r.o_var_realizada:.3f}", "sin corrección", r.modo))
        F.append(_fila("H1", "H1-E σ_B envolvente", "exploratorio", f"R∞-I1, σ_B = {r.sigma_B}",
                       "b ajustado (a fijada en 2π²σ_W²/T̄³) / b predicho (2π²σ̂_B²/T̄⁴)",
                       "t de una muestra (H₀: 1)", {"estadistico": r.b_ajuste_sobre_pred, "ic_inf": r.b_ic_inf,
                                                    "ic_sup": r.b_ic_sup, "p": r.p_b_igual_pred},
                       r.n, f"ajuste libre: a/a_pred = {r.a_ajuste_sobre_pred:.3f}, b/b_pred = {r.b_libre_sobre_pred:.3f}; "
                            f"A₂/A₁ medido {r.A2_sobre_A1_obs:.3f} frente a {r.A2_sobre_A1_pred:.3f}; (A_n/A₁) medido/predicho, n = 2..n_max: "
                            f"gaussiana {r.An_sobre_A1_obs_pred}, fases exactas {r.An_sobre_A1_obs_exacta}; n_max = {r.n_max:g}",
                       "sin corrección", r.modo))
        F.append(_fila("H1", "H1-E σ_B D′", "exploratorio", f"R∞-I1, σ_B = {r.sigma_B}", "⟨D′_i(T_i)⟩ − ⟨D′_i(T̄)⟩",
                       "t de una muestra (H₀: 0)", {"estadistico": r.Di_menos_Dc, "ic_inf": r.Di_menos_Dc_ic_inf,
                                                    "ic_sup": r.Di_menos_Dc_ic_sup, "p": r.p_Di_Dc},
                       r.n, f"D′(T̄)/D′(T_i) medido {r.Dc_sobre_Di_medido:.3f}, predicho e^(−2π²CV_B²) = "
                            f"{r.Dc_sobre_Di_predicho:.3f}; pendiente de log EB(W) {r.EB_pendiente:.2f}",
                       "sin corrección", r.modo))
    if o47 is not None:
        for (modo, j), h in o47[o47.j > 0].groupby(["modo", "j"]):
            peor = h.loc[(h.cociente_proyectada - 1).abs().idxmax()]
            F.append(_fila("H1", "H1-E σ_B envolvente exacta", "exploratorio", f"R∞-I1, σ_B = {h.sigma_B.iloc[0]}",
                           "(A_n/A₁) medido / predicho con la función característica empírica de los T_i, "
                           "proyectado como la medida", "banda ±10 % en todo n = 2..n_max",
                           {"estadistico": peor.cociente_proyectada, "ic_inf": peor.proy_ic95_inf,
                            "ic_sup": peor.proy_ic95_sup, "p": np.nan}, int(peor.replicas),
                           f"{'explica' if h.explica.iloc[0] else 'no explica'} (decisión 28 c); estadístico = n más "
                           f"alejado (n = {int(peor.n)}); por n: " + ", ".join(
                               f"{int(r.n)}: {r.cociente_proyectada:.3f} [{r.proy_ic95_inf:.3f}, {r.proy_ic95_sup:.3f}]"
                               for r in h.itertuples()) + "; sin proyectar: " + ", ".join(
                               f"{r.cociente_empirica:.3f}" for r in h.itertuples()) + "; gaussiana: " + ", ".join(
                               f"{r.cociente_gaussiana:.3f}" for r in h.itertuples()), "sin corrección", modo))
    c = pd.DataFrame(F)
    c["rechaza"] = [bool(p < ag.ALFA) if (np.isfinite(p) and r == "exploratorio") else None
                    for p, r in zip(c.p.astype(float), c.rol)]
    c["correccion"] = np.where(c.rol == "exploratorio", "sin corrección (exploratorio)", "—")
    return c


PRINCIPALES_T3 = {
    "sigma_B": [("Phi_frac", True), ("D_mediana", True)], "alfa": [("Phi_frac", True), ("meseta_rel", False)],
}


def complemento_t3(rep):
    rows = []
    for (grupo, esc), g in rep[rep.tanda == 3].groupby(["grupo", "esc"]):
        bloque = g.bloque.iloc[0]
        for m, acot in PRINCIPALES_T3.get(bloque, []):
            v = g[m].to_numpy(float)
            if not np.isfinite(v).all():
                rows.append({"grupo": grupo, "configuracion": esc, "metrica": m, "n": int(np.isfinite(v).sum()),
                             "cumple": None, "nota": f"no aplicable: la métrica no existe en {int((~np.isfinite(v)).sum())}/"
                                                     f"{len(v)} réplicas"})
                continue
            r = ag.criterio_semianchura(v, acot)
            rows.append({"grupo": grupo, "configuracion": esc, "metrica": m, "acotada": acot, **r, "nota": ""})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- figuras

def figuras(rep, Td, sb, out):
    from studies.agregacion_produccion import _plt, _strip
    plt = _plt()
    rng = np.random.default_rng(0)
    cI1, cI2, cg = "#2a78d6", "#eb6834", "#8a8a8a"
    # 1. T(d)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    g = rep[rep.grupo.isin(DIST) & rep.T_recoleccion.notna()]
    for esc, col in (("Rinf-I1", cI1), ("Rinf-I2", cI2)):
        h = g[g.esc == esc]
        axs[0].plot(h.d_media, h.T_recoleccion, "o", ms=4, color=col, alpha=0.8, label=esc.replace("Rinf", "R∞"))
    lin = Td[0][Td[0].modelo == "lineal"].set_index("coef").valor
    xx = np.linspace(g.d_media.min() - 1, g.d_media.max() + 1, 10)
    axs[0].plot(xx, lin.ordenada + lin.pendiente * xx, color="#0b0b0b", lw=1, label=f"ajuste {lin.pendiente:.3f}·d + {lin.ordenada:.2f}")
    axs[0].plot(xx, 2 * xx + 6, color=cg, lw=1, ls="--", label="2⟨d⟩ + 6")
    axs[0].set_xlabel("⟨d⟩ (Chebyshev, celda de recolección)")
    axs[0].set_ylabel("T̄ de los ciclos con recolección")
    axs[0].set_title("T(d), una réplica por punto (c = 20 con I1: sin forrajeo)", fontsize=9)
    axs[0].legend(fontsize=7, frameon=False)
    res = g.T_recoleccion - (lin.ordenada + lin.pendiente * g.d_media)
    axs[1].plot(g.d_media, res, "o", ms=4, color="#0b0b0b", alpha=0.7)
    axs[1].axhline(0, color=cg, lw=0.7)
    axs[1].set_xlabel("⟨d⟩")
    axs[1].set_ylabel("residuo de la recta (pasos)")
    axs[1].set_title("residuos", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_t3_Td.png")
    plt.close(fig)
    # 2. σ_B
    fig, axs = plt.subplots(2, 3, figsize=(14, 7))
    tonos = {0: "#9ec2ef", 1: "#2a78d6", 2: "#173f73"}
    for i, modo in enumerate(("instant", "incremental")):
        for j in (0, 1, 2):
            h = sb[(sb.modo == modo) & (sb.j == j)]
            if not len(h):
                continue
            Tm = h.T_medio.mean()
            for k, r in enumerate(h.itertuples()):
                n = np.arange(1, len(r.amplitudes) + 1)
                axs[i, 0].plot(n * Tm, np.array(r.amplitudes) / r.A0_ajuste, "o", ms=2.5, color=tonos[j], alpha=0.6,
                               label=f"σ_B = {r.sigma_B_imp}" if k == 0 else None)
            nn = np.linspace(0.5, h.n_max.max() + 0.5, 50)
            D = nn * Tm
            axs[i, 0].plot(D, np.exp(-h.a_pred.mean() * D - h.b_pred.mean() * D ** 2), color=tonos[j], lw=1)
            axs[i, 1].plot(W_EB, np.mean(np.array(h.EB.tolist()), axis=0), "o-", color=tonos[j], ms=4,
                           label=f"σ_B = {h.sigma_B_imp.iloc[0]}")
        axs[i, 0].set_yscale("log")
        axs[i, 0].set_xlabel("Δ = nT̄")
        axs[i, 0].set_ylabel("A(nT̄)/A₀")
        axs[i, 0].set_title(f"{modo}: amplitud del fundamental (puntos) y envolvente predicha (líneas)", fontsize=8.5)
        axs[i, 0].legend(fontsize=7, frameon=False)
        axs[i, 1].set_xscale("log")
        axs[i, 1].set_yscale("log")
        w = np.array(W_EB, float)
        h0 = sb[(sb.modo == modo) & (sb.j == 0)]
        e0 = np.mean(np.array(h0.EB.tolist()), axis=0)
        axs[i, 1].plot(w, e0[2] * w[2] / w, color=cg, ls="--", lw=0.8, label="∝ 1/W")
        axs[i, 1].set_xlabel("W")
        axs[i, 1].set_title(f"{modo}: EB(Δ = T̄) frente a W", fontsize=9)
        axs[i, 1].legend(fontsize=7, frameon=False)
        grs = []
        for j in (0, 1, 2):
            h = sb[(sb.modo == modo) & (sb.j == j)]
            grs += [(f"T_i, σ{j}", h.Di_media), (f"T̄, σ{j}", h.Dc_media)]
        _strip(axs[i, 2], grs, [tonos[k // 2] for k in range(6)], rng)
        axs[i, 2].set_title(f"{modo}: ⟨D′_i⟩ con T_i y con T̄", fontsize=9)
        axs[i, 2].tick_params(axis="x", labelsize=7)
    fig.suptitle("Control positivo de σ_B (R∞-I1, 10 réplicas por σ_B)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_t3_sigma_B.png")
    plt.close(fig)


# ------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prod_v2.1")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--sin-figuras", action="store_true")
    a = ap.parse_args(argv)
    raw = paths.dataset_dir(a.dataset)
    cache_pr = paths.output_dir(a.dataset, "analisis") / "por_replica"
    out = paths.output_dir(a.dataset, "agregacion")
    cache_t3 = out / "tanda3_cache"
    cache_t3.mkdir(exist_ok=True)
    tasks = seleccion(plan(a.dataset))
    rep = pd.DataFrame([fila_cache(cache_pr, t) for t in tasks])
    sw = [t for t in tasks if t["grupo"] in DIST]
    sw = [t for t in sw if t["escenario"] in ("Rinf-I1", "Rinf-I2")]
    sbt = [t for t in tasks if t["bloque"] == "sigma_B"]
    with Pool(a.workers) as pool:
        bw = pd.DataFrame(pool.map(barrido_replica, [(raw, cache_t3, t) for t in sw]))
        sbr = pool.map(sigma_b_replica, [(raw, cache_pr, cache_t3, t) for t in sbt])
    rep = rep.merge(bw, on="key", how="left")
    sb = pd.DataFrame(sbr)
    meta = pd.DataFrame([{"key": clave(t), "modo": t["modo"], "j": int(t["grupo"][-1]),
                          "sigma_B_imp": t["config"]["sigma_B"]} for t in sbt])
    sb = sb.merge(meta, on="key").merge(rep[["key", "Phi_frac", "D_frac"]], on="key")
    tk = {clave(t): t for t in sbt}
    sb["An_sobre_A1_obs_exacta"] = [list(envolvente_exacta(raw, tk[r.key], r._asdict())) for r in sb.itertuples()]
    with Pool(a.workers) as pool:
        emp = pd.DataFrame(pool.map(envolvente_empirica, [(raw, tk[r.key], r._asdict()) for r in sb.itertuples()]))
    sb = sb.merge(emp, on="key")
    o47 = tabla_o47(sb)
    o47.to_csv(out / "t3_o47_envolvente.csv", index=False)
    rep.to_csv(out / "t3_por_replica.csv", index=False)
    sb.drop(columns=["amplitudes", "EB", "amplitudes_8", "An_sobre_A1_obs_pred", "An_sobre_A1_obs_exacta", "env_empirica", "An_sobre_A1_obs_empirica", "An_sobre_A1_obs_proyectada"]).assign(EB=[" ".join(f"{x:.4g}" for x in e) for e in sb.EB]) \
        .to_csv(out / "t3_sigma_B_por_replica.csv", index=False)
    Td = tabla_Td(rep)
    pd.concat([Td[0].assign(tabla="ajuste"), Td[1].assign(tabla="por_c")], ignore_index=True).to_csv(out / "t3_Td.csv", index=False)
    sbtab = tabla_sigma_b(sb)
    sbtab.to_csv(out / "t3_sigma_B.csv", index=False)
    al = tabla_alfa(rep)
    al.to_csv(out / "t3_alfa.csv", index=False)
    c = contrastes_t3(rep, Td, sbtab, al, o47)
    c.to_csv(out / "t3_contrastes.csv", index=False)
    cp = complemento_t3(rep)
    cp.to_csv(out / "t3_complemento.csv", index=False)
    if not a.sin_figuras:
        figuras(rep, Td, sb, out)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_colwidth", 90)
    log = [f"Agregación de la tanda 3 ({a.dataset}): {int((rep.tanda == 3).sum())} réplicas de la tanda 3 y "
           f"{int((rep.tanda == 1).sum())} de referencia (tanda 1).", "",
           "T(d):", Td[0].round(5).to_string(index=False), Td[1].round(4).to_string(index=False), "",
           "σ_B:", sbtab.round(4).T.to_string(), "", "α = 0.5:", al.round(4).to_string(index=False), "",
           "Contrastes:", c[["contraste", "rol", "modo", "escenario", "estadistico", "ic95_inf", "ic95_sup", "ic90_inf",
                             "ic90_sup", "p", "rechaza"]].to_string(index=False), "",
           "Notas:", c[["contraste", "nota"]].to_string(index=False), "",
           "Regla de complemento:", cp.round(4).to_string(index=False), "",
           "O47, envolvente con la función característica empírica de los T_i (decisión 28 c):",
           o47.round(4).to_string(index=False), "",
           f"Comprobaciones: D′ con T_i = caché (máx |dif| = {sb.max_dif_cache_D.max():.2e})"]
    (out / "t3_log.txt").write_text("\n".join(log) + "\n")
    print(f"tanda 3: tablas y figuras en {out}")


if __name__ == "__main__":
    main()
