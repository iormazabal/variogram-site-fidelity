"""
wp9_piloto_resumen.py — etapa 2 del análisis del piloto v2.1 (`studies/wp9_piloto.py --resumen`).

Lee la caché por réplica (outputs/pilot_v2.1/analisis/por_replica/) y escribe en
outputs/pilot_v2.1/analisis/:

- `metricas_replica.csv`: una fila por réplica × W × T_c con las métricas de §9.3 (las de
  ventana, promediadas sobre las ventanas contenidas en [20 000, T_c));
- `variabilidad.csv` (punto 1): media, sd, IC 95 % por configuración y métrica (W elegido,
  T_c = 100 000);
- `replicas_necesarias.csv` (punto 2): n con s y con la cota superior del 80 % de s;
- `eleccion_W.csv` (punto 3), `umbrales.csv` y `umbrales_ventana.csv` (punto 4),
  `truncado.csv` (punto 5), `sigma_B.csv` (punto 6), `o32.csv` (punto 8);
- figuras `fig_*.png` y `resumen_log.txt`.

Definiciones (declaradas a priori; las operativas que el plan no fija,
en `resumen_log.txt`).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import paths
from studies.wp9_piloto import CACHE, OUT, T_EST, TRUNC, VENTANAS, _key, _manifest

ETQ = {"Rinf-I2": "R∞-I2", "Rk-I2": "Rk-I2", "Rinf-I0": "R∞-I0", "Rinf-I1": "R∞-I1", "C-a": "C-a", "C-b": "C-b",
       "C-b-E": "C-b-E", "Rk-I1": "Rk-I1"}
ORDEN = ["Rinf-I1", "Rinf-I2", "Rinf-I0", "C-a", "C-b", "C-b-E", "Rk-I1", "Rk-I2"]
VENT_MET = ["D_mediana", "D_frac", "Phi_mediana", "Phi_frac", "R1_mediana", "R1_frac", "D_q95", "Phi_q95", "R1_q95",
            "D_nulo_mediana", "Phi_nulo_mediana", "R1_nulo_mediana", "Sw_e2", "w_max", "Lambda_abs", "lambda_1"]
LARG_MET = ["T_medio", "CV", "sigma_W2", "sigma_B2", "tau_c_renovacion", "tau_c_caracteristica", "tau_c_forma",
            "tau_c_espectral", "meseta", "dos_var", "meseta_rel", "R4", "S4", "R1_ang", "R2_ang", "A95", "eH",
            "pico_fondo", "concentracion_linea", "n_agotamientos", "n_agot_min_parche", "ciclo_agotamiento_medio"]
# métricas del punto 1 (y del 2), con si están acotadas en [0, 1] (ε = 0.05 absoluto)
PUNTO1 = [("D_frac", True), ("D_mediana", True), ("Phi_frac", True), ("Phi_mediana", True), ("R1_frac", True),
          ("R1_mediana", True), ("tau_c_forma", False), ("tau_c_espectral", False), ("R4", True), ("S4", True),
          ("meseta", False), ("meseta_rel", False), ("A95", False), ("eH", False), ("dS_M10", False),
          ("pico_fondo", False), ("concentracion_linea", True)]
COLORES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7d5fc7", "#8a8a8a"]
T_PROD = TRUNC[-1]


# --------------------------------------------------------------------------- carga

def cargar():
    filas, vent, arrays = [], [], {}
    for t in _manifest():
        key = _key(t)
        f = CACHE / f"{key}.npz"
        if not f.exists():
            raise FileNotFoundError(f"falta la réplica analizada {key}")
        info = {"modo": t["modo"], "N": t["n_bees"], "esc": t["escenario"], "rep": t["replica"], "key": key}
        v = pd.read_parquet(CACHE / f"{key}_ventanas.parquet").assign(**info)
        if {"w0", "w1", "w2", "w3"} <= set(v.columns):
            v["w_max"] = v[["w0", "w1", "w2", "w3"]].max(axis=1)
        vent.append(v)
        lg = pd.read_parquet(CACHE / f"{key}_largas.parquet").assign(**info)
        filas.append(lg)
        arrays[key] = f
    return pd.concat(filas, ignore_index=True), pd.concat(vent, ignore_index=True), arrays


def por_replica(larg, vent):
    """Una fila por réplica × W × T_c: métricas de ventana promediadas en [T_EST, T_c)."""
    out = []
    for Tc in TRUNC:
        v = vent[(vent.t0 >= T_EST) & (vent.t0 + vent.W <= Tc)]
        g = v.groupby(["modo", "N", "esc", "rep", "key", "W"])[[c for c in VENT_MET if c in v]].mean().reset_index()
        g["n_ventanas"] = v.groupby(["modo", "N", "esc", "rep", "key", "W"]).size().to_numpy()
        lt = larg[larg.T_c == Tc].drop(columns=["modo", "N", "esc", "rep"])
        out.append(g.merge(lt, on="key", how="left"))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- estadística

def ic95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return np.nan, np.nan, np.nan, n
    m, s = x.mean(), x.std(ddof=1)
    return m, s, stats.t.ppf(0.975, n - 1) * s / np.sqrt(n), n


def n_necesario(s, eps, n_max=10_000):
    if not np.isfinite(s) or not np.isfinite(eps) or eps <= 0:
        return np.nan
    if s == 0:
        return 2
    for n in range(2, n_max + 1):
        if stats.t.ppf(0.975, n - 1) * s / np.sqrt(n) <= eps:
            return n
    return np.inf


def s_cota80(s, n):
    """Cota superior del 80 % de s (χ² con n − 1 grados de libertad)."""
    return s * np.sqrt((n - 1) / stats.chi2.ppf(0.20, n - 1))


def cfg_orden(df):
    df = df.copy()
    df["_o"] = df.esc.map({e: i for i, e in enumerate(ORDEN)})
    return df.sort_values(["modo", "N", "_o"], ascending=[False, False, True]).drop(columns="_o")


# --------------------------------------------------------------------------- puntos del análisis

def eleccion_W(rep):
    """Punto 3: menor W con |Δ| < 0.02 frente al W siguiente en la mediana de D′
    y en la fracción de fieles, y cuya sd entre réplicas ya no baja (sd(W siguiente) ≥ sd(W)
    dentro de la incertidumbre de s con 5 réplicas: cociente ≥ 0.49, la raíz del cuantil 10 % de
    s₂/s₁ con 4 y 4 grados de libertad bajo igualdad)."""
    r = rep[rep.T_c == T_PROD]
    q_sd = float(np.sqrt(stats.f.ppf(0.10, 4, 4)))
    rows = []
    for (modo, N, esc), g in r.groupby(["modo", "N", "esc"]):
        if esc in ("C-b", "C-b-E"):
            continue
        Ws = list(VENTANAS[modo])
        for i, W in enumerate(Ws):
            h = g[g.W == W]
            row = {"modo": modo, "N": N, "esc": esc, "W": W}
            for m in ("D_mediana", "D_frac", "Phi_mediana", "R1_mediana"):
                row[f"{m}_media"] = h[m].mean()
                row[f"{m}_sd"] = h[m].std(ddof=1)
            if i + 1 < len(Ws):
                h2 = g[g.W == Ws[i + 1]]
                ok = True
                for m in ("D_mediana", "D_frac"):
                    d = h2[m].mean() - h[m].mean()
                    s1, s2 = h[m].std(ddof=1), h2[m].std(ddof=1)
                    row[f"{m}_delta_siguiente"] = d
                    row[f"{m}_sd_cociente"] = s2 / s1 if s1 > 0 else np.nan
                    ok &= abs(d) < 0.02 and (s1 == 0 or s2 / s1 >= q_sd)
                row["cumple"] = bool(ok)
            else:
                row["cumple"] = np.nan
            rows.append(row)
    df = cfg_orden(pd.DataFrame(rows))
    elegido = {}
    for modo in VENTANAS:
        crit = df[(df.modo == modo) & (df.N == 1000) & df.esc.isin(["Rinf-I1", "Rinf-I2"])]
        cand = [W for W in VENTANAS[modo][:-1]
                if crit[crit.W == W].cumple.fillna(False).astype(bool).all()]
        elegido[modo] = min(cand) if cand else VENTANAS[modo][-1]
    return df, elegido, q_sd


def variabilidad(rep, Wsel):
    rows = []
    r = rep[(rep.T_c == T_PROD) & (rep.W == rep.modo.map(Wsel))]
    for (modo, N, esc), g in r.groupby(["modo", "N", "esc"]):
        for m, acot in PUNTO1:
            if m not in g or g[m].isna().all():
                continue
            mu, s, hw, n = ic95(g[m])
            eps = 0.05 if acot else 0.05 * abs(mu)
            su = s_cota80(s, n)
            rows.append({"modo": modo, "N": N, "esc": esc, "metrica": m, "media": mu, "sd": s, "CV": s / abs(mu) if mu else np.nan,
                         "ic95_inf": mu - hw, "ic95_sup": mu + hw, "semiancho": hw, "n": n, "acotada": acot,
                         "eps": eps, "s_cota80": su, "n_nec": n_necesario(s, eps), "n_nec_cota80": n_necesario(su, eps)})
    return cfg_orden(pd.DataFrame(rows))


def umbrales(vent, rep, Wsel, arrays):
    """Punto 4: umbral = q95 del nulo ponderado de la misma réplica y ventana."""
    v = vent[(vent.t0 >= T_EST) & (vent.W == vent.modo.map(Wsel)) & vent.D_q95.notna()]
    rows = []
    for (modo, N, esc), g in v.groupby(["modo", "N", "esc"]):
        row = {"modo": modo, "N": N, "esc": esc, "n_ventanas": len(g)}
        for st in ("D", "Phi", "R1"):
            q = g[f"{st}_q95"]
            f = g[f"{st}_frac"]
            fr = g.groupby("rep")[f"{st}_frac"].mean()
            row.update({f"{st}_q95_media": q.mean(), f"{st}_q95_sd_ventanas": q.std(), f"{st}_q95_min": q.min(),
                        f"{st}_q95_max": q.max(), f"{st}_frac_media": f.mean(), f"{st}_frac_rep_min": fr.min(),
                        f"{st}_frac_rep_max": fr.max(), f"{st}_frac_ventana_p05": f.quantile(0.05),
                        f"{st}_frac_ventana_p95": f.quantile(0.95)})
        for j in range(4):
            row[f"w{j}_media"] = g[f"w{j}"].mean()
        row.update({"w_max_media": g.w_max.mean(), "w_max_max": g.w_max.max(), "Sw_e2_media": g.Sw_e2.mean(),
                    "Sw_e2_max": g.Sw_e2.max()})
        rows.append(row)
    tab = cfg_orden(pd.DataFrame(rows))
    # w y |Σ w_j ê_j|² por réplica (media y rango sobre ventanas)
    wr = v.groupby(["modo", "N", "esc", "rep"]).agg(
        w0=("w0", "mean"), w1=("w1", "mean"), w2=("w2", "mean"), w3=("w3", "mean"), w_max_max=("w_max", "max"),
        Sw_e2_media=("Sw_e2", "mean"), Sw_e2_min=("Sw_e2", "min"), Sw_e2_max=("Sw_e2", "max"),
        D_q95=("D_q95", "mean"), Phi_q95=("Phi_q95", "mean"), R1_q95=("R1_q95", "mean"),
        D_frac=("D_frac", "mean"), Phi_frac=("Phi_frac", "mean"), R1_frac=("R1_frac", "mean")).reset_index()
    wr = cfg_orden(wr)
    # referencias secundarias: q95 de `C-a` (abejas reales) y valle del histograma `Rinf-I1` + `C-a`
    ref = []
    for modo in VENTANAS:
        W = Wsel[modo]
        pool = {}
        for esc in ("Rinf-I1", "C-a"):
            vals = {st: [] for st in ("D", "Phi", "R1")}
            for r in range(5):
                key = f"{modo}_N1000__{esc}__r{r}"
                with np.load(arrays[key]) as z:
                    t0 = z[f"W{W}_t0"]
                    sel = t0 >= T_EST
                    for st in vals:
                        vals[st].append(z[f"W{W}_{st}"][sel[:len(z[f'W{W}_{st}'])]].ravel())
            pool[esc] = {st: np.concatenate(x) for st, x in vals.items()}
        for st in ("D", "Phi", "R1"):
            a, b = pool["Rinf-I1"][st], pool["C-a"][st]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            bins = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 201)
            h = np.histogram(np.r_[a, b], bins)[0].astype(float)
            h = np.convolve(h, np.ones(5) / 5, mode="same")
            c = 0.5 * (bins[1:] + bins[:-1])
            m = (c > np.median(b)) & (c < np.median(a))
            valle = float(c[m][np.argmin(h[m])]) if m.any() else np.nan
            ref.append({"modo": modo, "W": W, "estadistico": st, "q95_Ca_real": float(np.quantile(b, 0.95)),
                        "valle_I1_Ca": valle, "densidad_valle": float(h[m].min()) if m.any() else np.nan,
                        "frac_I1_sobre_q95Ca": float(np.mean(a > np.quantile(b, 0.95)))})
    return tab, wr, pd.DataFrame(ref)


def truncado(rep, Wsel):
    """Punto 5: métricas con T_c = 30 000, 50 000 y 100 000 (misma W, ventanas en [20 000, T_c))."""
    r = rep[rep.W == rep.modo.map(Wsel)]
    mets = [m for m, _ in PUNTO1] + ["tau_c_renovacion", "n_agotamientos", "n_agot_min_parche", "ciclo_agotamiento_medio"]
    rows = []
    for (modo, N, esc), g in r.groupby(["modo", "N", "esc"]):
        ref = g[g.T_c == T_PROD]
        for m in mets:
            if m not in g or g[m].isna().all():
                continue
            m100, s100 = ref[m].mean(), ref[m].std(ddof=1)
            for Tc in TRUNC:
                h = g[g.T_c == Tc][m]
                mu, s, hw, n = ic95(h)
                acot = dict(PUNTO1).get(m, False)
                eps = 0.05 if acot else 0.05 * abs(mu)
                rows.append({"modo": modo, "N": N, "esc": esc, "metrica": m, "T_c": Tc, "media": mu, "sd": s,
                             "semiancho": hw, "dif_vs_100k": mu - m100,
                             "dif_rel_vs_100k": (mu - m100) / abs(m100) if m100 else np.nan,
                             "dif_en_sd100k": (mu - m100) / s100 if s100 > 0 else np.nan,
                             "n_nec": n_necesario(s, eps), "n_nec_cota80": n_necesario(s_cota80(s, n), eps)})
    return cfg_orden(pd.DataFrame(rows))


def conclusiones(rep, Wsel):
    """Contrastes que definen las conclusiones del piloto, por T_c (punto 5): diferencia de
    medias entre configuraciones y su t de Welch con 5 + 5 réplicas."""
    r = rep[rep.W == rep.modo.map(Wsel)]
    pares = [("D_frac", "Rinf-I1", "C-a"), ("D_mediana", "Rinf-I1", "C-a"), ("Phi_frac", "Rinf-I1", "C-a"),
             ("R1_frac", "Rinf-I1", "C-a"), ("D_frac", "Rinf-I2", "Rinf-I0"), ("Phi_frac", "Rinf-I2", "Rinf-I0"),
             ("R4", "Rinf-I1", "C-b"), ("S4", "Rinf-I1", "C-b"), ("A95", "C-b-E", "Rinf-I1"),
             ("eH", "C-b-E", "Rinf-I1"), ("dS_M10", "C-b-E", "Rinf-I1"),
             ("pico_fondo", "Rinf-I1", "C-a"), ("concentracion_linea", "Rinf-I1", "C-a"),
             ("D_frac", "Rk-I2", "Rk-I1"), ("D_mediana", "Rk-I2", "Rk-I1"), ("Phi_frac", "Rk-I2", "Rk-I1"),
             ("R4", "Rk-I2", "Rk-I1"), ("A95", "Rk-I1", "Rk-I2"), ("meseta_rel", "Rinf-I0", "Rinf-I1"),
             ("tau_c_forma", "Rinf-I1", "Rinf-I2")]
    rows = []
    for modo in VENTANAS:
        for Tc in TRUNC:
            g = r[(r.modo == modo) & (r.N == 1000) & (r.T_c == Tc)]
            for m, a, b in pares:
                x, y = g[g.esc == a][m].dropna(), g[g.esc == b][m].dropna()
                if len(x) < 2 or len(y) < 2:
                    continue
                d = x.mean() - y.mean()
                with np.errstate(all="ignore"):
                    tt = stats.ttest_ind(x, y, equal_var=False)
                rows.append({"modo": modo, "T_c": Tc, "metrica": m, "a": a, "b": b, "media_a": x.mean(),
                             "media_b": y.mean(), "dif": d, "t_welch": tt.statistic, "p": tt.pvalue})
    return pd.DataFrame(rows)


def sigma_B(rep):
    """Punto 6a: s₁ y s₂ (Δ_B/τ_c = 2 y 0.5; Δ_B = T̄²/(√2 π σ_B); τ_c = T̄³/(2π²σ_W²)) desde
    `Rinf-I1`, N = 1000, ventana [20 000, 100 000). Como el desfase se redondea (rint), la
    varianza efectiva entre abejas es ≈ σ_B² + 1/12: se da también el parámetro que la iguala."""
    r = rep[(rep.T_c == T_PROD) & (rep.esc == "Rinf-I1") & (rep.N == 1000)].drop_duplicates("key")
    rows = []
    for modo, g in r.groupby("modo"):
        T, s2 = g.T_medio.mean(), g.sigma_W2.mean()
        tau = T ** 3 / (2 * np.pi ** 2 * s2)
        row = {"modo": modo, "T_medio": T, "T_medio_sd": g.T_medio.std(ddof=1), "sigma_W2": s2,
               "sigma_W2_sd": g.sigma_W2.std(ddof=1), "sigma_B2_anova": g.sigma_B2.mean(), "tau_c": tau}
        for lab, ratio in (("s1", 2.0), ("s2", 0.5)):
            s = T ** 2 / (np.sqrt(2) * np.pi * ratio * tau)
            row[lab] = s
            row[f"{lab}_param_redondeo"] = float(np.sqrt(max(s ** 2 - 1 / 12, 0)))
            row[f"{lab}_DeltaB"] = T ** 2 / (np.sqrt(2) * np.pi * s)
        row["o0"] = int(np.ceil(3 * row["s2"]))
        rows.append(row)
    return pd.DataFrame(rows)


def o32(larg, rep, Wsel):
    """Punto 8: F∞ frente a Φ con todas las posiciones; factor del piso frente a F_osc medido."""
    from analysis import detectability as de
    from analysis import profiles as pr
    exact = {}
    for b, modo in ((de.APIS_INSTANT, "instant"), (de.APIS_INCREMENTAL, "incremental")):
        Tg, _ = de.geometric_cv(b)
        T = int(round(Tg))
        for name, diag in (("diagonal", True), ("dispersa", False)):
            prof, per, pi, _ = pr.dispersed_cells(b, diagonal=diag)
            rr = pr.iid_destination_correlation(prof, per, pi, np.arange(0, 4 * T + 1))
            exact[(modo, name)] = {"F_osc_T": float(rr["F_osc"][T]), "F_osc_max": float(rr["F_osc"][T - 3:T + 4].max()),
                                   "Finf": rr["Cinf"] / rr["C0"]}
    r = larg[(larg.T_c == T_PROD) & (larg.esc == "Rinf-I1") & (larg.N == 1000)]
    dmed = rep[(rep.T_c == T_PROD) & (rep.esc == "Rinf-I1") & (rep.N == 1000) & (rep.W == rep.modo.map(Wsel))]
    rows = []
    for _, x in r.iterrows():
        modo = x.modo
        k = x.O32_kappa_directo
        Finf = x.O32_Finf_cola
        Fd = Finf / k                                        # F∞ del proceso sin dispersión angular
        fac = k * (1 - Fd) / (1 - k * Fd)
        dg, ds = exact[(modo, "diagonal")], exact[(modo, "dispersa")]
        rows.append({"modo": modo, "rep": x.rep, "Finf_cola": Finf, "Phi_todas_colonia": x.O32_Phi_todas_colonia,
                     "Phi_todas_mediana": x.O32_Phi_todas_mediana, "Finf_exacta_dispersa": ds["Finf"],
                     "kappa_directo": k, "Finf_diag_estimada": Fd, "Finf_diag_exacta": dg["Finf"],
                     "factor_piso_medido_inputs": fac,
                     "factor_piso_O32": 0.9716 * (1 - dg["Finf"]) / (1 - 0.9716 * dg["Finf"]),
                     "Fosc_pred_T": dg["F_osc_T"] * fac, "Fosc_pred_max": dg["F_osc_max"] * fac,
                     "Fosc_med_T_cola": x.O32_Fosc_T_cola, "Fosc_med_max_cola": x.O32_Fosc_maxT3_cola,
                     "Fosc_med_T_rmedia": x.O32_Fosc_T_rmedia, "Fosc_med_max_rmedia": x.O32_Fosc_maxT3_rmedia,
                     "lag_max": x.O32_Fosc_lagmax_cola,
                     "factor_medido_T": x.O32_Fosc_T_cola / dg["F_osc_T"],
                     "factor_medido_max": x.O32_Fosc_maxT3_cola / dg["F_osc_max"],
                     "Fosc_exacta_dispersa_T": ds["F_osc_T"], "Fosc_exacta_dispersa_max": ds["F_osc_max"],
                     "D_mediana_W": float(dmed[dmed.key == x.key].D_mediana.iloc[0])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figuras

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
    return plt


def fig_W(dfW, Wsel):
    plt = _plt()
    escs = ["Rinf-I1", "Rinf-I2", "Rinf-I0", "C-a", "Rk-I1", "Rk-I2"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    for i, modo in enumerate(VENTANAS):
        for j, m in enumerate(("D_mediana", "D_frac")):
            ax = axs[i, j]
            for c, esc in zip(COLORES, escs):
                h = dfW[(dfW.modo == modo) & (dfW.N == 1000) & (dfW.esc == esc)]
                ax.errorbar(h.W, h[f"{m}_media"], yerr=h[f"{m}_sd"], color=c, lw=2, marker="o", ms=5, capsize=3,
                            label=ETQ[esc])
            ax.axvline(Wsel[modo], color="#555", ls=":", lw=1)
            ax.set_xscale("log")
            ax.set_xticks(VENTANAS[modo], [str(w) for w in VENTANAS[modo]])
            ax.set_title(f"{modo}: {'mediana de D′ᵢ' if m == 'D_mediana' else 'fracción sobre el q95 del nulo (D′)'}")
            ax.set_xlabel("W (pasos)")
    axs[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Elección de W: media ± sd entre 5 réplicas (N = 1000, ventanas en [20 000, 100 000)); punteado: W elegido")
    fig.savefig(OUT / "fig_W.png", dpi=150)
    plt.close(fig)


def fig_umbrales(arrays, Wsel):
    plt = _plt()
    escs = ["Rinf-I1", "Rinf-I2", "C-a", "Rinf-I0"]
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5), constrained_layout=True)
    for i, modo in enumerate(VENTANAS):
        W = Wsel[modo]
        for j, (st, lab) in enumerate((("D", "D′ᵢ"), ("Phi", "Φᵢ"), ("R1", "R₁,ᵢ"))):
            ax = axs[i, j]
            bins = np.linspace(-0.3 if st == "D" else 0, 1, 131)
            for c, esc in zip(COLORES, escs):
                for kind, ls, lw in (("", "-", 1.8), ("n", "--", 1.2)):
                    if kind == "n" and esc not in ("Rinf-I1", "Rinf-I2"):
                        continue
                    vals = []
                    for r in range(5):
                        with np.load(arrays[f"{modo}_N1000__{esc}__r{r}"]) as z:
                            sel = z[f"W{W}_t0"] >= T_EST
                            a = z[f"W{W}_{st}{kind}"]
                            vals.append(a[sel[:len(a)]].ravel())
                    v = np.concatenate(vals)
                    ax.hist(v[np.isfinite(v)], bins=bins, histtype="step", color=c, ls=ls, lw=lw, density=True,
                            label=ETQ[esc] + (" (nulo pond.)" if kind else ""))
            ax.set_yscale("log")
            ax.set_title(f"{modo}, W = {W}: {lab}")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Histogramas por abeja y ventana (N = 1000, 5 réplicas, t₀ ≥ 20 000); discontinuas: nulo ponderado")
    fig.savefig(OUT / "fig_umbrales.png", dpi=150)
    plt.close(fig)


def fig_series(vent, larg, Wsel):
    plt = _plt()
    fig, axs = plt.subplots(3, 2, figsize=(12, 8), sharex=True, constrained_layout=True)
    escs = ["Rinf-I1", "Rinf-I2", "Rk-I1", "Rk-I2", "C-a", "Rinf-I0"]
    for i, modo in enumerate(VENTANAS):
        W = Wsel[modo]
        for c, esc in zip(COLORES, escs):
            g = vent[(vent.modo == modo) & (vent.N == 1000) & (vent.esc == esc) & (vent.W == W)]
            m = g.groupby("t0")[["D_mediana", "D_frac", "Sw_e2"]].mean()
            tc = m.index + W / 2
            axs[0, i].plot(tc, m.D_mediana, color=c, lw=1.2, label=ETQ[esc])
            axs[1, i].plot(tc, m.D_frac, color=c, lw=1.2)
            axs[2, i].plot(tc, m.Sw_e2, color=c, lw=1.2)
        axs[0, i].set_title(f"{modo}, W = {W} (media de 5 réplicas)")
        axs[0, i].set_ylabel("mediana de D′ᵢ")
        axs[1, i].set_ylabel("fracción sobre el q95 (D′)")
        axs[2, i].set_ylabel("|Σ wⱼ êⱼ|²")
        axs[2, i].set_xlabel("t (centro de la ventana)")
        axs[0, i].axvline(T_EST, color="#555", ls=":", lw=1)
    axs[0, 0].legend(fontsize=7, ncol=3)
    fig.savefig(OUT / "fig_series.png", dpi=150)
    plt.close(fig)


def fig_truncado(tr):
    plt = _plt()
    mets = ["D_mediana", "Phi_mediana", "R1_mediana", "tau_c_forma", "tau_c_espectral", "R4", "S4", "A95", "eH",
            "meseta_rel"]
    escs = ["Rinf-I1", "Rinf-I2", "Rinf-I0", "C-a", "C-b", "C-b-E", "Rk-I1", "Rk-I2"]
    fig, axs = plt.subplots(2, len(mets), figsize=(20, 5.5), constrained_layout=True)
    for i, modo in enumerate(VENTANAS):
        for j, m in enumerate(mets):
            ax = axs[i, j]
            for c, esc in zip(COLORES, escs):
                h = tr[(tr.modo == modo) & (tr.N == 1000) & (tr.esc == esc) & (tr.metrica == m)]
                if len(h):
                    ax.plot(h.T_c / 1000, h.dif_en_sd100k, color=c, lw=1.6, marker="o", ms=4, label=ETQ[esc])
            ax.axhspan(-1, 1, color="#f0f0f0", zorder=0)
            ax.set_title(f"{modo}: {m}", fontsize=8)
            ax.set_xticks([30, 50, 100])
    axs[0, 0].set_ylabel("(media(T_c) − media(10⁵)) / sd(10⁵)")
    axs[0, 0].legend(fontsize=6)
    for ax in axs[1]:
        ax.set_xlabel("T_c (miles de pasos)")
    fig.savefig(OUT / "fig_truncado.png", dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- principal

def main():
    larg, vent, arrays = cargar()
    rep = por_replica(larg, vent)
    rep.to_csv(OUT / "metricas_replica.csv", index=False)
    dfW, Wsel, q_sd = eleccion_W(rep)
    dfW.to_csv(OUT / "eleccion_W.csv", index=False)
    var = variabilidad(rep, Wsel)
    var.to_csv(OUT / "variabilidad.csv", index=False)
    var.to_csv(OUT / "replicas_necesarias.csv", index=False,
               columns=["modo", "N", "esc", "metrica", "media", "sd", "semiancho", "acotada", "eps", "s_cota80",
                        "n_nec", "n_nec_cota80"])
    um, umr, uref = umbrales(vent, rep, Wsel, arrays)
    um.to_csv(OUT / "umbrales.csv", index=False)
    umr.to_csv(OUT / "umbrales_replica.csv", index=False)
    uref.to_csv(OUT / "umbrales_referencias.csv", index=False)
    tr = truncado(rep, Wsel)
    tr.to_csv(OUT / "truncado.csv", index=False)
    con = conclusiones(rep, Wsel)
    con.to_csv(OUT / "conclusiones_por_T.csv", index=False)
    sb = sigma_B(rep)
    sb.to_csv(OUT / "sigma_B.csv", index=False)
    o = o32(larg, rep, Wsel)
    o.to_csv(OUT / "o32.csv", index=False)
    fig_W(dfW, Wsel)
    fig_umbrales(arrays, Wsel)
    fig_series(vent, larg, Wsel)
    fig_truncado(tr)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 2000)
    with open(OUT / "resumen_log.txt", "w") as fh:
        fh.write(f"Análisis del piloto {paths.dataset_dir('pilot_v2.1')}\nW elegido: {Wsel} (cociente mínimo de sd: {q_sd:.3f})\n\n")
        for name, df in (("Elección de W", dfW), ("Variabilidad y réplicas necesarias", var), ("Umbrales", um),
                         ("Umbrales por réplica", umr), ("Referencias secundarias", uref),
                         ("Conclusiones por T_c", con), ("σ_B", sb), ("O32", o),
                         ("Truncado (|dif| > 1 sd)", tr[tr.dif_en_sd100k.abs() > 1])):
            fh.write(f"=== {name}\n{df.round(4).to_string(index=False)}\n\n")
    print((OUT / "resumen_log.txt").read_text()[:3000])


if __name__ == "__main__":
    main()
