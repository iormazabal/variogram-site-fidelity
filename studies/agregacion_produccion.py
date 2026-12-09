"""
agregacion_produccion.py — agregación entre réplicas de la producción v2.1 (contrastes previstos antes de las corridas). Lee la
caché del análisis por réplica (outputs/<dataset>/analisis/por_replica/, `run_analysis.py`) y,
en solo lectura, de los datos crudos que la caché no guarda:

- **bloques de transición hasta t = 30 000** (ventaja de la pizarra en t₅₀): la caché los tiene hasta 10 000
  (`por_replica.T_TRANSICION`), pero el valor final de las medidas por bloque, con el que el
  piloto fijó el margen de la ventaja de la pizarra en t₅₀, es la media de los bloques en [20 000, 30 000)
  (`studies/wp9_transicion.py`). Se recalculan con la misma función
  (`por_replica.bloques_transicion`) en `Rinf-I1` y `Rinf-I2` y se comprueba que coinciden con la caché
  en los bloques anteriores a 9 000. Caché propia en `agregacion/transicion/`.

Métricas de ventana = media sobre las ventanas contenidas en [20 000, 50 000) (W de la
configuración, del manifiesto); las ventanas `sin_destino` no tienen nulo y quedan fuera.

Salida (outputs/<dataset>/agregacion/): `metricas_por_replica.csv`, `variabilidad.csv`,
`contrastes.csv`, `complemento.csv`, `sensibilidad_cuantiles.csv`, `sin_destino.csv`,
`rk_i2_phi_r1.csv`, `comprobaciones.csv`, figuras `fig_*.png` y `agregacion_log.txt`.

Uso:  python studies/agregacion_produccion.py --dataset prod_v2.1 --tanda 1 [--workers 6]
      (con --tanda 1 corre también el transitorio de Rf, studies/agregacion_rf_transitorio.py;
      con --tanda 2, la agregación del diseño de inspección, studies/agregacion_h4.py; con --tanda 3,
      studies/agregacion_tanda3.py, y después la tabla única studies/contrastes_produccion.py)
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis import agregacion as ag  # noqa: E402

T_EST, T_FIN = 20_000, 50_000
T_BLOQUES = 30_000                 # bloques de transición hasta aquí
REF_BLOQUES = (20_000, 30_000)     # valor final de las medidas por bloque (piloto)
B_PRINCIPAL = 250
VENT_MET = ["D_mediana", "Phi_mediana", "R1_mediana", "D_frac", "Phi_frac", "R1_frac", "D_frac_q90", "Phi_frac_q90",
            "R1_frac_q90", "D_frac_q99", "Phi_frac_q99", "R1_frac_q99", "D_q90", "D_q95", "D_q99", "Phi_q90", "Phi_q95",
            "Phi_q99", "R1_q90", "R1_q95", "R1_q99", "lambda_P", "Lambda_abs", "q_mismo_parche", "w_max"]
LARG_MET = ["T_medio", "CV", "sigma_W2", "sigma_B2", "tau_c_renovacion", "tau_c_forma", "tau_c_espectral", "meseta",
            "dos_var", "meseta_rel", "R4", "S4", "A95", "eH", "dS_M10", "pico_fondo", "concentracion_linea",
            "n_agotamientos", "n_agot_min_parche_ventana", "ciclo_agotamiento_medio", "t_primer_agotamiento"]


def clave(t):
    return f"{t['grupo']}__{t['escenario']}__r{t['replica']}"


def tareas(dataset, tanda):
    man = json.loads((paths.dataset_dir(dataset) / f"plan_{dataset}.json").read_text())["tareas"]
    return [t for t in man if tanda is None or t.get("tanda") == tanda]


# ------------------------------------------------------------------------------- por réplica

def resumen_ventanas(v, W):
    """Media de las métricas de ventana sobre las ventanas contenidas en [T_EST, T_FIN)."""
    v = v[(v.W == W) & (v.t0 >= T_EST) & (v.t0 + v.W <= T_FIN)].copy()
    if {"w0", "w1", "w2", "w3"} <= set(v.columns):
        v["w_max"] = v[["w0", "w1", "w2", "w3"]].max(axis=1)
    out = {m: float(v[m].mean()) for m in VENT_MET if m in v}
    out["n_ventanas"] = int(len(v))
    out["frac_sin_destino"] = float(v.sin_destino.mean()) if "sin_destino" in v else np.nan
    return out


def sin_destino_total(v, W):
    """Fracción de ventanas `sin_destino` en todo [0, T)."""
    v = v[v.W == W]
    return float(v.sin_destino.mean()) if "sin_destino" in v and len(v) else np.nan


def bloques_largos(job):
    """Bloques de transición de una réplica hasta T_BLOQUES (caché propia) y sus cruces."""
    ruta, key, cache_tr, cache_pr = job
    f = cache_tr / f"{key}.parquet"
    if f.exists():
        bl = pd.read_parquet(f)
    else:
        from analysis.io import leer_npz
        from analysis.por_replica import COLS_VIAJES, bloques_transicion
        d = leer_npz(ruta)
        X = d["all_positions"][:T_BLOQUES + 1]
        trips = pd.read_parquet(ruta.with_name(ruta.stem + "_ciclos.parquet"), columns=COLS_VIAJES)
        bl = bloques_transicion(X, trips, B_PRINCIPAL, T_BLOQUES)
        tmp = cache_tr / f"{key}.tmp.parquet"
        bl.to_parquet(tmp)
        tmp.rename(f)
    c = pd.read_parquet(cache_pr / f"{key}_transicion.parquet")
    c = c[(c.B == B_PRINCIPAL) & (c.t_fin < 9_000)]
    cols = ["t_ini", "t_fin", "t_centro", "frac_informados", "R4", "S4"]
    dif = np.abs(bl.iloc[:len(c)][cols].to_numpy(float) - c[cols].to_numpy(float)) if len(c) else np.zeros(1)
    igual = bool(len(c) > 0 and np.nanmax(dif) <= 1e-12)          # 1 ulp por el orden de suma
    ref = bl[(bl.t_centro >= REF_BLOQUES[0]) & (bl.t_centro < REF_BLOQUES[1])]
    out = {"key": key, "bloques_iguales_cache": igual, "bloques_max_dif_cache": float(np.nanmax(dif)),
           "n_bloques_comparados": int(len(c))}
    for m in ("frac_informados", "R4"):
        fin = float(ref[m].mean())
        out[f"final_{m}"] = fin
        for q in (0.1, 0.5, 0.9):
            out[f"t{int(100 * q)}_{m}"] = ag.cruce_bloques(bl.t_centro, bl[m], fin, q)
    out["dt50_R4_menos_informados"] = out["t50_R4"] - out["t50_frac_informados"]
    out["dt_bloque"] = float(np.median(np.diff(bl.t_centro[bl.t_centro < 2000])))
    return out


def tabla_por_replica(dataset, tanda, workers=6):
    raw = paths.dataset_dir(dataset)
    cache = paths.output_dir(dataset, "analisis") / "por_replica"
    out = paths.output_dir(dataset, "agregacion")
    cache_tr = out / "transicion"
    cache_tr.mkdir(exist_ok=True)
    filas, jobs = [], []
    for t in tareas(dataset, tanda):
        key = clave(t)
        if not (cache / f"{key}.npz").exists():
            raise FileNotFoundError(f"falta la réplica analizada {key}")
        lg = pd.read_parquet(cache / f"{key}_largas.parquet")
        lg = lg[lg.T_c == T_FIN].iloc[0]
        v = pd.read_parquet(cache / f"{key}_ventanas.parquet")
        row = {"key": key, "grupo": t["grupo"], "modo": t["modo"], "N": t["n_bees"], "esc": t["escenario"],
               "bloque": t["bloque"], "rep": t["replica"], "seed": t["seed"], "W": t["W"]}
        row.update(resumen_ventanas(v, t["W"]))
        row["frac_sin_destino_total"] = sin_destino_total(v, t["W"])
        row.update({m: (float(lg[m]) if m in lg and pd.notna(lg[m]) else np.nan) for m in LARG_MET})
        if t["escenario"] in ("Rinf-I1", "Rinf-I2"):
            jobs.append((raw / t["ruta"], key, cache_tr, cache))
        filas.append(row)
    rep = pd.DataFrame(filas)
    with Pool(workers) as pool:
        tr = pd.DataFrame(pool.map(bloques_largos, jobs))
    return rep.merge(tr, on="key", how="left")


# ------------------------------------------------------------------------------- contrastes

FOSC = {"instant": 0.6451, "incremental": 0.7346}    # F_osc exacto disperso, máximo de T ± 3 (`H1-C4`)
MARGEN_H3A = {"instant": 17.3, "incremental": 103.0}  # margen fijado con la mediana del piloto
MODOS = ("instant", "incremental")


def _v(rep, modo, esc, m):
    return rep[(rep.modo == modo) & (rep.esc == esc)][m].to_numpy(float)


def _fila(hip, cid, rol, modo, esc, metrica, prueba, r, n, nota="", familia=None):
    return {"hipotesis": hip, "contraste": cid, "rol": rol, "modo": modo, "escenario": esc, "metrica": metrica,
            "prueba": prueba, "n": n, "estadistico": r.get("estadistico"), "ic95_inf": r.get("ic_inf"),
            "ic95_sup": r.get("ic_sup"), "ic90_inf": r.get("ic90_inf"), "ic90_sup": r.get("ic90_sup"),
            "margen": r.get("margen"), "p": r.get("p"), "p_welch_respaldo": r.get("p_welch"),
            "metodo_p": r.get("metodo", ""), "familia": familia or f"{cid}", "nota": nota}


def dos_grupos_mw(a, b):
    """Mann–Whitney (p) con la diferencia de medias y su IC de Welch (dosier A2)."""
    w = ag.welch(a, b)
    if np.unique(np.r_[ag._x(a), ag._x(b)]).size == 1:          # todos iguales: sin diferencia
        return {**w, "p": 1.0, "p_welch": np.nan, "metodo": "todos los valores iguales"}
    mw = ag.mann_whitney(a, b)
    return {**w, "p": mw["p"], "p_welch": w["p"], "metodo": f"Mann–Whitney {mw['metodo']}"}


def contrastes(rep):
    F = []
    for modo in MODOS:
        g = lambda e, m: _v(rep, modo, e, m)  # noqa: E731
        # ---- firmas frente al control de parche al azar
        F.append(_fila("H1", "H1-P", "principal", modo, "R∞-I1 vs C-a", "Phi_frac", "Mann–Whitney (Welch de respaldo)",
                       dos_grupos_mw(g("Rinf-I1", "Phi_frac"), g("C-a", "Phi_frac")),
                       f"{len(g('Rinf-I1', 'Phi_frac'))} y {len(g('C-a', 'Phi_frac'))}", "diferencia de medias R∞-I1 − C-a",
                       "H1-P"))
        for cid, (e1, e2, m) in {"H1-C1": ("Rinf-I1", "C-a", "R1_frac"), "H1-C2": ("Rinf-I1", "C-a", "D_frac"),
                                 "H1-C3": ("Rinf-I2", "Rinf-I0", "Phi_frac")}.items():
            F.append(_fila("H1", cid, "confirmatorio", modo, f"{e1} vs {e2}".replace("Rinf", "R∞"), m,
                           "Mann–Whitney (Welch de respaldo)", dos_grupos_mw(g(e1, m), g(e2, m)),
                           f"{len(g(e1, m))} y {len(g(e2, m))}", "diferencia de medias", f"H1-sec-{modo}"))
        F.append(_fila("H1", "H1-C4", "confirmatorio", modo, "R∞-I1", "D_mediana − F_osc",
                       f"TOST de una muestra, ±0.02 (F_osc = {FOSC[modo]})",
                       ag.tost_una(g("Rinf-I1", "D_mediana"), 0.02, FOSC[modo]), len(g("Rinf-I1", "D_mediana")),
                       "rechaza = equivalencia establecida", f"H1-sec-{modo}"))
        F.append(_fila("H1", "H1-C5", "confirmatorio", modo, "R∞-I0", "meseta_rel − 1", "TOST de una muestra, ±0.01",
                       ag.tost_una(g("Rinf-I0", "meseta_rel"), 0.01, 1.0), len(g("Rinf-I0", "meseta_rel")),
                       "rechaza = equivalencia establecida", f"H1-sec-{modo}"))
        # ---- concentración frente al control de dirección al azar
        F.append(_fila("H2", "H2-P", "principal", modo, "R∞-I1 vs C-b", "R4", "t de Welch",
                       ag.welch(g("Rinf-I1", "R4"), g("C-b", "R4")), f"{len(g('Rinf-I1', 'R4'))} y {len(g('C-b', 'R4'))}",
                       "diferencia R∞-I1 − C-b", "H2-P"))
        F.append(_fila("H2", "H2-C1", "confirmatorio", modo, "R∞-I1 vs C-b", "S4", "t de Welch",
                       ag.welch(g("Rinf-I1", "S4"), g("C-b", "S4")), "", "diferencia R∞-I1 − C-b", f"H2-sec-{modo}"))
        for cid, m in (("H2-C2", "A95"), ("H2-C3", "eH"), ("H2-C4", "dS_M10")):
            F.append(_fila("H2", cid, "confirmatorio", modo, "R∞-I1 vs C-b-E", m, "t de Welch",
                           ag.welch(g("Rinf-I1", m), g("C-b-E", m)), "", "diferencia R∞-I1 − C-b-E (se espera < 0)",
                           f"H2-sec-{modo}"))
        # ---- ventaja de la pizarra en t₅₀
        mg = MARGEN_H3A[modo]
        for cid, rol, e, fam in (("H3a-P", "principal", "Rinf-I1", "H3a-P"),
                                 ("H3a-C1", "confirmatorio", "Rinf-I2", f"H3a-sec-{modo}")):
            d = g(e, "dt50_R4_menos_informados")
            nota = (f"rechaza = equivalencia establecida; máx |Δ| = {np.nanmax(np.abs(d)):.1f} pasos; "
                    f"bloque ≈ {np.nanmedian(g(e, 'dt_bloque')):.1f} pasos; réplicas con |Δ| ≤ 1 bloque: "
                    f"{int(np.sum(np.abs(d) <= np.nanmedian(g(e, 'dt_bloque')) + 1e-9))}/{len(d)}")
            F.append(_fila("H3a", cid, rol, modo, e.replace("Rinf", "R∞"), "Δ = t50(R4) − t50(informados), B = 250",
                           f"TOST de una muestra, ±{mg}", ag.tost_una(d, mg), len(d), nota, fam))
    # ---- comparación de los modos de carga
    a, b = _v(rep, "instant", "Rinf-I1", "R4"), _v(rep, "incremental", "Rinf-I1", "R4")
    F.append(_fila("H5", "H5-P", "principal", "ambos", "R∞-I1", "R4 instant − incremental", "TOST de Welch, ±0.05",
                   ag.tost_dos(a, b, 0.05), f"{len(a)} y {len(b)}", "rechaza = equivalencia establecida", "H5-P"))
    a, b = _v(rep, "instant", "Rinf-I1", "A95"), _v(rep, "incremental", "Rinf-I1", "A95")
    mg = 0.10 * a.mean()
    F.append(_fila("H5", "H5-C1", "confirmatorio", "ambos", "R∞-I1", "A95 instant − incremental",
                   f"TOST de Welch, ±10 % de la media de instant ({mg:.1f})", ag.tost_dos(a, b, mg),
                   f"{len(a)} y {len(b)}", "rechaza = equivalencia establecida", "H5-sec"))
    F = pd.DataFrame(F)
    return corregir(F)


def corregir(c):
    """Holm sobre la familia de cada contraste principal; secundarios jerárquicos (Holm dentro de
    la familia de los secundarios de la hipótesis y el modo, solo si el principal se rechazó en
    ese modo); exploratorios sin corrección; descriptivos (Rf) sin prueba."""
    c = c.copy()
    c["p_ajustado"] = np.nan
    c["correccion"] = ""
    for fam, idx in c[c.rol == "principal"].groupby("familia").groups.items():
        c.loc[idx, "p_ajustado"] = ag.holm(c.loc[idx, "p"].to_numpy())
        c.loc[idx, "correccion"] = f"Holm sobre {len(idx)} pruebas ({fam})" if len(idx) > 1 else "ninguna (prueba única)"
    rech = lambda r: bool(np.isfinite(r.p_ajustado) and r.p_ajustado < ag.ALFA)  # noqa: E731
    c["rechaza"] = [rech(r) if r.rol == "principal" else None for r in c.itertuples()]
    gate = {}
    for r in c[c.rol == "principal"].itertuples():
        gate[(r.hipotesis, r.modo, None)] = r.rechaza
    sec = c[c.rol == "confirmatorio"]
    for fam, idx in sec.groupby("familia").groups.items():
        r0 = c.loc[idx[0]]
        abierto = gate.get((r0.hipotesis, r0.modo, None), False)
        if not abierto:
            c.loc[idx, "correccion"] = "no probado (el principal no se rechazó)"
            continue
        ok = [i for i in idx if np.isfinite(c.loc[i, "p"])]
        c.loc[ok, "p_ajustado"] = ag.holm(c.loc[ok, "p"].to_numpy())
        c.loc[idx, "correccion"] = f"jerárquico; Holm sobre {len(ok)} secundarios ({fam})"
        for i in ok:
            c.loc[i, "rechaza"] = bool(c.loc[i, "p_ajustado"] < ag.ALFA)
    c.loc[c.rol == "exploratorio", "correccion"] = "sin corrección (exploratorio)"
    c.loc[c.rol == "descriptivo", "correccion"] = "descriptivo (Rf, decisión 25): sin prueba"
    for i in c.index[(c.rol == "exploratorio") & c.p.notna()]:
        c.loc[i, "rechaza"] = bool(c.loc[i, "p"] < ag.ALFA)
    return c


# ------------------------------------------------------------------------------- regla de complemento

PRINCIPALES = {     # métrica principal de cada configuración: (métrica, acotada)
    "Rinf-I1": [("Phi_frac", True), ("R4", True)],
    "Rinf-I0": [("Phi_frac", True), ("meseta_rel", False)],
    "C-a": [("Phi_frac", True)], "C-b": [("R4", True)], "C-b-E": [("A95", False), ("eH", False)],
    "Rk-I0": [("D_frac", True), ("D_mediana", True)],
    "Rk-I1": [("D_frac", True), ("D_mediana", True)],
    "Rk-I2": [("D_frac", True), ("D_mediana", True)],
}
# El criterio se aplica a la métrica principal de cada hipótesis; Rf es descriptivo (sin forrajeo en la ventana).
NO_APLICA = {"Rf-I0": "Rf descriptivo (decisión 25)", "Rf-I1": "Rf descriptivo (decisión 25)",
             "Rf-I2": "Rf descriptivo (decisión 25)"}


def complemento(rep):
    rows = []
    for (modo, e), g in rep.groupby(["modo", "esc"]):
        if e in NO_APLICA:
            rows.append({"modo": modo, "configuracion": e, "metrica": "—", "n": len(g), "cumple": None,
                         "nota": f"no aplicable: {NO_APLICA[e]}"})
            continue
        for m, acot in PRINCIPALES.get(e, []):
            v = g[m].to_numpy(float)
            sin_ventanas = m in ("D_frac", "D_mediana") and g.frac_sin_destino.eq(1).all()
            if sin_ventanas or np.isfinite(v).sum() < 2:
                rows.append({"modo": modo, "configuracion": e, "metrica": m, "acotada": acot, "n": int(np.isfinite(v).sum()),
                             "cumple": None, "nota": "no aplicable: sin forrajeo en [20 000, 50 000) (O41)"
                             if sin_ventanas else "sin datos"})
                continue
            r = ag.criterio_semianchura(v, acot)
            rows.append({"modo": modo, "configuracion": e, "metrica": m, "acotada": acot, **r, "nota": ""})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- agregados registrados

def sensibilidad_cuantiles(rep, modo="instant"):
    rows = []
    for e, g in rep[(rep.modo == modo)].groupby("esc"):
        if g.D_q95.isna().all():
            continue
        row = {"modo": modo, "configuracion": e, "n": len(g)}
        for st in ("D", "Phi", "R1"):
            for q, col_f, col_u in ((90, f"{st}_frac_q90", f"{st}_q90"), (95, f"{st}_frac", f"{st}_q95"),
                                    (99, f"{st}_frac_q99", f"{st}_q99")):
                row[f"{st}_frac_q{q}"] = g[col_f].mean()
                row[f"{st}_frac_q{q}_sd"] = g[col_f].std(ddof=1)
                row[f"{st}_umbral_q{q}"] = g[col_u].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def tabla_sin_destino(rep):
    g = rep.groupby(["modo", "esc"])
    return pd.DataFrame({"n": g.size(), "frac_sin_destino_ventana_media": g.frac_sin_destino.mean(),
                         "frac_sin_destino_ventana_max": g.frac_sin_destino.max(),
                         "replicas_con_alguna_excluida": g.frac_sin_destino.apply(lambda x: int((x > 0).sum())),
                         "frac_sin_destino_total_media": g.frac_sin_destino_total.mean(),
                         "n_ventanas": g.n_ventanas.first()}).reset_index()


def rk_i2_distribucion(rep):
    rows = []
    for modo in MODOS:
        for m in ("Phi_frac", "R1_frac", "D_frac", "Phi_mediana", "R1_mediana"):
            v = _v(rep, modo, "Rk-I2", m)
            q = np.quantile(v, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
            rows.append({"modo": modo, "metrica": m, "n": len(v), "media": v.mean(), "sd": v.std(ddof=1),
                         **{f"q{int(100 * p)}": x for p, x in zip([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1], q)},
                         "valores": " ".join(f"{x:.3f}" for x in np.sort(v))})
    return pd.DataFrame(rows)


def h3a_distribucion(rep):
    """Distribución entre réplicas de Δ = t₅₀(R₄) − t₅₀(informados) (ventaja de la pizarra en t₅₀), no solo
    la media: valores ordenados, réplicas con Δ = 0 y con |Δ| > 1 bloque, y la media de cada grupo."""
    rows = []
    for modo in MODOS:
        for e in ("Rinf-I1", "Rinf-I2"):
            g = rep[(rep.modo == modo) & (rep.esc == e)]
            d = g.dt50_R4_menos_informados.to_numpy(float)
            blq = float(np.nanmedian(g.dt_bloque))
            lejos = np.abs(d) > blq + 1e-9
            rows.append({"modo": modo, "escenario": e, "n": len(d), "media": d.mean(), "sd": d.std(ddof=1),
                         "mediana": np.median(d), "bloque_pasos": blq, "n_cero": int(np.sum(d == 0)),
                         "n_abs_le_1_bloque": int(np.sum(~lejos)), "n_abs_gt_1_bloque": int(lejos.sum()),
                         "media_abs_gt_1_bloque": float(d[lejos].mean()) if lejos.any() else np.nan,
                         "min": d.min(), "max": d.max(), "valores": " ".join(f"{x:.1f}" for x in np.sort(d))})
    return pd.DataFrame(rows)


def comprobaciones(rep):
    r = rep
    rinf = r[r.esc.isin(["Rinf-I1", "Rinf-I2"])]
    filas = [
        ("bloques hasta 30 000 = caché en t_fin < 9000 (≤ 1e-12)", int(rinf.bloques_iguales_cache.sum()), len(rinf)),
        ("W ≥ ⌈16·T̄⌉ con T̄ medido (decisión 9)", int((r.W >= np.ceil(16 * r.T_medio)).sum()), len(r)),
        ("18 / 98 / 23 ventanas en [20 000, 50 000) según W", int(r.n_ventanas.eq(r.W.map({600: 98, 3000: 18, 2400: 23})).sum()),
         len(r)),
    ]
    return pd.DataFrame(filas, columns=["comprobacion", "cumplen", "total"])


# ------------------------------------------------------------------------------- figuras

C_MODO = {"instant": "#2a78d6", "incremental": "#eb6834"}
C_NULO = "#8a8a8a"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                         "savefig.dpi": 150, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    return plt


def _strip(ax, grupos, colores, rng):
    for i, (lab, v) in enumerate(grupos):
        v = np.asarray(v, float)
        x = i + rng.uniform(-0.12, 0.12, v.size)
        ax.plot(x, v, "o", ms=4, mfc=colores[i], mec="#fcfcfb", mew=0.6, alpha=0.9)
        ax.plot([i - 0.25, i + 0.25], [np.nanmean(v)] * 2, color="#0b0b0b", lw=1.5)
    ax.set_xticks(range(len(grupos)), [g[0] for g in grupos])
    ax.set_xlim(-0.6, len(grupos) - 0.4)


def figuras(rep, out):
    plt = _plt()
    rng = np.random.default_rng(0)
    # 1. contrastes principales por réplica
    paneles = [("H1-P: Φ sobre q95", "Phi_frac", [("Rinf-I1", "R∞-I1"), ("C-a", "C-a")], False),
               ("H2-P: R₄", "R4", [("Rinf-I1", "R∞-I1"), ("C-b", "C-b")], False),
               ("H3a-P: Δt₅₀ (R₄ − informados)", "dt50_R4_menos_informados", [("Rinf-I1", "R∞-I1")], False)]
    fig, axs = plt.subplots(2, 3, figsize=(7.5, 5.6))
    for j, (tit, m, grs, logy) in enumerate(paneles):
        for i, modo in enumerate(MODOS):
            ax = axs[i, j]
            cols = [C_MODO[modo] if k == 0 else C_NULO
                    for k in range(len(grs))]
            _strip(ax, [(lab, _v(rep, modo, e, m)) for e, lab in grs], cols, rng)
            if logy:
                ax.set_yscale("log")
            if m == "dt50_R4_menos_informados":
                mg = MARGEN_H3A[modo]
                ax.axhspan(-mg, mg, color="#e6e5e0", zorder=0)
                ax.axhline(0, color="#52514e", lw=0.8)
            ax.set_title(f"{tit}\n{modo}" if i == 0 else modo, fontsize=8.5)
    fig.suptitle("Contrastes principales, tanda 1: un punto por réplica (raya = media); "
                 "banda gris en H3a = margen de equivalencia", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_contrastes_principales.png")
    plt.close(fig)
    # 2. sensibilidad al cuantil (instant)
    sc = sensibilidad_cuantiles(rep)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    orden = [e for e in ("Rinf-I1", "Rinf-I2", "Rk-I1", "Rk-I2", "Rinf-I0", "C-a", "Rk-I0", "Rf-I0") if e in set(sc.configuracion)]
    tonos = {90: "#9ec2ef", 95: "#2a78d6", 99: "#173f73"}
    for ax, st, nom in zip(axs, ("D", "Phi", "R1"), ("D′", "Φ", "R₁")):
        for k, q in enumerate((90, 95, 99)):
            y = [float(sc[sc.configuracion == e][f"{st}_frac_q{q}"].iloc[0]) for e in orden]
            ax.bar(np.arange(len(orden)) + (k - 1) * 0.27, y, 0.25, color=tonos[q], label=f"q{q}")
        for q, ls in ((0.10, ":"), (0.05, "--"), (0.01, "-.")):
            ax.axhline(q, color="#52514e", lw=0.7, ls=ls)
        ax.set_xticks(range(len(orden)), [e.replace("Rinf", "R∞") for e in orden], rotation=45, ha="right")
        ax.set_yscale("log")
        ax.set_title(f"Fracción de abejas sobre el umbral, {nom} (instant)", fontsize=9)
    axs[0].legend(title="cuantil del nulo", fontsize=8, frameon=False)
    axs[0].set_ylabel("fracción (media entre réplicas; log)")
    fig.tight_layout()
    fig.savefig(out / "fig_sensibilidad_cuantiles.png")
    plt.close(fig)
    # 3. `Rk-I2`: distribución entre réplicas de Φ y R₁ sobre el umbral
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, modo in zip(axs, MODOS):
        _strip(ax, [("Φ", _v(rep, modo, "Rk-I2", "Phi_frac")), ("R₁", _v(rep, modo, "Rk-I2", "R1_frac")),
                    ("D′", _v(rep, modo, "Rk-I2", "D_frac"))], [C_MODO[modo]] * 3, rng)
        ax.set_title(f"Rk-I2, {modo}: fracción sobre q95 (20 réplicas)", fontsize=9)
        ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out / "fig_rk_i2_phi_r1.png")
    plt.close(fig)
    # 4. transición por bloques (ventaja de la pizarra en t₅₀): series normalizadas, media entre réplicas
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    tr_dir = out / "transicion"
    for ax, modo in zip(axs, MODOS):
        for e, ls in (("Rinf-I1", "-"), ("Rinf-I2", "--")):
            for m, col in (("frac_informados", "#1baf7a"), ("R4", C_MODO[modo])):
                curvas = []
                for _, x in rep[(rep.modo == modo) & (rep.esc == e)].iterrows():
                    bl = pd.read_parquet(tr_dir / f"{x.key}.parquet")
                    v0, fin = bl[m].iloc[0], x[f"final_{m}"]
                    curvas.append(np.interp(np.arange(0, 2001, 5), bl.t_centro, (bl[m] - v0) / (fin - v0)))
                ax.plot(np.arange(0, 2001, 5), np.mean(curvas, axis=0), ls=ls, color=col, lw=1.6,
                        label=f"{'informados' if m == 'frac_informados' else 'R₄'}, {e.replace('Rinf', 'R∞')}")
        ax.axhline(0.5, color="#52514e", lw=0.7, ls=":")
        ax.set_xlabel("t (centro del bloque de 250 viajes)")
        ax.set_ylabel("fracción del camino al valor final")
        ax.set_title(f"Transición, {modo} (media entre réplicas)", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_transicion_h3a.png")
    plt.close(fig)


# ------------------------------------------------------------------------------- informe

def _fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    if isinstance(x, (bool, np.bool_)):
        return "sí" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(x)
    if isinstance(x, float):
        return f"{x:.2e}" if (x != 0 and abs(x) < 1e-3) else f"{x:.{nd}g}"
    return str(x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prod_v2.1")
    ap.add_argument("--tanda", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sin-figuras", action="store_true")
    a = ap.parse_args(argv)
    if a.tanda == 2:                                  # inspección (diseño de inspección): estudio propio
        from studies import agregacion_h4
        return agregacion_h4.main(["--dataset", a.dataset, "--workers", str(min(a.workers, 5))])
    if a.tanda == 3:                                  # distancia, σ_B y α
        from studies import agregacion_tanda3, contrastes_produccion
        agregacion_tanda3.main(["--dataset", a.dataset, "--workers", str(min(a.workers, 5))])
        out = paths.output_dir(a.dataset, "agregacion")
        if all((out / f).exists() for f in ("contrastes.csv", "t3_contrastes.csv", "h4_contrastes.csv")):
            contrastes_produccion.main(["--dataset", a.dataset])
        return None
    out = paths.output_dir(a.dataset, "agregacion")
    rep = tabla_por_replica(a.dataset, a.tanda, a.workers)
    rep.to_csv(out / "metricas_por_replica.csv", index=False)
    met = [m for m in VENT_MET + LARG_MET + ["dt50_R4_menos_informados", "frac_sin_destino"]
           if m in rep]
    var = rep.groupby(["modo", "esc"])[met].agg(["mean", "std", "count"])
    var.columns = [f"{m}_{s}" for m, s in var.columns]
    var.reset_index().to_csv(out / "variabilidad.csv", index=False)
    c = contrastes(rep)
    c.to_csv(out / "contrastes.csv", index=False)
    cp = complemento(rep)
    cp.to_csv(out / "complemento.csv", index=False)
    sc = sensibilidad_cuantiles(rep)
    sc.to_csv(out / "sensibilidad_cuantiles.csv", index=False)
    sd = tabla_sin_destino(rep)
    sd.to_csv(out / "sin_destino.csv", index=False)
    rk = rk_i2_distribucion(rep)
    rk.to_csv(out / "rk_i2_phi_r1.csv", index=False)
    co = comprobaciones(rep)
    co.to_csv(out / "comprobaciones.csv", index=False)
    h3a = h3a_distribucion(rep)
    h3a.to_csv(out / "h3a_distribucion.csv", index=False)
    if not a.sin_figuras:
        figuras(rep, out)
    if a.tanda == 1:                                  # Rf transitorio
        from studies import agregacion_rf_transitorio
        agregacion_rf_transitorio.main(["--dataset", a.dataset, "--workers", str(a.workers)])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 60)
    cols = ["contraste", "rol", "modo", "escenario", "metrica", "n", "estadistico", "ic95_inf", "ic95_sup", "ic90_inf",
            "ic90_sup", "p", "p_ajustado", "rechaza", "correccion"]
    log = [f"Agregación de {a.dataset}, tanda {a.tanda}: {len(rep)} réplicas.", "", "Comprobaciones:",
           co.to_string(index=False), "", "Contrastes:", c[cols].to_string(index=False), "", "Notas:",
           c[["contraste", "modo", "escenario", "metodo_p", "nota"]].to_string(index=False), "",
           "Regla de complemento:", cp.to_string(index=False), "", "Sensibilidad 90/95/99 (instant):",
           sc.round(4).to_string(index=False), "", "Ventanas sin destino:", sd.round(4).to_string(index=False), "",
           "Rk-I2, distribución entre réplicas:", rk.round(4).to_string(index=False), "",
           "H3a, distribución de Δ entre réplicas:", h3a.round(2).to_string(index=False), "",
           "Rf transitorio: rf_transitorio_log.txt."]
    (out / "agregacion_log.txt").write_text("\n".join(log) + "\n")
    print(f"{len(rep)} réplicas; tablas, figuras y agregacion_log.txt en {out}")


if __name__ == "__main__":
    main()
