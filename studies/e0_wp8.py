"""
datos de Mosqueiro y de Woodgate: datos externos, sin modelo.

Salidas (outputs/external/):
- wp8a_mosqueiro/: rachas.csv (por fila; `censura` = "ventana" si hay metadatos, o
  "desconocida" en los días 133–141, sin FirstObs/LastObs), modelos.csv (geométrico,
  binomial negativo, beta-geométrico, con AIC; con todas las filas y sin las de censura
  desconocida), por_distancia.csv (r̂ geométrico por distancia al nido), conciliacion.csv
  (interpretaciones de la persistencia media frente al 6.1 ± 0.3 del artículo, con todas
  las filas y sin los días 133–141);
- wp8b_woodgate/: ciclos.csv, por_abeja.csv (umbral principal), sensibilidad.csv y
  sensibilidad_por_abeja.csv (umbral de intervalos largos), sitios.csv (cambios de sitio por cociente de distancia máxima), log.txt.

Uso: python -m studies.e0_wp8
"""

import sys

import numpy as np
import pandas as pd

import paths
from analysis import empirical as emp

# (tipo, valor): sin filtro; relativo a la mediana de la abeja (principal: 2); absoluto (s)
THRESHOLDS = [("ninguno", None), ("rel", 3.0), ("rel", 2.0), ("rel", 1.5), ("abs", 7200), ("abs", 3600)]
MAIN_THRESHOLD = ("rel", 2.0)
RATIOS = [1.3, 1.5, 2.0]
MAIN_RATIO = 1.5                          # decisiones confirmadas por el autor (2026-09-29)


def wp8a(log):
    out = paths.output_dir("external", "wp8a_mosqueiro")
    d = emp.mosqueiro_streaks(pd.read_excel(paths.MOSQUEIRO / emp.MOSQUEIRO_DATA))
    meta = pd.read_excel(paths.MOSQUEIRO / emp.MOSQUEIRO_META)
    d = d.merge(meta[["Day", "expID", "Feeder", "distFeedHive", "FirstObs", "LastObs"]],
                on=["Day", "expID", "Feeder"], how="left")
    d["censura"] = np.where(d.LastObs.isna(), "desconocida", "ventana")
    d.to_csv(out / "rachas.csv", index=False)
    rows = []
    for subset, g in [("todas", d), ("sin_censura_desconocida", d[d.censura == "ventana"])]:
        mm = emp.retention_models(g.n_rachas, g.retornos)
        if subset == "todas":
            m = mm
        rows += [{"filas": subset, "n_filas": mm["n_filas"], "n_rachas": mm["n_rachas"],
                  "modelo": k, **v} for k, v in mm.items() if isinstance(v, dict)]
    pd.DataFrame(rows).to_csv(out / "modelos.csv", index=False)
    by = []
    for dist, g in d.groupby(d.distFeedHive.astype(str)):
        mm = emp.retention_models(g.n_rachas, g.retornos)
        by.append({"distFeedHive": dist, "filas": mm["n_filas"], "rachas": mm["n_rachas"],
                   "retornos": mm["retornos"], "r_geometrico": mm["geometrico"]["r"]})
    pd.DataFrame(by).to_csv(out / "por_distancia.csv", index=False)
    print("WP8a Mosqueiro:", {k: m[k] for k in ("n_filas", "n_rachas", "retornos")}, file=log)
    cols = ["filas", "n_filas", "n_rachas", "modelo", "r", "k", "r_media", "sd_r", "lnL", "AIC"]
    print(pd.DataFrame(rows)[cols].to_string(), file=log)
    print(pd.DataFrame(by).to_string(), file=log)
    print("Filas con una sola observación (TotalObs = 1):", int((d.TotalObs == 1).sum()), file=log)
    conc = pd.concat([emp.persistence_reconciliation(g).assign(filas=subset)
                      for subset, g in [("todas", d), ("sin_dias_133_141", d[d.censura == "ventana"])]])
    conc.to_csv(out / "conciliacion.csv", index=False)
    print("Conciliación con el 6.1 ± 0.3 del artículo (HALLAZGOS O23):", file=log)
    print(conc.to_string(), file=log)
    return m


def wp8b(log):
    out = paths.output_dir("external", "wp8b_woodgate")
    f = emp.woodgate_flights(pd.read_excel(paths.WOODGATE / emp.WOODGATE_FILE))
    print(f"WP8b Woodgate: {len(f)} vuelos, {f.bee.nunique()} abejas, {int((f.exp == 1).sum())} con Exp = 1",
          file=log)
    sens, sens_bee = [], []
    for thr in THRESHOLDS:
        kind, val = thr
        c = emp.woodgate_cycles(f, max_interval=val if kind == "abs" else None,
                                max_rel=val if kind == "rel" else None)
        t = emp.cycle_table(c, f)
        u = f"{kind}:{val}"
        sens.append({"umbral_s": u, "principal": thr == MAIN_THRESHOLD, **t["colonia"]})
        sens_bee.append(t["por_abeja"].assign(umbral_s=u).reset_index())
        if thr == MAIN_THRESHOLD:
            c.to_csv(out / "ciclos.csv", index=False)
            t["por_abeja"].to_csv(out / "por_abeja.csv")
            print(f"Umbral principal {thr}:", file=log)
            print(t["por_abeja"].to_string(), file=log)
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "sensibilidad.csv", index=False)
    sens_bee = pd.concat(sens_bee, ignore_index=True)
    sens_bee.to_csv(out / "sensibilidad_por_abeja.csv", index=False)
    print(sens.to_string(), file=log)
    print(sens_bee[["umbral_s", "bee", "n_ciclos", "T_media_s", "CV_W"]].to_string(), file=log)
    sites = pd.concat([emp.site_changes(f, r) for r in RATIOS])
    sites["principal"] = sites.ratio == MAIN_RATIO
    sites.to_csv(out / "sitios.csv")
    print(sites.to_string(), file=log)
    return sens, sites


if __name__ == "__main__":
    with open(paths.output_dir("external", "e0_wp8") / "log.txt", "w") as log:
        print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}", file=log)
        wp8a(log)
        wp8b(log)
    print("listo: outputs/external/")
