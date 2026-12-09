"""
umbrales_fracciones_rinf.py — tabla de trazabilidad de los umbrales del nulo ponderado y de las
fracciones sobre el umbral en R∞ (artículo 1, §3.3). No calcula nada nuevo: lee la caché del
análisis por réplica de producción (`outputs/<dataset>/analisis/por_replica/*_ventanas.parquet`).

Escenarios `Rinf-I0`, `Rinf-I1`, `Rinf-I2`, `C-a`, `C-b` y `C-b-E`, ambos modos, matriz base N = 1000; ventanas
estacionarias = las de producción contenidas en [20 000, 50 000) (98 en instant, 18 en incremental).

Procedimiento: en cada réplica, promedio de `Phi_q95`, `R1_q95`, `D_q95`, `Phi_frac`, `R1_frac` y
`D_frac` sobre sus ventanas estacionarias (como `resumen_ventanas` de la agregación); después, entre
réplicas: mediana, mínimo y máximo de los q95 y media y sd (ddof = 1) de las fracciones. `C-b` y `C-b-E`
no tienen nulo ponderado (`por_replica.SIN_NULO`): sus celdas quedan en NaN, con una nota.

Comprobación: los promedios por réplica deben coincidir con `metricas_por_replica.csv` (misma caché
y mismo filtro; diferencia ≤ 1e-12 por el redondeo del CSV).

Salida (outputs/<dataset>/agregacion/): `umbrales_fracciones_rinf.csv`, `umbrales_fracciones_rinf_log.txt`.

Uso:  python studies/umbrales_fracciones_rinf.py [--dataset prod_v2.1]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis.por_replica import SIN_NULO  # noqa: E402

T_EST, T_FIN = 20_000, 50_000
GRUPOS = {"instant": "instant_N1000", "incremental": "incremental_N1000"}
ESCENARIOS = ("Rinf-I0", "Rinf-I1", "Rinf-I2", "C-a", "C-b", "C-b-E")
UMBRALES = ("Phi_q95", "R1_q95", "D_q95")
FRACCIONES = ("Phi_frac", "R1_frac", "D_frac")
NOTA_SIN_NULO = ("sin nulo ponderado: el control no tiene parche de destino, así que el nulo de individuo "
                 "intercambiable (rotación hacia un parche sorteado con w) no se define (por_replica.SIN_NULO); "
                 "no existen q95 ni fracciones sobre el umbral")


def clave(t):
    return f"{t['grupo']}__{t['escenario']}__r{t['replica']}"


def por_replica(dataset):
    man = json.loads((paths.dataset_dir(dataset) / f"plan_{dataset}.json").read_text())["tareas"]
    cache = paths.output_dir(dataset, "analisis") / "por_replica"
    filas = []
    for t in man:
        if t["grupo"] != GRUPOS.get(t["modo"]) or t["escenario"] not in ESCENARIOS:
            continue
        v = pd.read_parquet(cache / f"{clave(t)}_ventanas.parquet")
        v = v[(v.W == t["W"]) & (v.t0 >= T_EST) & (v.t0 + v.W <= T_FIN)]
        fila = {"key": clave(t), "modo": t["modo"], "esc": t["escenario"], "rep": t["replica"], "seed": t["seed"],
                "W": t["W"], "n_ventanas": len(v)}
        fila.update({m: float(v[m].mean()) if m in v else np.nan for m in UMBRALES + FRACCIONES})
        filas.append(fila)
    return pd.DataFrame(filas)


def tabla(rep):
    filas = []
    for modo in GRUPOS:
        for esc in ESCENARIOS:
            g = rep[(rep.modo == modo) & (rep.esc == esc)]
            nv = g.n_ventanas.unique()
            fila = {"modo": modo, "escenario": esc, "N": 1000, "W": int(g.W.iloc[0]), "n_replicas": len(g),
                    "n_ventanas": int(nv[0]) if len(nv) == 1 else str(sorted(nv))}
            for m in UMBRALES:
                x = g[m]
                fila.update({f"{m}_mediana": x.median(), f"{m}_min": x.min(), f"{m}_max": x.max()})
            for m in FRACCIONES:
                x = g[m]
                fila.update({f"{m}_media": x.mean(), f"{m}_sd": x.std(ddof=1)})
            fila["nota"] = NOTA_SIN_NULO if esc in SIN_NULO else ""
            filas.append(fila)
    return pd.DataFrame(filas)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prod_v2.1")
    a = ap.parse_args(argv)
    out = paths.output_dir(a.dataset, "agregacion")
    rep = por_replica(a.dataset)
    tab = tabla(rep)
    tab.to_csv(out / "umbrales_fracciones_rinf.csv", index=False)
    # comprobación frente a metricas_por_replica.csv (misma caché, mismo filtro)
    met = pd.read_csv(out / "metricas_por_replica.csv").set_index("key")
    cols = [m for m in UMBRALES + FRACCIONES if m in met]
    d = (rep.set_index("key")[cols] - met.loc[rep.key, cols]).abs()
    nan_ok = (rep.set_index("key")[cols].isna() == met.loc[rep.key, cols].isna()).all().all()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    log = [f"Umbrales y fracciones sobre el umbral en R∞ ({a.dataset}, N = 1000, ventanas en [{T_EST}, {T_FIN})): "
           f"{len(rep)} réplicas.",
           "Procedimiento: promedio sobre las ventanas estacionarias en cada réplica; después, entre réplicas, "
           "mediana / mín / máx de los q95 y media / sd (ddof = 1) de las fracciones.",
           f"C-b y C-b-E: {NOTA_SIN_NULO}; celdas en NaN.", "",
           f"Comprobación frente a metricas_por_replica.csv: máx |dif| = {d.max().max():.3g}; NaN en las mismas "
           f"posiciones: {nan_ok}.", "",
           tab.drop(columns=["nota"]).round(4).to_string(index=False), "",
           "Por réplica:", rep.drop(columns=["key"]).round(4).to_string(index=False)]
    (out / "umbrales_fracciones_rinf_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log[:7]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
