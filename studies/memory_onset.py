"""
memory_onset.py — fin del transitorio con recursos infinitos: paso en que todas las abejas tienen un parche en
memoria (y en que lo tienen el 50 %, el 90 % y el 99 %), por réplica.

Con recursos infinitos la memoria no se pierde: desde ese paso todas las abejas vuelven a su parche y el
régimen es estacionario. La ventana de análisis [20 000, 50 000) empieza después del más largo de estos
tiempos (suplemento, S5.1).

Definición: para cada réplica de `Rinf-I1` y `Rinf-I2` de la matriz base (los dos modos de carga), con
m(t) = `memoria_por_paso`(t) / N (fracción de abejas con parche en memoria al final del paso t), el paso del
q·100 % es el primer t con m(t) ≥ q, para q = 0.5, 0.9, 0.99 y 1 (vacío si no llega).

Lee solo `memoria_por_paso` de cada `.npz` (no decodifica posiciones). Sirve para los archivos de producción
y para las réplicas re-simuladas por el camino completo (data/raw/prod_v2.1/, plan `plan_prod_v2.1.json`).

Uso:  python studies/memory_onset.py [--dataset prod_v2.1] [--salida <archivo.csv>]
Salida por omisión: outputs/prod_v2.1/agregacion/memory_onset.csv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _raiz() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "paths.py").is_file() and (p / "model").is_dir():
            return p
    raise SystemExit("no se encontró la raíz (paths.py y model/)")


sys.path.insert(0, str(_raiz()))

import paths  # noqa: E402

GRUPOS = ("instant_N1000", "incremental_N1000")
ESCENARIOS = ("Rinf-I1", "Rinf-I2")
FRACCIONES = {"step_50pct": 0.5, "step_90pct": 0.9, "step_99pct": 0.99, "step_all_with_memory": 1.0}


def tabla(dataset: str) -> pd.DataFrame:
    raw = paths.dataset_dir(dataset)
    tareas = json.loads((raw / f"plan_{dataset}.json").read_text())["tareas"]
    filas = []
    for t in tareas:
        if t["grupo"] not in GRUPOS or t["escenario"] not in ESCENARIOS:
            continue
        with np.load(raw / t["ruta"]) as z:
            m = z["memoria_por_paso"].astype(float) / int(z["n_bees"])
        fila = {"group": t["grupo"], "scenario": t["escenario"], "mode": t["modo"], "replicate": t["replica"],
                "seed": t["seed"], "n_bees": t["n_bees"]}
        for col, q in FRACCIONES.items():
            fila[col] = int(np.argmax(m >= q)) if (m >= q).any() else pd.NA
        filas.append(fila)
    return pd.DataFrame(filas).astype({c: "Int64" for c in FRACCIONES})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dataset", default="prod_v2.1")
    ap.add_argument("--salida", default=None)
    a = ap.parse_args(argv)
    t = tabla(a.dataset)
    out = Path(a.salida) if a.salida else paths.output_dir(a.dataset, "agregacion") / "memory_onset.csv"
    t.to_csv(out, index=False)
    priv = t[t.scenario == "Rinf-I1"]
    print(f"{len(t)} réplicas → {out}")
    print(t.groupby(["mode", "scenario"])[list(FRACCIONES)].agg(["mean", "max"]).round(1).to_string())
    print(f"memoria privada: todas las abejas con parche en memoria antes del paso "
          f"{int(priv.step_all_with_memory.max())} (máximo entre réplicas)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
