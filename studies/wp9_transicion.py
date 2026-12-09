"""
wp9_transicion.py — duración de la transición por bloques de viajes en el piloto (ventaja de la pizarra en
t₅₀; con ella se fijó el margen de equivalencia de ese contraste en la producción).

Réplicas: `Rinf-I1` y `Rinf-I2` (N = 1000, ambos modos); 5 por configuración.

- **Medidas por viaje:** los viajes de la colonia, ordenados por salida, en bloques de B viajes
  (B = 250 y 1000): fracción de viajes informados (salida en `searching informed`) y R₄ y S₄ de las
  posiciones fuera del nido (ρ > 2) de esos viajes (tramo [salida, llegada]). Duración de la transición =
  t₁₀, t₅₀ y t₉₀ por bloques: primer centro de bloque en que la medida recorre el 10 %, 50 % y 90 % del
  camino entre el primer bloque y su valor final (media de los bloques en [20 000, 30 000)).

Uso:  python studies/wp9_transicion.py   (≈ 2 min con 6 procesos)
Salida: outputs/pilot_v2.1/transicion/{replicas.csv, bloques.csv, resumen.csv, log.txt}
"""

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
from analysis.io import leer_npz  # noqa: E402
from analysis.spatial_v2 import _trip_samples, angular_moments  # noqa: E402

OUT = paths.output_dir("pilot_v2.1", "transicion")
T_MAX = 30_000                 # bloques hasta aquí (la transición dura mucho menos)
REF = (20_000, 30_000)         # valor final de las medidas por bloque
BS = (250, 1000)
CONFIGS = [("instant_N1000", "Rinf-I1"), ("instant_N1000", "Rinf-I2"), ("incremental_N1000", "Rinf-I1"),
           ("incremental_N1000", "Rinf-I2")]


def _manifest():
    import json
    return json.loads((paths.dataset_dir("pilot_v2.1") / "plan_pilot_v2.1.json").read_text())["tareas"]


def _cruce(tc, v, final, q):
    """Primer centro de bloque en que la medida recorre una fracción q del camino entre el
    primer bloque y el valor final."""
    v0 = v[0]
    meta = v0 + q * (final - v0)
    i = np.flatnonzero((v - meta) * np.sign(final - v0) >= 0)
    return float(tc[i[0]]) if i.size else np.nan


def una(t):
    p = paths.dataset_dir("pilot_v2.1") / t["ruta"]
    d = leer_npz(p)
    X = d["all_positions"][:T_MAX + 1]
    trips = pd.read_parquet(p.with_name(p.stem + "_ciclos.parquet"),
                            columns=["bee", "start", "end", "start_state", "t_forage", "load", "result"])
    row = {"grupo": t["grupo"], "esc": t["escenario"], "modo": t["modo"], "N": t["n_bees"], "rep": t["replica"]}
    tw = trips[(trips.start < T_MAX) & (trips.end >= 0) & (trips.end <= T_MAX)].sort_values("start").reset_index(drop=True)
    bloques = []
    for B in BS:
        nb = len(tw) // B
        for b in range(nb):
            g = tw.iloc[b * B:(b + 1) * B]
            _, ok, _, xy = _trip_samples(X, g)
            am = angular_moments(xy)
            bloques.append({**row, "B": B, "bloque": b, "t_centro": float(g.start.median()),
                            "t_ini": int(g.start.min()), "t_fin": int(g.start.max()),
                            "frac_informados": float((g.start_state == "searching informed").mean()),
                            "R4": float(am["R"][3]), "S4": am["S4"]})
    bl = pd.DataFrame(bloques)
    for B in BS:
        h = bl[bl.B == B]
        ref = h[(h.t_centro >= REF[0]) & (h.t_centro < REF[1])]
        for m in ("frac_informados", "R4"):
            for q in (0.1, 0.5, 0.9):
                row[f"t{int(100 * q)}_{m}_B{B}"] = _cruce(h.t_centro.to_numpy(), h[m].to_numpy(), ref[m].mean(), q)
            row[f"inicial_{m}_B{B}"] = float(h[m].iloc[0])
            row[f"final_{m}_B{B}"] = float(ref[m].mean())
            row[f"sd_bloques_{m}_B{B}"] = float(ref[m].std())
        row[f"dt_bloque_B{B}"] = float(np.median(np.diff(h.t_centro)))
    return row, bl


def main():
    tareas = [t for t in _manifest() if (t["grupo"], t["escenario"]) in CONFIGS]
    with Pool(6) as pool:
        res = pool.map(una, tareas)
    rep = pd.DataFrame([r[0] for r in res])
    bl = pd.concat([r[1] for r in res], ignore_index=True)
    rep.to_csv(OUT / "replicas.csv", index=False)
    bl.to_csv(OUT / "bloques.csv", index=False)
    cols = [c for c in rep.columns if c.startswith(("t1", "t5", "t9", "inicial_", "final_", "sd_bloques", "dt_"))]
    summ = rep.groupby(["grupo", "esc"])[cols].agg(["mean", "std", "max"])
    summ.to_csv(OUT / "resumen.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 80)
    txt = f"Transición por bloques de viajes en el piloto\n\n{summ.round(1).T.to_string()}\n"
    (OUT / "log.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
