"""
etapa_d_frontera_h4.py — frontera de inspección medida en viajes de inspección reales
(diseño de inspección; etapa D del plan del encargo).

No es una corrida de producción: corridas cortas de prueba con las
reglas nuevas (destino disperso, geometría simétrica, orden aleatorio, presupuesto
estricto, pizarra vigente), escenario Rk, N = 200 y T = 30 000, con el recurso por parche
escalado al de producción (instant: 1 500 000 / 1000 abejas → 300 000 con 200 abejas;
incremental: 550 000 / 1000 → 110 000).

Mide, para K ∈ {100, 300, 1000} y n_insp ∈ {3, 6, 12}, en I1 e I2 (instant):
- duración de un viaje de inspección (salida → llegada al nido) y su ciclo (salida →
  salida siguiente), frente al ciclo de los viajes de recolección informados;
- K equivalente = K / ciclo medio de inspección;
- episodios de inspección: fracción que termina en reactivación, frente a la predicha
  desde las llegadas Δ_k de la corrida con K = 1000 (analysis/inspection.py, `frontier`).
Además, en incremental (K = 1000, n_insp = 12), solo las duraciones.

Uso:  python studies/etapa_d_frontera_h4.py   (≈ 5 min con 6 procesos)
Salida: outputs/model_checks/inspection_frontier/{resumen.csv, llegadas.csv, log.txt}
"""

import sys
import time
from multiprocessing import get_context

# procesos con "spawn" en todas las plataformas: el método con que se produjeron los resultados (macOS) y sin el
# riesgo de bloqueo de "fork" en un proceso con varios hilos (Linux)
Pool = get_context("spawn").Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis.inspection import frontier, inspection_episodes, inspection_trips  # noqa: E402
from model.config import SimulationConfig  # noqa: E402
from model.simulation import run_simulation  # noqa: E402

N, T, SEED = 200, 30_000, 20260929
RES = {"instant": 300_000.0, "incremental": 110_000.0}
KS, NS = (100, 300, 1000), (3, 6, 12)
OUT = paths.output_dir("model_checks", "inspection_frontier")


def config(level, mode, K, n_insp):
    return SimulationConfig(
        max_steps=T, n_bees=N, food_mode="finite", patch_resources=RES[mode], reactivation_period=K,
        hive_initial_resources=1e8, foraging_mode=mode, resting_mode=mode, unload_mode=mode,
        nivel_informacion=level, n_insp=n_insp, pizarra="vigente", destino_informado="disperso",
        geometria_parches="simetrica", orden_actualizacion="aleatorio", presupuesto_busqueda="estricto",
        registro_ciclos=True, registro_eventos=True, posiciones_dtype="int16", posiciones_submuestra=1,
        estados_formato="codigos")


def one(args):
    level, mode, K, n_insp = args
    t0 = time.time()
    r = run_simulation(config(level, mode, K, n_insp), seed=SEED)
    c = pd.DataFrame(r["ciclos"]).sort_values(["bee", "start"])
    c["cycle"] = c.groupby("bee").start.shift(-1) - c.start
    trips = inspection_trips(r["ciclos"], r["eventos"])
    ep = inspection_episodes(r["eventos"], r["ciclos"])
    g = 2 if mode == "instant" else 4
    k3 = 3 if mode == "instant" else 2                      # ciclo = g·d + k3 (conteo de reglas)
    forage = c[(c.start_state == "searching informed") & (c.result == "recolecta")].dropna(subset=["cycle"])
    cyc = trips[trips.result == "inspeccion_fallida"].dropna(subset=["cycle"])   # sin manipulación
    closed = ep[ep.reactivado >= 0]
    row = dict(level=level, mode=mode, K=K, n_insp=n_insp,
               n_viajes_insp=len(trips), dur_insp=trips.duration[trips.end >= 0].mean(),
               ciclo_insp=cyc.cycle.mean(), ciclo_insp_sd=cyc.cycle.std(),
               frac_ciclo_analitico=float(np.mean(cyc.cycle == g * cyc.target_cheb + k3)),
               dur_recol=forage.duration.mean(), ciclo_recol=forage.cycle.mean(),
               d_insp=trips.target_cheb.mean(),
               n_episodios=len(closed), p_reactivado=closed.reactivado.mean(),
               viajes_por_episodio=closed.n_viajes.mean(),
               delta1=np.mean([ll[0] for ll in ep.llegadas if ll]),
               segundos=round(time.time() - t0, 1))
    row["K_eq_insp"] = K / row["ciclo_insp"]
    row["K_eq_recol"] = K / row["ciclo_recol"]
    return row, ep.assign(level=level, mode=mode, K=K, n_insp=n_insp)


def main():
    jobs = [(lv, "instant", K, n) for lv in ("I1", "I2") for K in KS for n in NS]
    jobs += [(lv, "incremental", 1000, 12) for lv in ("I1", "I2")]
    with open(OUT / "log.txt", "w") as log, Pool(6) as pool:
        rows, eps = [], []
        for row, ep in pool.imap_unordered(one, jobs):
            rows.append(row)
            eps.append(ep)
            print(row, file=log, flush=True)
    res = pd.DataFrame(rows).sort_values(["mode", "level", "K", "n_insp"])
    ep = pd.concat(eps, ignore_index=True)
    # predicción de P(reactivado) desde las llegadas de la corrida con K = 1000, n_insp = 12
    ref = {lv: ep[(ep.level == lv) & (ep["mode"] == "instant") & (ep.K == 1000) & (ep.n_insp == 12)]
           for lv in ("I1", "I2")}
    res["p_predicha"] = [frontier(ref[lv], K, n) if m == "instant" else np.nan
                         for lv, m, K, n in res[["level", "mode", "K", "n_insp"]].itertuples(index=False)]
    res.to_csv(OUT / "resumen.csv", index=False)
    lleg = ref["I1"].llegadas.explode().dropna().astype(int)
    k = ref["I1"].llegadas.apply(lambda v: list(range(1, len(v) + 1))).explode().dropna().astype(int)
    pd.DataFrame({"k": k.values, "delta": lleg.values}).groupby("k").delta.describe() \
        .to_csv(OUT / "llegadas.csv")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
