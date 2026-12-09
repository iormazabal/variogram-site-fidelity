"""
wp9_pico_fondo.py — tarea 0(c) previa al piloto v2.1: cociente pico/fondo
(validación cruzada con análisis de recursiones; "Claude Code estimó ≈ 10 con fidelidad,
frente a ≈ 3.3 en el control de parche aleatorio por viaje, con CV = 0.1 [Propuesta; no
verificado; se medirá con M5 antes del piloto v2.1]").

Definición (a la Riotte-Lambert et al. 2013): serie binaria de presencia de cada
abeja en un área definida de antemano, x_ij(t) = 1 si la abeja i está en una celda del parche j
(64 celdas, geometría simétrica). Espectro de Welch de M5 (`analysis.spectrum.welch`, Hann,
detrend constante, nperseg = 512 como en la etapa E; sensibilidad 256 y 1024) sobre la serie
real (x, 0). **Cociente pico/fondo** = `peak_statistic`: máximo de la potencia en
[0.8/T̄, 1.2/T̄] (T̄ nido → nido de la colonia) dividido por la potencia media del mismo
espectro en f > 0. Se reporta:
- **principal:** el cociente de la serie del parche **dominante** de cada abeja (el de más
  pasos de presencia en la ventana), mediana sobre abejas y semillas;
- **concentración de la línea** en el parche dominante: potencia de la banda en el parche
  dominante / suma de las cuatro (1 con fidelidad perfecta; ≈ 1/4–1/2 si la línea está
  repartida);
- la serie de presencia en el **nido** (x = 1 en el origen) como referencia: detecta el ciclo
  con o sin fidelidad (solo depende de |r|).

Corridas (las de `studies/e1b_modelo.py`): reglas nuevas, recursos infinitos, N = 100, 4
semillas; `Rinf-I1` frente a `C-a` (`control_destino="aleatorio_parche"`, base I1); instant
T = 4000, ventana [1000, 4000); incremental T = 10 000, ventana [2500, 10 000). CV del ciclo
del modelo: 0.136 y 0.100 (la Guía estimó con CV = 0.1).

Uso:  python studies/wp9_pico_fondo.py   (≈ 1 min con 6 procesos)
Salida: outputs/model_checks/floor_and_peak/pico_fondo_abejas.csv, pico_fondo.csv, pico_fondo_log.txt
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
from analysis.cycles import completed_trips  # noqa: E402
from analysis.spectrum import band_power, peak_statistic, welch  # noqa: E402
from model.config import SimulationConfig  # noqa: E402
from model.flower_patch import FlowerPatch  # noqa: E402
from model.simulation import run_simulation  # noqa: E402

N, SEEDS = 100, range(4)
MODES = {"instant": (4000, 1000), "incremental": (10_000, 2500)}
CONFIGS = {"R∞-I1": ("I1", "ninguno"), "C-a": ("I1", "aleatorio_parche")}
NPERSEG = (512, 256, 1024)
OUT = paths.output_dir("model_checks", "floor_and_peak")


def presence(X, cells):
    """(W, N) booleano: la abeja está en alguna de las `cells`."""
    code = X[..., 0].astype(np.int64) * 100_003 + X[..., 1].astype(np.int64)
    keys = np.array([x * 100_003 + y for x, y in cells], np.int64)
    return np.isin(code, keys)


def as_positions(b):
    Y = np.zeros(b.shape + (2,), float)
    Y[..., 0] = b
    return Y


def one(args):
    mode, name, seed = args
    T, T0 = MODES[mode]
    info, ctrl = CONFIGS[name]
    cfg = SimulationConfig(max_steps=T, n_bees=N, food_mode="infinite", hive_initial_resources=1e8,
                           foraging_mode=mode, resting_mode=mode, unload_mode=mode, registro_ciclos=True,
                           registro_eventos=True, destino_informado="disperso", geometria_parches="simetrica",
                           orden_actualizacion="aleatorio", presupuesto_busqueda="estricto", pizarra="vigente",
                           nivel_informacion=info, control_destino=ctrl)
    r = run_simulation(cfg, seed=seed)
    X = np.asarray(r["all_positions"])[T0:T]
    Tm = float(completed_trips(pd.DataFrame(r["ciclos"]), T0, T).period.mean())
    cells = [FlowerPatch._generate_cells(tuple(c), cfg.patch_side, "simetrica") for c in cfg.patches_centers]
    pres = np.stack([presence(X, c) for c in cells])             # (4, W, N)
    dom = pres.sum(axis=1).argmax(axis=0)                         # parche dominante de cada abeja
    nest = (X[..., 0] == 0) & (X[..., 1] == 0)
    rows = []
    for nps in NPERSEG:
        with np.errstate(invalid="ignore"):                      # parches sin presencia: 0/0
            pk = np.stack([peak_statistic(welch(as_positions(pres[j]), nps, per_bee=True), Tm)["height"]
                           for j in range(4)])                    # (4, N)
        bp = np.stack([band_power(welch(as_positions(pres[j]), nps, per_bee=True), 0.8 / Tm, 1.2 / Tm)
                       for j in range(4)])
        pk_nest = peak_statistic(welch(as_positions(nest), nps, per_bee=True), Tm)["height"]
        idx = np.arange(N)
        rows.append(pd.DataFrame({
            "modo": mode, "config": name, "semilla": seed, "nperseg": nps, "bee": idx, "T_medio": Tm,
            "parche_dominante": dom, "frac_dominante": pres.sum(axis=1)[dom, idx] / np.maximum(pres.sum(axis=(0, 1)), 1),
            "pico_fondo_dominante": pk[dom, idx], "concentracion_linea": bp[dom, idx] / bp.sum(axis=0),
            "pico_fondo_nido": pk_nest}))
    return pd.concat(rows, ignore_index=True)


def main():
    t = time.time()
    jobs = [(m, c, s) for m in MODES for c in CONFIGS for s in SEEDS]
    with Pool(6) as p:
        res = p.map(one, jobs, chunksize=1)
    bees = pd.concat(res, ignore_index=True)
    bees.to_csv(OUT / "pico_fondo_abejas.csv", index=False)
    cols = ["pico_fondo_dominante", "concentracion_linea", "pico_fondo_nido", "frac_dominante"]
    g = bees.groupby(["modo", "nperseg", "config"], sort=False)
    summ = g[cols].median().add_suffix("_mediana").join(g[["pico_fondo_dominante"]].quantile(0.05).add_suffix("_q05")) \
        .join(g[["pico_fondo_dominante"]].quantile(0.95).add_suffix("_q95")).join(g["T_medio"].mean()).reset_index()
    ratio = summ.pivot_table(index=["modo", "nperseg"], columns="config", values="pico_fondo_dominante_mediana")
    ratio["cociente_I1_sobre_Ca"] = ratio["R∞-I1"] / ratio["C-a"]
    summ.to_csv(OUT / "pico_fondo.csv", index=False)
    pd.set_option("display.width", 250)
    txt = (f"Tarea 0(c) de WP9: cociente pico/fondo de la Guía §20.3 con M5 (N = {N}, semillas {list(SEEDS)})\n"
           f"Predicción de la Guía (CV = 0.1): ≈ 10 con fidelidad, ≈ 3.3 en C-a (cociente ≈ 3).\n\n"
           f"Medianas por abeja (serie del parche dominante; q05 y q95 entre abejas):\n{summ.round(3).to_string(index=False)}\n\n"
           f"Cociente de las medianas, R∞-I1 / C-a:\n{ratio.round(3).to_string()}\n\n{time.time() - t:.0f} s\n")
    (OUT / "pico_fondo_log.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
