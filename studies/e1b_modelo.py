"""
e1b_modelo.py — estudio de F_osc y de la firma estática, puntos (5) y (5b), con el modelo. Comprobación con corridas cortas, no de producción; no cambia `model/`.

Corridas cortas con las reglas nuevas (destino disperso, geometría simétrica, orden
aleatorio, presupuesto estricto, pizarra vigente), recursos infinitos, N = 100, 4 semillas
por configuración, en los dos modos (instant: T = 4000, ventana [1000, 4000); incremental:
T = 10 000, ventana [2500, 10 000)):
- `Rinf-I1` (fieles), `C-a` (`control_destino="aleatorio_parche"`, base I1), `Rinf-I0` y `Rinf-I2`.

Por réplica y abeja, en la ventana: D′_i (M4, T̄_i nido → nido), Φ_i y R₁,i
(`fidelity.static_signature`, ρ > 2), sobre la trayectoria y sobre dos sustitutos
construidos a partir de ella (`analysis/exchangeable.py`): el **nulo de individuo
intercambiable**, con el reparto w de la colonia en la ventana, y el mismo
con w uniforme. Descomposición de la varianza direccional dentro y entre abejas
(`fidelity.directional_decomposition`).

Resumen por configuración (semillas agrupadas): medianas; fracción de abejas sobre el
cuantil 95 % del nulo ponderado de la misma configuración (`frac_sobre_q95`); |Σ w_j ê_j|²
(el C(T) del nulo en I2 es |Σ w_j ê_j|²·⟨ρρ′⟩ > 0).

Uso:  python studies/e1b_modelo.py   (≈ 2 min con 6 procesos)
Salida: outputs/detectability/profiles/{modelo_abejas.csv, modelo_resumen.csv, modelo_descomposicion.csv,
        histogramas_modelo.png, modelo_log.txt}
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
from analysis import exchangeable as ex  # noqa: E402
from analysis.fidelity import directional_decomposition, fidelity_from_positions, static_signature  # noqa: E402
from model.config import SimulationConfig  # noqa: E402
from model.flower_patch import FlowerPatch  # noqa: E402
from model.simulation import run_simulation  # noqa: E402

N, SEEDS = 100, range(4)
MODES = {"instant": (4000, 1000), "incremental": (10_000, 2500)}
CONFIGS = {"R∞-I1": ("I1", "ninguno"), "C-a": ("I1", "aleatorio_parche"), "R∞-I0": ("I0", "ninguno"),
           "R∞-I2": ("I2", "ninguno")}
SEED0 = 2026_09_29
OUT = paths.output_dir("detectability", "profiles")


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
    X = r["all_positions"]
    trips = pd.DataFrame(r["ciclos"])
    centers = [tuple(c) for c in cfg.patches_centers]
    cells = [FlowerPatch._generate_cells(c, cfg.patch_side, "simetrica") for c in centers]
    rng = np.random.default_rng(np.random.SeedSequence([SEED0, 700, seed, list(CONFIGS).index(name),
                                                        list(MODES).index(mode)]))
    W = T - T0
    null_w = ex.exchangeable_null(X, trips, rng, centers, t0=T0, window=W, patch_cells=cells)
    null_u = ex.exchangeable_null(X, trips, rng, centers, t0=T0, window=W, w=[0.25] * 4, patch_cells=cells)
    rows, dec = [], []
    for kind, Y, t0 in (("trayectoria", X, T0), ("nulo_ponderado", null_w["X"], 0), ("nulo_uniforme", null_u["X"], 0)):
        tr = trips if kind == "trayectoria" else trips.assign(start=trips.start - T0, end=np.where(
            trips.end >= 0, trips.end - T0, trips.end))
        fd = fidelity_from_positions(Y, tr, t0=t0, window=W)
        s = static_signature(Y, t0=t0, window=W)
        rows.append(pd.DataFrame({"modo": mode, "config": name, "semilla": seed, "serie": kind, "bee": np.arange(N),
                                  "D": fd["D_abeja_T"], "Phi": s["Phi"], "R1": s["R1"], "n_fuera": s["n_fuera"]}))
        dec.append({"modo": mode, "config": name, "semilla": seed, "serie": kind, **directional_decomposition(s)})
    w = null_w["w"]
    e = np.array([np.array(c, float) / np.hypot(*c) for c in centers])
    extra = {"modo": mode, "config": name, "semilla": seed, "w": np.round(w, 3).tolist(),
             "Sw_e2": float(np.sum((w[:, None] * e).sum(axis=0) ** 2)),
             "T_medio": fd["T_colonia"]}
    return pd.concat(rows, ignore_index=True), dec, extra


def summarize(bees):
    rows = []
    for (mode, name), g in bees.groupby(["modo", "config"], sort=False):
        ref = g[g.serie == "nulo_ponderado"]
        for kind, h in g.groupby("serie", sort=False):
            row = {"modo": mode, "config": name, "serie": kind}
            for st in ("D", "Phi", "R1"):
                q = np.nanquantile(ref[st], 0.95)
                v = h[st].to_numpy(float)
                v = v[np.isfinite(v)]
                row.update({f"{st}_mediana": float(np.median(v)), f"{st}_q95_nulo_pond": float(q),
                            f"{st}_frac_sobre_q95": float(np.mean(v > q))})
            rows.append(row)
    return pd.DataFrame(rows)


def plot(bees):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    colors = {"R∞-I1": "#2a6fbb", "C-a": "#999999", "R∞-I0": "#e08214", "R∞-I2": "#1a9850"}
    for i, mode in enumerate(MODES):
        for j, (st, lab) in enumerate((("D", "D′ᵢ"), ("Phi", "Φᵢ"), ("R1", "R₁,ᵢ"))):
            ax = axs[i, j]
            bins = np.linspace(-0.2 if st == "D" else 0, 1, 49)
            for name, c in colors.items():
                v = bees[(bees.modo == mode) & (bees.config == name) & (bees.serie == "trayectoria")][st]
                ax.hist(v.dropna(), bins=bins, histtype="step", lw=1.6, color=c, density=True, label=name)
            v = bees[(bees.modo == mode) & (bees.config == "R∞-I2") & (bees.serie == "nulo_ponderado")][st]
            ax.hist(v.dropna(), bins=bins, histtype="step", lw=1.2, ls="--", color="#1a9850", density=True,
                    label="nulo ponderado de R∞-I2")
            ax.set_title(f"{mode}: {lab}", fontsize=10)
            ax.set_yticks([])
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("E1b (5, 5b): firmas por abeja en el modelo (N = 100, 4 semillas por configuración).", fontsize=10)
    fig.savefig(OUT / "histogramas_modelo.png", dpi=140)
    plt.close(fig)


def main():
    t = time.time()
    jobs = [(m, c, s) for m in MODES for c in CONFIGS for s in SEEDS]
    with Pool(6) as p:
        res = p.map(one, jobs, chunksize=1)
    bees = pd.concat([r[0] for r in res], ignore_index=True)
    dec = pd.DataFrame([d for r in res for d in r[1]])
    extra = pd.DataFrame([r[2] for r in res])
    bees.to_csv(OUT / "modelo_abejas.csv", index=False)
    summ = summarize(bees)
    summ.to_csv(OUT / "modelo_resumen.csv", index=False)
    dsum = dec.groupby(["modo", "config", "serie"], sort=False)[["total", "dentro", "entre", "R_colonia",
                                                                  "R_entre"]].mean().reset_index()
    dsum.to_csv(OUT / "modelo_descomposicion.csv", index=False)
    plot(bees)
    pd.set_option("display.width", 250)
    with open(OUT / "modelo_log.txt", "w") as f:
        f.write(f"E1b (5, 5b), N = {N}, semillas {list(SEEDS)}\n\nReparto w y |Σ w_j ê_j|² por réplica:\n")
        f.write(extra.round(3).to_string(index=False))
        f.write("\n\nResumen (frac_sobre_q95: fracción de abejas sobre el cuantil 95 % del nulo ponderado de "
                "la misma configuración):\n")
        f.write(summ.round(3).to_string(index=False))
        f.write("\n\nDescomposición de la varianza direccional (media de las semillas):\n")
        f.write(dsum.round(3).to_string(index=False))
        f.write(f"\n\n{time.time() - t:.0f} s\n")
    print((OUT / "modelo_log.txt").read_text())


if __name__ == "__main__":
    main()
