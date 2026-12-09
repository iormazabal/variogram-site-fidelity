"""
wp9_piloto.py — análisis del piloto v2.1 (`pilot_v2.1`, 110 réplicas).

Etapa 1 (por réplica, en paralelo; caché en outputs/pilot_v2.1/analisis/por_replica/): el
análisis de `analysis/por_replica.py` con las opciones del piloto: todas las W candidatas
({600, 1200, 2400} en instant, {3000, 6000} en incremental), tres truncados de la ventana larga
(T_c = 30 000, 50 000 y 100 000, desde 20 000) y el umbral del q95. La ejecuta
`run_analysis.py --dataset pilot_v2.1` (o este script con `--replicas`, equivalente).

Etapa 2 (`--resumen`): tablas, figuras y log en outputs/pilot_v2.1/analisis/
(`studies/wp9_piloto_resumen.py`).

Uso:  python run_analysis.py --dataset pilot_v2.1 --workers 4
      python studies/wp9_piloto.py --resumen
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis.por_replica import Opciones  # noqa: E402

DATASET = "pilot_v2.1"
OUT = paths.output_dir(DATASET, "analisis")
CACHE = OUT / "por_replica"
VENTANAS = {"instant": (600, 1200, 2400), "incremental": (3000, 6000)}
T_EST = 20_000                                        # inicio de la ventana estacionaria (§9.3)
TRUNC = (30_000, 50_000, 100_000)


def opciones(t) -> Opciones:
    """Opciones del piloto para la tarea `t` del manifiesto."""
    return Opciones(ventanas=VENTANAS[t["modo"]], trunc=TRUNC, t_est=T_EST, cuantiles=(0.95,))


def _manifest():
    return json.loads((paths.dataset_dir(DATASET) / "plan_pilot_v2.1.json").read_text())["tareas"]


def _key(t):
    return f"{t['grupo']}__{t['escenario']}__r{t['replica']}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicas", action="store_true")
    ap.add_argument("--resumen", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--solo", nargs="*")
    a = ap.parse_args()
    if a.replicas:
        import run_analysis
        run_analysis.main(["--dataset", DATASET, "--workers", str(a.workers)] + (["--solo", *a.solo] if a.solo else []))
    if a.resumen:
        from studies.wp9_piloto_resumen import main as resumen
        resumen()
