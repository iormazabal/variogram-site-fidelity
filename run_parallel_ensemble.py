"""
run_parallel_ensemble.py

Script de producción: corre las 6 familias de escenario del proyecto con sus
réplicas EN PARALELO, usando varios procesos del sistema operativo (N_WORKERS;
con N_WORKERS = 1 la ejecución es secuencial). Reemplaza a run_ensemble.py
(ahora en legacy/scripts/).

Cómo funciona, para quien no haya usado multiprocessing en Python antes:

- Cada réplica de cada escenario es una tarea 100% independiente: tiene su propia
  semilla y no comparte NADA de estado con ninguna otra réplica. Eso hace que este
  problema sea "vergonzosamente paralelizable" (embarrassingly parallel): no hay
  que coordinar nada entre tareas mientras corren.
- Se arma una lista con TODAS las tareas (escenario, id de réplica) de antemano.
  NO se reparten "a mano" por núcleo. Un grupo fijo de N_WORKERS procesos
  trabajadores va tomando tareas de esa lista, una por una, cada vez que alguno
  termina la suya y queda libre. Esto ya balancea la carga solo, incluso si
  algunas réplicas tardan un poco más que otras.
- N_WORKERS, por defecto, es os.cpu_count() (todos los núcleos lógicos
  disponibles en la máquina donde se ejecuta esto). Se puede fijar a un número
  más chico si se quiere dejar algún núcleo libre para el resto del sistema, o
  si la memoria RAM es una limitante (cada trabajador activo mantiene su propia
  copia de los arreglos de la simulación en memoria al mismo tiempo).

Requiere el bloque `if __name__ == "__main__":` (ya incluido más abajo) para
funcionar correctamente en todas las plataformas.

Uso (el dataset de salida es obligatorio; ver paths.py):
    python run_parallel_ensemble.py --dataset v2.1_instant
    python run_parallel_ensemble.py --dataset v2.0_instant --overwrite   # reemplaza réplicas existentes

Plan del piloto v2.1 (model/escenarios.py, PILOTO): 16 configuraciones
× 5 réplicas = 80 corridas, semillas explícitas del rango reservado para el piloto, salida en
data/raw/<dataset>/<modo>_N<N>/<escenario>/replica_XXX.npz (+ 2 parquet):
    python run_parallel_ensemble.py --plan pilot_v2.1 --dataset pilot_v2.1 --workers 7
    python run_parallel_ensemble.py --plan pilot_v2.1 --dataset pilot_v2.1 --workers 7 --reanudar
--reanudar salta las réplicas completas (su .npz existe) y corre solo las que faltan. Cada
réplica se escribe en una carpeta temporal `.parcial_replica_XXX/` junto a su destino y se
mueve al terminar (primero los parquet, al final el .npz), así que un .npz presente implica
una réplica completa. En la raíz del dataset queda `plan_<plan>.json` (tareas, semillas,
versión del modelo y commit); al reanudar debe coincidir con el plan actual.
--max-steps, --n-bees y --replicas cambian el plan solo para pruebas (las semillas no cambian).

Plan de producción v2.1 (model/escenarios.py, PLAN_PRODUCCION):
61 configuraciones, 760 réplicas, T = 50 000, semillas
del rango de producción, salida en data/raw/<dataset>/<modo>_N1000[sufijo]/<escenario>/. Se
corre por tandas de una noche (`escenarios.TANDAS`); el manifiesto `plan_prod_v2.1.json` lleva
el plan completo y debe coincidir en todas las tandas (si el plan cambió, aborta):
    python run_parallel_ensemble.py --plan prod_v2.1 --dataset prod_v2.1 --tanda 1 --workers 6
    python run_parallel_ensemble.py --plan prod_v2.1 --dataset prod_v2.1 --tanda 1 --workers 6 --reanudar

Protección de datos: si la carpeta de algún escenario ya
contiene réplicas (replica_*.npz), el script aborta ANTES de simular nada,
salvo que se pase --overwrite (reemplaza) o, en el plan del piloto, --reanudar (completa).
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

# procesos con "spawn" en todas las plataformas: el método con que se produjeron los resultados (macOS) y sin el
# riesgo de bloqueo de "fork" en un proceso con varios hilos (Linux)
SPAWN = get_context("spawn")
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable, List

import paths
from model import MODEL_VERSION
from model import escenarios
from model.config import SimulationConfig
from model.simulation import _git_commit, run_simulation, save_replica

# ============================================================
# == CONFIGURACIÓN ==========================================
# ============================================================
BASE_CONFIG = SimulationConfig(
    max_steps=100_000,
    n_bees=1000,
    hive_position=(0, 0),
    patches_centers=[(10, 10), (10, -10), (-10, 10), (-10, -10)],
    patch_side=8,

    patch_resources=1_500_000.0,
    hive_initial_resources=100_000_000.0,

    max_search_steps=30,
    max_gather=15,
    alpha=1.0,

    foraging_mode="instant",
    resting_mode="instant",
    unload_mode="instant",
)

N_REPLICAS = 50
REACTIVATION_PERIOD = 1000

# Cuántos procesos trabajadores usar. None = os.cpu_count() (todos los núcleos).
# Para dejar 1 núcleo libre para el resto del sistema, usar: max(1, os.cpu_count() - 1)
N_WORKERS = 3 #os.cpu_count()

SCENARIOS = [
    replace(BASE_CONFIG, food_mode="infinite", recruitment_enabled=False),
    replace(BASE_CONFIG, food_mode="infinite", recruitment_enabled=True),
    replace(BASE_CONFIG, food_mode="finite",   recruitment_enabled=False, reactivation_period=0),
    replace(BASE_CONFIG, food_mode="finite",   recruitment_enabled=False, reactivation_period=REACTIVATION_PERIOD),
    replace(BASE_CONFIG, food_mode="finite",   recruitment_enabled=True,  reactivation_period=0),
    replace(BASE_CONFIG, food_mode="finite",   recruitment_enabled=True,  reactivation_period=REACTIVATION_PERIOD),
]


def check_output_dirs(output_dirs: Iterable[Path], overwrite: bool) -> List[Path]:
    """Devuelve las carpetas que ya contienen réplicas. Si hay alguna y
    overwrite es False, lanza FileExistsError sin tocar nada en disco."""
    occupied = sorted({Path(d) for d in output_dirs if any(Path(d).glob("replica_*.npz"))})
    if occupied and not overwrite:
        listing = "\n".join(f"  - {d}" for d in occupied)
        raise FileExistsError(
            f"{len(occupied)} carpeta(s) de salida ya contienen réplicas:\n{listing}\n"
            "No se simuló nada. Use otro --dataset o pase --overwrite para reemplazarlas."
        )
    return occupied


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Corre las 6 familias de escenario en paralelo.")
    parser.add_argument("--dataset", required=True,
                        help="Nombre del dataset de salida: data/raw/<dataset>/ (ver paths.py)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Permite reemplazar réplicas existentes en las carpetas de salida")
    parser.add_argument("--plan", choices=("v2.0", "pilot_v2.1", "prod_v2.1"), default="v2.0",
                        help="v2.0: los 6 escenarios de producción originales (por defecto); "
                             "pilot_v2.1: el piloto WP9 (model/escenarios.py, PILOTO); "
                             "prod_v2.1: la producción (PLAN_PRODUCCION), por tandas")
    parser.add_argument("--workers", type=int, default=None,
                        help="Procesos en paralelo (por defecto N_WORKERS)")
    parser.add_argument("--reanudar", action="store_true",
                        help="Planes v2.1: salta las réplicas completas y corre las que faltan")
    parser.add_argument("--tanda", type=int, default=None,
                        help="Plan prod_v2.1: corre solo esa tanda (escenarios.TANDAS); obligatorio")
    parser.add_argument("--max-steps", type=int, default=None, help="Solo pruebas")
    parser.add_argument("--n-bees", type=int, default=None, help="Solo pruebas")
    parser.add_argument("--replicas", type=int, default=None, help="Solo pruebas")
    args = parser.parse_args(argv)
    if args.overwrite and args.reanudar:
        parser.error("--overwrite y --reanudar son excluyentes")
    if args.plan == "v2.0" and (args.reanudar or args.max_steps or args.n_bees or args.replicas):
        parser.error("--reanudar, --max-steps, --n-bees y --replicas solo valen con los planes v2.1")
    if args.plan == "prod_v2.1" and args.tanda is None:
        parser.error("--plan prod_v2.1 requiere --tanda (ver model/escenarios.py, TANDAS)")
    if args.plan != "prod_v2.1" and args.tanda is not None:
        parser.error("--tanda solo vale con --plan prod_v2.1")
    return args


def _run_one_replica(config: SimulationConfig, replica_id: int, output_dir: Path):
    """'Función de trabajo': esto es lo que efectivamente corre DENTRO de cada
    proceso trabajador. Tiene que ser una función a nivel de módulo (no anidada
    ni un lambda) para que Python pueda 'empaquetarla' (pickle) y enviarla a
    ese otro proceso."""
    results = run_simulation(config)
    out_path = output_dir / f"replica_{replica_id:03d}.npz"
    save_replica(results, config, out_path)
    return config.scenario_name(), replica_id, results["seed"]


def _run_task(config: SimulationConfig, seed: int, out_path: Path):
    """Tarea del plan pilot_v2.1: una réplica con semilla explícita, escrita de forma atómica
    (carpeta `.parcial_<nombre>/` y os.replace; el .npz se mueve al final)."""
    t0 = time.time()
    results = run_simulation(config, seed=seed)
    tmp = out_path.parent / f".parcial_{out_path.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    save_replica(results, config, tmp / out_path.name)
    for f in sorted(tmp.iterdir(), key=lambda f: f.suffix == ".npz"):    # parquet primero
        os.replace(f, out_path.parent / f.name)
    tmp.rmdir()
    return str(out_path), seed, time.time() - t0


def _plan_manifest(tasks, args) -> dict:
    extra = ("bloque", "tanda", "W")                       # solo en el plan de producción
    return {"plan": args.plan, "dataset": args.dataset, "model_version": MODEL_VERSION,
            "tareas": [{"k": t["k"], "escenario": t["escenario"], "modo": t["modo"], "n_bees": t["n_bees"],
                        "grupo": t["grupo"], "replica": t["replica"], "seed": t["seed"],
                        **{e: t[e] for e in extra if e in t},
                        "ruta": str(t["ruta"].relative_to(paths.dataset_dir(args.dataset))),
                        "config": asdict(t["config"])} for t in tasks]}


def main_pilot(args):
    root = paths.dataset_dir(args.dataset)
    kw = {k: v for k, v in (("max_steps", args.max_steps), ("replicas", args.replicas),
                            ("n_bees", args.n_bees)) if v is not None}
    prod = args.plan == "prod_v2.1"
    tasks = escenarios.plan_produccion(**kw) if prod else escenarios.plan_piloto(**kw)
    for t in tasks:
        t["ruta"] = paths.scenario_dir(args.dataset, t["config"].scenario_name(), t["grupo"]) / \
            f"replica_{t['replica']:03d}.npz"
    sel = [t for t in tasks if not prod or t["tanda"] == args.tanda]       # producción: una tanda
    if prod and not sel:
        raise SystemExit(f"ABORTADO: la tanda {args.tanda} no existe (ver escenarios.TANDAS)")
    dirs = {t["ruta"].parent for t in sel}
    if not args.reanudar:
        occupied = check_output_dirs(dirs, args.overwrite)
        if occupied:
            print(f"ATENCIÓN: --overwrite activo; se reemplazarán réplicas en {len(occupied)} carpeta(s).")
    manifest = json.loads(json.dumps(_plan_manifest(tasks, args), default=str))   # como queda en disco
    mpath = root / f"plan_{args.plan}.json"
    # el manifiesto debe coincidir al reanudar y, en producción, entre tandas (salvo --overwrite)
    if mpath.exists() and (args.reanudar or (prod and not args.overwrite)):
        old = json.loads(mpath.read_text())
        if old["tareas"] != manifest["tareas"]:
            raise SystemExit(f"ABORTADO: {mpath} no coincide con el plan actual; no se corre ni se reanuda.")
    root.mkdir(parents=True, exist_ok=True)
    if not (mpath.exists() and prod):                    # producción: el manifiesto no se reescribe
        mpath.write_text(json.dumps({**manifest, "git_commit": _git_commit()}, indent=1, default=str))
    todo = [t for t in sel if not (args.reanudar and t["ruta"].exists())]
    # las más largas primero (instant N = 1000): mejor reparto de la carga
    peso = {("instant", 1000): 0, ("incremental", 1000): 1, ("instant", 250): 2, ("incremental", 250): 3}
    todo.sort(key=lambda t: (peso.get((t["modo"], t["n_bees"]), 9), t["k"], t["replica"]))
    workers = args.workers or N_WORKERS
    print(f"Plan {args.plan}" + (f", tanda {args.tanda}" if prod else "") + f": {len(sel)} tareas; "
          f"ya completas {len(sel) - len(todo)}; "
          f"por correr {len(todo)} con {workers} proceso(s). Dataset: {root}", flush=True)
    t0, done, failed = time.time(), 0, []
    with ProcessPoolExecutor(max_workers=workers, mp_context=SPAWN) as executor:
        futures = {executor.submit(_run_task, t["config"], t["seed"], t["ruta"]): t for t in todo}
        for future in as_completed(futures):
            t = futures[future]
            name = f"{t['grupo']}/{t['escenario']} réplica {t['replica']} (seed={t['seed']})"
            try:
                _, _, dt = future.result()
                done += 1
                el = time.time() - t0
                eta = el / done * (len(todo) - done - len(failed))
                print(f"[{time.strftime('%H:%M:%S')}] OK {done + len(failed)}/{len(todo)} {name} "
                      f"{dt / 60:.1f} min | transcurrido {el / 3600:.2f} h, resta ≈ {eta / 3600:.2f} h", flush=True)
            except Exception as exc:                          # sigue con las demás
                failed.append(name)
                print(f"[{time.strftime('%H:%M:%S')}] FALLÓ {name}: {exc!r}", flush=True)
    if failed:
        print(f"TERMINADO CON ERRORES: {len(failed)} réplica(s) fallaron; relanzar con --reanudar.", flush=True)
        return 1
    fin = f"TANDA {args.tanda} COMPLETA" if prod else "PILOTO COMPLETO"
    print(f"{fin}: {len(sel)}/{len(sel)} réplicas en {(time.time() - t0) / 3600:.2f} h.", flush=True)
    return 0


# ============================================================
# == RUN =====================================================
# ============================================================
def main(argv=None):
    args = parse_args(argv)
    if args.plan in ("pilot_v2.1", "prod_v2.1"):
        return main_pilot(args)
    output_root = paths.dataset_dir(args.dataset)

    # -- protección contra sobrescritura: abortar ANTES de simular si ya hay réplicas --
    occupied = check_output_dirs(
        (output_root / config.scenario_name() for config in SCENARIOS), args.overwrite
    )
    if occupied:
        print(f"ATENCIÓN: --overwrite activo; se reemplazarán réplicas en {len(occupied)} carpeta(s).")

    print(f"Dataset de salida: {output_root}")
    print(f"Usando {N_WORKERS} proceso(s) en paralelo.")

    # -- armamos TODAS las tareas de antemano: (config, id de réplica, carpeta) --
    tasks = []
    for config in SCENARIOS:                      # for escenarios
        output_dir = output_root / config.scenario_name()
        for replica_id in range(N_REPLICAS):       # for réplicas
            tasks.append((config, replica_id, output_dir))

    print(f"Total de tareas a correr: {len(tasks)} "
          f"({len(SCENARIOS)} escenarios x {N_REPLICAS} réplicas)")

    # -- las repartimos entre los N_WORKERS procesos trabajadores --
    with ProcessPoolExecutor(max_workers=args.workers or N_WORKERS, mp_context=SPAWN) as executor:
        futures = [executor.submit(_run_one_replica, *task) for task in tasks]
        for future in as_completed(futures):
            scenario_name, replica_id, seed = future.result()
            print(f"[{scenario_name}] réplica {replica_id} lista (seed={seed})")

    print("Listo.")


if __name__ == "__main__":
    try:
        sys.exit(main() or 0)
    except FileExistsError as exc:
        raise SystemExit(f"ABORTADO: {exc}")
