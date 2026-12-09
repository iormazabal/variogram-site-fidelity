"""
run_analysis.py — análisis por réplica de un dataset del plan v2.1 (piloto o producción), en
paralelo, con reanudación y log. Es la etapa independiente entre réplicas
(`analysis/por_replica.py`); la agregación entre réplicas va aparte (piloto:
`python studies/wp9_piloto.py --resumen`).

Lee el manifiesto `data/raw/<dataset>/plan_<plan>.json` que escribe `run_parallel_ensemble.py`
y analiza cada réplica simulada:
- **piloto** (`pilot_v2.1`): todas las W candidatas, T_c ∈ {30 000, 50 000, 100 000}, q95
  (`studies/wp9_piloto.py`);
- **producción** (`prod_v2.1`): solo la W de la configuración (columna W del
  manifiesto), T_c = T = 50 000 (ventana larga [20 000, 50 000)) y umbrales con los cuantiles
  90 / 95 / 99 % (95 % es el principal).

Salida: outputs/<dataset>/analisis/por_replica/<clave>{.npz, _ventanas.parquet, _largas.parquet}
(el .npz se escribe al final: su presencia marca la réplica analizada) y el log
outputs/<dataset>/analisis/analisis_log.txt (se agrega al final; también se imprime). Una réplica
que falla deja `<clave>.error.txt` con la traza, no detiene las demás y se reintenta al relanzar.

Reanudación: siempre; se saltan las réplicas con caché completa. Las réplicas del manifiesto que
todavía no se simularon se cuentan como pendientes y no se analizan.

Uso (desde la raíz del repo):
    python run_analysis.py --dataset prod_v2.1 --tanda 1 --workers 4
    python run_analysis.py --dataset pilot_v2.1 --workers 4
--solo <clave> … analiza solo esas réplicas; --t-est, --trunc y --w cambian las opciones solo
para pruebas.
"""

import argparse
import sys
import time
import traceback
from multiprocessing import get_context

# procesos con "spawn" en todas las plataformas: el método con que se produjeron los resultados (macOS) y sin el
# riesgo de bloqueo de "fork" en un proceso con varios hilos (Linux)
Pool = get_context("spawn").Pool
from pathlib import Path

import json

import paths
from analysis import por_replica as pr

PLANES = ("pilot_v2.1", "prod_v2.1")


def clave(t: dict) -> str:
    return f"{t['grupo']}__{t['escenario']}__r{t['replica']}"


def opciones(plan: str, t: dict, prueba: dict) -> pr.Opciones:
    if plan == "pilot_v2.1":
        from studies.wp9_piloto import opciones as op_piloto
        op = op_piloto(t)
    else:
        T = int(t["config"]["max_steps"])
        op = pr.Opciones(ventanas=(int(t["W"]),), trunc=(T,), t_est=20_000, cuantiles=(0.90, 0.95, 0.99))
    if prueba:
        kw = {}
        if prueba.get("t_est") is not None:
            kw["t_est"] = prueba["t_est"]
        if prueba.get("trunc"):
            kw["trunc"] = tuple(prueba["trunc"])
        if prueba.get("w"):
            kw["ventanas"] = (prueba["w"],)
        if prueba.get("n_eq") is not None:
            kw["n_eq"] = prueba["n_eq"]
        op = pr.Opciones(**{**op.__dict__, **kw})
    return op


def _una(job):
    ruta, key, op, k, rep, esc, modo, cache = job
    t0 = time.time()
    try:
        win, lg, res, trans = pr.analizar(ruta, op, k, rep, esc, modo)
        pr.guardar(cache, key, win, lg, res, trans)
        (cache / f"{key}.error.txt").unlink(missing_ok=True)
        return key, "ok", time.time() - t0
    except Exception:
        cache.mkdir(parents=True, exist_ok=True)
        (cache / f"{key}.error.txt").write_text(traceback.format_exc())
        return key, "error", time.time() - t0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Análisis por réplica (paralelo, con reanudación y log).")
    ap.add_argument("--dataset", required=True, help="data/raw/<dataset>/ con su plan_<plan>.json")
    ap.add_argument("--workers", type=int, default=4, help="procesos en paralelo (≈ 3.5–6.6 GB cada uno)")
    ap.add_argument("--tanda", type=int, default=None, help="solo las réplicas de esa tanda (producción)")
    ap.add_argument("--solo", nargs="*", default=None, help="solo esas claves (<grupo>__<escenario>__rN)")
    ap.add_argument("--t-est", type=int, default=None, help="solo pruebas")
    ap.add_argument("--trunc", type=int, nargs="*", default=None, help="solo pruebas")
    ap.add_argument("--w", type=int, default=None, help="solo pruebas")
    ap.add_argument("--n-eq", type=int, default=None, help="solo pruebas")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    root = paths.dataset_dir(a.dataset)
    mans = sorted(root.glob("plan_*.json"))
    if len(mans) != 1:
        raise SystemExit(f"ABORTADO: se esperaba un plan_*.json en {root}, hay {len(mans)}")
    man = json.loads(mans[0].read_text())
    plan = man["plan"]
    if plan not in PLANES:
        raise SystemExit(f"ABORTADO: plan desconocido {plan!r}")
    tareas = man["tareas"]
    if a.tanda is not None:
        if plan != "prod_v2.1":
            raise SystemExit("ABORTADO: --tanda solo vale con el plan de producción")
        tareas = [t for t in tareas if t["tanda"] == a.tanda]
    if a.solo:
        tareas = [t for t in tareas if clave(t) in set(a.solo)]
    out = paths.output_dir(a.dataset, "analisis")
    cache = out / "por_replica"
    prueba = {"t_est": a.t_est, "trunc": a.trunc, "w": a.w, "n_eq": a.n_eq}
    prueba = {k: v for k, v in prueba.items() if v}
    hechas = [t for t in tareas if (cache / f"{clave(t)}.npz").exists()]
    sin_sim = [t for t in tareas if t not in hechas and not (root / t["ruta"]).exists()]
    todo = [t for t in tareas if t not in hechas and t not in sin_sim]
    peso = {"instant": 0, "incremental": 1}
    todo.sort(key=lambda t: (peso.get(t["modo"], 2), t["k"], t["replica"]))
    jobs = [(root / t["ruta"], clave(t), opciones(plan, t, prueba), t["k"], t["replica"], t["escenario"], t["modo"],
             cache) for t in todo]
    log = out / "analisis_log.txt"

    def emit(fh, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        fh.write(line + "\n")
        fh.flush()

    errores = 0
    t0 = time.time()
    with open(log, "a") as fh:
        emit(fh, f"plan {plan}, dataset {a.dataset}" + (f", tanda {a.tanda}" if a.tanda is not None else "") +
             f": {len(tareas)} réplicas; ya analizadas {len(hechas)}; sin simular {len(sin_sim)}; "
             f"por analizar {len(todo)} con {a.workers} proceso(s)")
        if jobs:
            with Pool(a.workers, maxtasksperchild=1) as pool:
                for i, (key, st, dt) in enumerate(pool.imap_unordered(_una, jobs), 1):
                    errores += st == "error"
                    el = time.time() - t0
                    emit(fh, f"{i}/{len(jobs)} {st.upper()} {key} {dt / 60:.1f} min | transcurrido {el / 3600:.2f} h, "
                             f"resta ≈ {el / i * (len(jobs) - i) / 3600:.2f} h")
        if errores:
            emit(fh, f"TERMINADO CON ERRORES: {errores} réplica(s); ver *.error.txt en {cache} y relanzar")
            return 1
        emit(fh, f"ANÁLISIS COMPLETO: {len(hechas) + len(jobs)}/{len(tareas)} réplicas analizadas"
                 + (f" ({len(sin_sim)} sin simular)" if sin_sim else "") + f" en {(time.time() - t0) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
