"""Cross-platform check: re-simulates production replicates from their seeds and compares them
with the reference hashes (`reference_hashes.json`).

The reference was produced on the authors' machine: the 17 replicates were re-simulated from their
seeds and found identical, bit for bit, to the files of the production runs (checked against the batch
manifests). Here each replicate is simulated again in memory on this machine and hashed with the same
canonical form; every array and every column of the two event tables must give the same sha256. If one
differs, the first differing block of steps or rows is reported. The script is self-contained: it needs only
`reference_hashes.json` (next to it), `model/` and `paths.py`.

Canonical form: numeric and boolean arrays, sha256 of `dtype.str`, the shape and the C-order bytes (defined
for little-endian machines); string arrays, sha256 of the shape and the UTF-8 strings joined by NUL; the two
event tables column by column. Arrays along time are also hashed in blocks of steps, and tables in blocks of
rows, to locate a difference.

    python reproduce/verify_crossplatform.py                 # quick: 3 replicates (1.2-3.2 min each)
    python reproduce/verify_crossplatform.py --set full      # the 17 replicates
    python reproduce/verify_crossplatform.py --only 1 6 --workers 2

Exit code: 0 all identical; 1 some replicate differs; 2 error. Bit-for-bit identity is established for
NumPy 1.26.4 (the version of the reference); other versions are reported but not rejected in advance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from dataclasses import asdict
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parent / "reference_hashes.json"


def find_root() -> Path:
    """Root of the repository or of the reproduction package: the first parent folder with
    `paths.py` and `model/`. Inserted at the front of sys.path so that `model`, `analysis` and
    `paths` import from there."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "paths.py").is_file() and (parent / "model").is_dir():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise SystemExit("ERROR: no folder with paths.py and model/ above " + str(Path(__file__).parent))


ROOT = find_root()
_REF = json.loads(REFERENCE.read_text())
BLOCK_STEPS = _REF["hashing"]["block_steps"]
BLOCK_ROWS = _REF["hashing"]["block_rows"]
ARRAY_KEYS = tuple(_REF["hashing"]["array_keys"])
TABLES = tuple(_REF["hashing"]["tables"])
TIME_AXIS = {"patch_resources_history": 1}
# verification set: id -> (group, scenario, replicate, seed, what it exercises), from the reference
VERIFICATION_SET = {int(i): (r["group"], r["scenario"], r["replicate"], r["seed"], r["exercises"])
                    for i, r in _REF["replicates"].items()}
SETS = {k: tuple(v) for k, v in _REF["sets"].items()}


def _is_string(a: np.ndarray) -> bool:
    return a.dtype.kind in "OU"


def hash_array(a) -> str:
    """Canonical sha256 of one array (see the module docstring)."""
    a = np.asarray(a)
    h = hashlib.sha256()
    if _is_string(a):
        h.update(f"str|{a.shape}|".encode())
        h.update("\0".join(str(x) for x in a.ravel(order="C")).encode("utf-8"))
    else:
        # copy(order="C") keeps the shape (np.ascontiguousarray would turn a 0-d array, such as
        # final_hive_resources, into shape (1,)); reshape(-1) gives the bytes of any shape
        a = a if a.flags.c_contiguous else a.copy(order="C")
        h.update(f"{a.dtype.str}|{a.shape}|".encode())
        h.update(memoryview(a.reshape(-1)).cast("B") if a.size else b"")
    return h.hexdigest()


def block_hashes(a, block: int, axis: int = 0) -> list[str]:
    """Hashes of consecutive blocks of `block` entries along `axis` (the last one may be shorter)."""
    a = np.asarray(a)
    if a.ndim == 0:
        return []
    n = a.shape[axis]
    return [hash_array(np.take(a, np.arange(i, min(i + block, n)), axis=axis))
            for i in range(0, n, block)]


def hash_replicate(arrays: dict, tables: dict) -> dict:
    """Hashes of a replicate. `arrays`: key -> array (ARRAY_KEYS present). `tables`: name ->
    {column: array}. Returns {"arrays": {key: {"sha256", "dtype", "shape", "blocks"}},
    "tables": {name: {"n_rows", "columns": {col: {"sha256", "dtype", "blocks"}}}}}."""
    out = {"arrays": {}, "tables": {}}
    for key in ARRAY_KEYS:
        if key not in arrays:
            continue
        a = np.asarray(arrays[key])
        entry = {"sha256": hash_array(a), "dtype": "str" if _is_string(a) else a.dtype.str,
                 "shape": list(a.shape)}
        axis = TIME_AXIS.get(key, 0)
        if a.ndim and a.shape[axis] > BLOCK_STEPS:
            entry["blocks"] = block_hashes(a, BLOCK_STEPS, axis)
        out["arrays"][key] = entry
    for name in TABLES:
        if name not in tables:
            continue
        cols = {c: np.asarray(v) for c, v in tables[name].items()}
        n_rows = {len(v) for v in cols.values()}
        if len(n_rows) != 1:
            raise ValueError(f"table {name}: columns of different lengths {sorted(n_rows)}")
        out["tables"][name] = {
            "n_rows": n_rows.pop(),
            "columns": {c: {"sha256": hash_array(v), "dtype": "str" if _is_string(v) else v.dtype.str,
                            "blocks": block_hashes(v, BLOCK_ROWS)} for c, v in cols.items()}}
    return out


def compare(reference: dict, observed: dict) -> list[str]:
    """Differences between two outputs of `hash_replicate`, one readable line each; [] if identical
    bit for bit. For a differing array or column it reports the first differing block."""
    diffs = []

    def first_block(r, o, unit):
        rb, ob = r.get("blocks", []), o.get("blocks", [])
        for i, (x, y) in enumerate(zip(rb, ob)):
            if x != y:
                return f"; first differing block {i} ({unit} {i * (BLOCK_STEPS if unit == 'steps' else BLOCK_ROWS)}" \
                       f"-{(i + 1) * (BLOCK_STEPS if unit == 'steps' else BLOCK_ROWS) - 1})"
        return ""

    for key in sorted(set(reference["arrays"]) | set(observed["arrays"])):
        r, o = reference["arrays"].get(key), observed["arrays"].get(key)
        if r is None or o is None:
            diffs.append(f"array {key}: present only in the {'observed run' if r is None else 'reference'}")
        elif r["sha256"] != o["sha256"]:
            what = []
            if r["dtype"] != o["dtype"]:
                what.append(f"dtype {r['dtype']} vs {o['dtype']}")
            if r["shape"] != o["shape"]:
                what.append(f"shape {r['shape']} vs {o['shape']}")
            diffs.append(f"array {key}: DIFFERS" + (f" ({', '.join(what)})" if what else "")
                         + first_block(r, o, "steps"))
    for name in sorted(set(reference["tables"]) | set(observed["tables"])):
        r, o = reference["tables"].get(name), observed["tables"].get(name)
        if r is None or o is None:
            diffs.append(f"table {name}: present only in the {'observed run' if r is None else 'reference'}")
            continue
        if r["n_rows"] != o["n_rows"]:
            diffs.append(f"table {name}: {r['n_rows']} rows in the reference, {o['n_rows']} observed")
        for col in sorted(set(r["columns"]) | set(o["columns"])):
            rc, oc = r["columns"].get(col), o["columns"].get(col)
            if rc is None or oc is None:
                diffs.append(f"table {name}, column {col}: present only in one of the two")
            elif rc["sha256"] != oc["sha256"]:
                diffs.append(f"table {name}, column {col}: DIFFERS" + first_block(rc, oc, "rows"))
    return diffs


def production_task(group: str, scenario: str, replicate: int) -> dict:
    """Task of the production plan (model.escenarios.plan_produccion, the same function the
    production runner used): config (SimulationConfig), seed, k, ..."""
    from model import escenarios
    found = [t for t in escenarios.plan_produccion()
             if t["grupo"] == group and t["escenario"] == scenario and t["replica"] == replicate]
    if len(found) != 1:
        raise SystemExit(f"ERROR: {len(found)} tasks for {group}/{scenario} replicate {replicate}")
    return found[0]


def config_digest(config) -> str:
    """sha256 of the configuration as stored in the plan JSON (asdict, JSON with sorted keys)."""
    d = json.loads(json.dumps(asdict(config), default=str))
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def simulate(config, seed: int) -> tuple[dict, dict]:
    """Runs the replicate in memory (no files) and returns (arrays, tables)."""
    from model.simulation import run_simulation
    results = run_simulation(config, seed=seed)
    arrays = {k: results[k] for k in ARRAY_KEYS if k in results}
    tables = {t: results[t] for t in TABLES if t in results}
    return arrays, tables


def environment() -> dict:
    import platform
    import pandas
    import pyarrow
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pandas.__version__, "pyarrow": pyarrow.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "byteorder": sys.byteorder}



def check_one(rid: int, reference: dict) -> dict:
    group, scenario, rep, seed, what = VERIFICATION_SET[rid]
    ref = reference["replicates"][str(rid)]
    t0 = time.time()
    task = production_task(group, scenario, rep)
    problems = []
    if task["seed"] != ref["seed"]:
        problems.append(f"seed of the plan {task['seed']} != reference {ref['seed']}")
    if config_digest(task["config"]) != ref["config_sha256"]:
        problems.append("configuration of the plan differs from the reference")
    arrays, tables = simulate(task["config"], task["seed"])
    diffs = compare(ref["hashes"], hash_replicate(arrays, tables))
    return {"id": rid, "name": f"#{rid} {group}/{scenario} r{rep} (seed {seed})", "what": what,
            "problems": problems, "differences": diffs, "seconds": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=sorted(SETS), default="quick")
    ap.add_argument("--only", type=int, nargs="+", choices=sorted(VERIFICATION_SET))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    reference = _REF
    ids = list(a.only) if a.only else list(SETS[a.set])
    here, ref_env = environment(), reference["environment"]
    print(f"cross-platform check: {len(ids)} replicate(s) {ids}, {a.workers} process(es)")
    print("  reference: " + ", ".join(f"{k} {ref_env[k]}" for k in ("python", "numpy", "pandas", "pyarrow", "machine")))
    print("  here:      " + ", ".join(f"{k} {here[k]}" for k in ("python", "numpy", "pandas", "pyarrow", "machine")))
    if here["numpy"] != ref_env["numpy"]:
        print(f"  note: NumPy {here['numpy']} differs from the reference ({ref_env['numpy']}); the identity of the "
              "random streams is not guaranteed across versions.")
    t0, bad = time.time(), []
    # "spawn" on every platform: the start method of the production runs (macOS), and no fork of a threaded process
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, len(ids))), mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(check_one, i, reference): i for i in ids}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as exc:                      # noqa: BLE001
                print(f"  ERROR #{futs[f]}: {exc!r}")
                return 2
            ok = not r["problems"] and not r["differences"]
            print(f"  {'IDENTICAL' if ok else 'DIFFERS  '} {r['name']}: {r['seconds'] / 60:.1f} min")
            for line in r["problems"] + r["differences"]:
                print(f"      {line}")
            if not ok:
                bad.append(r["id"])
    wall = (time.time() - t0) / 60
    if bad:
        print(f"CROSS-PLATFORM CHECK FAILED: replicates {sorted(bad)} differ ({wall:.1f} min)")
        return 1
    print(f"CROSS-PLATFORM CHECK PASSED: {len(ids)}/{len(ids)} replicates identical bit for bit ({wall:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
