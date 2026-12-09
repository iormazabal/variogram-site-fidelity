"""
manifiesto_tanda.py — lista de archivos y manifiesto sha256 de una tanda de producción, para
copiarla al disco externo y verificar la copia.

Escribe, en data/raw/<dataset>/manifiestos/:
- `tanda<N>.lista`: rutas relativas a data/raw/<dataset>/ de los archivos de la tanda (por
  réplica: el .npz y sus dos parquet), más `plan_<plan>.json` (para `rsync --files-from`);
- `tanda<N>.sha256`: el sha256 de cada uno, en el formato de `shasum -a 256 -c`.

Aborta si falta alguna réplica de la tanda (no se respalda una tanda incompleta), salvo con
`--parcial`. No modifica ningún dato.

Uso:  python manifiesto_tanda.py --dataset prod_v2.1 --tanda 1
"""

import argparse
import hashlib
import json
import sys

import paths


def sha256(path, bloque=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(bloque):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tanda", type=int, required=True)
    ap.add_argument("--parcial", action="store_true", help="permite réplicas faltantes")
    a = ap.parse_args(argv)
    root = paths.dataset_dir(a.dataset)
    (man,) = sorted(root.glob("plan_*.json"))
    tareas = [t for t in json.loads(man.read_text())["tareas"] if t.get("tanda") == a.tanda]
    if not tareas:
        raise SystemExit(f"ABORTADO: la tanda {a.tanda} no existe en {man.name}")
    rel, faltan = [man.name], []
    for t in tareas:
        npz = root / t["ruta"]
        if not npz.exists():
            faltan.append(t["ruta"])
            continue
        for f in (npz.with_name(npz.stem + "_ciclos.parquet"), npz.with_name(npz.stem + "_eventos.parquet"), npz):
            rel.append(str(f.relative_to(root)))
    if faltan and not a.parcial:
        raise SystemExit(f"ABORTADO: faltan {len(faltan)} réplica(s) de la tanda {a.tanda} (p. ej. {faltan[0]})")
    out = root / "manifiestos"
    out.mkdir(exist_ok=True)
    (out / f"tanda{a.tanda}.lista").write_text("\n".join(rel) + "\n")
    with open(out / f"tanda{a.tanda}.sha256", "w") as fh:
        for r in rel:
            fh.write(f"{sha256(root / r)}  {r}\n")
    print(f"tanda {a.tanda}: {len(tareas) - len(faltan)}/{len(tareas)} réplicas, {len(rel)} archivos → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
