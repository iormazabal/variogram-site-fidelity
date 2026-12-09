"""
contrastes_produccion.py — tabla única de los contrastes de la producción v2.1 (tandas 1–3), con la
corrección por comparaciones múltiples de cada familia.
Junta `contrastes.csv` (tanda 1), `h4_contrastes.csv` (tanda 2) y `t3_contrastes.csv` (tanda 3). Ninguna
familia cruza tandas: cada una se copia tal cual (`p_ajustado_tanda` = `p_ajustado`).

Columnas añadidas: `tanda`, `clase` (principal, secundario confirmatorio, secundario (IC),
exploratorio, comprobación, descriptivo, no calculable).

Salida: outputs/<dataset>/agregacion/contrastes_produccion.csv y contrastes_produccion_log.txt.

Uso:  python studies/contrastes_produccion.py --dataset prod_v2.1
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402

COLS = ["tanda", "hipotesis", "contraste", "clase", "rol", "modo", "escenario", "metrica", "prueba", "n", "estadistico",
        "ic95_inf", "ic95_sup", "ic90_inf", "ic90_sup", "margen", "p", "p_ajustado", "rechaza", "familia", "correccion",
        "nota"]
CLASE = {"principal": "principal", "confirmatorio": "secundario confirmatorio", "exploratorio": "exploratorio",
         "descriptivo": "descriptivo", "comprobación": "comprobación", "secundario (IC)": "secundario (IC)",
         "no calculable": "no calculable"}


def juntar(out):
    partes = []
    for f, tanda in (("contrastes.csv", 1), ("h4_contrastes.csv", 2), ("t3_contrastes.csv", 3)):
        c = pd.read_csv(out / f)
        c["tanda"] = tanda
        partes.append(c)
    c = pd.concat(partes, ignore_index=True)
    for k in COLS:
        if k not in c:
            c[k] = np.nan
    c["clase"] = c.rol.map(CLASE).fillna(c.rol)
    return c[COLS].copy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prod_v2.1")
    a = ap.parse_args(argv)
    out = paths.output_dir(a.dataset, "agregacion")
    c = juntar(out)
    c["p_ajustado_tanda"] = c.p_ajustado
    c.to_csv(out / "contrastes_produccion.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 70)
    conf = c[c.clase.isin(["principal", "secundario confirmatorio", "no calculable"])]
    log = [f"Contrastes de la producción {a.dataset} (tandas 1–3): {len(c)} filas; principales y secundarios "
           f"confirmatorios: {len(conf)}.", "",
           conf[["tanda", "hipotesis", "contraste", "clase", "modo", "escenario", "estadistico", "ic95_inf", "ic95_sup",
                 "ic90_inf", "ic90_sup", "p", "p_ajustado", "rechaza", "correccion"]].to_string(index=False), "",
           "Cambios de Holm respecto de cada tanda (p ajustado de la tanda → producción):",
           c[c.p_ajustado.ne(c.p_ajustado_tanda) & c.p_ajustado.notna()][
               ["contraste", "modo", "p", "p_ajustado_tanda", "p_ajustado", "rechaza"]].to_string(index=False)]
    (out / "contrastes_produccion_log.txt").write_text("\n".join(log) + "\n")
    print(f"{len(c)} contrastes → {out / 'contrastes_produccion.csv'}")


if __name__ == "__main__":
    main()
