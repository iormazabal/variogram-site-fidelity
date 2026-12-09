"""
Inspección de factibilidad del Dataset S1 de Klein et al. 2019 (Sci. Rep., doi:10.1038/s41598-019-42677-x):
viajes de Apis registrados con RFID en la entrada (docs/EMPIRICO_KLEIN_FACTIBILIDAD.md). Mismo
procedimiento que el paso 1 de la fase empírica. Solo cuenta: no calcula ningún CV ni ninguna firma.
Las reglas del ciclo de salida a salida (variantes A–D) son una propuesta; las fija el chat del artículo 1.
El original de data/external/ no se modifica.

Salidas:
- data/derived/empirico/klein/: klein_viajes.csv (un viaje por fila, con banderas), klein_intervalos.csv
  (un intervalo salida → salida consecutivo por fila, con las banderas de cada variante), klein_abejas.csv
  (n de intervalos por abeja y variante), klein_n_por_abeja.csv (abejas con n ≥ n_mín por variante);
- outputs/empirico/klein/log.txt.

Uso: python -m studies.empirico_klein_inventario
"""

import sys

import numpy as np
import pandas as pd

import paths

ARCHIVO = "41598_2019_42677_MOESM2_ESM.csv"
# Regla del artículo (Data reliability): los cinco primeros viajes de cada abeja son probablemente de orientación.
N_ORIENTACION = 5
# Regla de Woodgate: intervalo largo > 2 × la mediana del individuo; 3 × como sensibilidad.
FACTORES_LARGO = (2.0, 3.0)
# Ventana diurna de sensibilidad (hora local de la salida): [6, 20).
HORA_MIN, HORA_MAX = 6, 20
N_MIN = (3, 5, 8, 10, 16, 20, 30, 50, 100)
# Tolerancia para comparar trip_time (min) con t_in − t_out: 1 s (resolución de las marcas).
TOL_MIN = 1.0 / 60.0


def leer():
    # Fin de línea CR (Mac antiguo); w_in trae los textos "MA" y "AN" además de números.
    d = pd.read_csv(paths.KLEIN / ARCHIVO, lineterminator="\r")
    d["w_in"] = pd.to_numeric(d.w_in, errors="coerce")
    d["t_out"] = pd.to_datetime(d.t_out)
    d["t_in"] = pd.to_datetime(d.t_in)
    # El identificador 300833b2ddd906c… aparece en las dos colonias: la abeja es el par (ID, colonia).
    d["bee"] = d.ID + "_c" + d.colony.astype(str)
    return d.sort_values(["bee", "t_out", "t_in"]).reset_index(drop=True)


def banderas_viaje(d):
    d["dur_min"] = (d.t_in - d.t_out).dt.total_seconds() / 60.0
    d["cero"] = d.t_in == d.t_out
    d["desacuerdo"] = ~d.cero & ((d.trip_time - d.dur_min).abs() > TOL_MIN)
    d["duplicado"] = d.duplicated(["bee", "t_out"], keep=False) | d.duplicated(["bee", "t_in"], keep=False)
    d["cruza_dia"] = d.day_out != d.day_in
    d["orientacion"] = d.cumul_trip <= N_ORIENTACION
    d["diurno"] = (d.t_out.dt.hour >= HORA_MIN) & (d.t_out.dt.hour < HORA_MAX)
    d["valido"] = ~d.cero & ~d.duplicado & ~d.cruza_dia
    return d


def intervalos(d):
    g = d.groupby("bee", sort=False)
    nx = g[["t_out", "day_out", "cumul_trip", "valido", "orientacion", "diurno"]].shift(-1)
    iv = pd.DataFrame({
        "bee": d.bee, "colony": d.colony, "k": d.cumul_trip, "day": d.day_out,
        "T_min": (nx.t_out - d.t_out).dt.total_seconds() / 60.0,
        "vuelo_min": d.dur_min,
        "estadia_min": (nx.t_out - d.t_in).dt.total_seconds() / 60.0,
        "consecutivo": nx.cumul_trip == d.cumul_trip + 1,
        "mismo_dia": nx.day_out == d.day_out,
        "ambos_validos": d.valido & nx.valido.astype(bool),
        "ambos_no_orient": ~d.orientacion & ~nx.orientacion.astype(bool),
        "ambos_diurnos": d.diurno & nx.diurno.astype(bool),
    })
    iv = iv[nx.t_out.notna()].reset_index(drop=True)
    iv["solapado"] = iv.estadia_min < 0
    # A: bruto (salidas consecutivas del mismo día). B: limpio. C2/C3: B sin intervalos largos. D: C2 diurno.
    iv["A"] = iv.mismo_dia
    iv["B"] = iv.A & iv.ambos_validos & ~iv.solapado & iv.ambos_no_orient
    med = iv[iv.B].groupby("bee").T_min.median()
    iv["T_rel"] = iv.T_min / iv.bee.map(med)
    for f in FACTORES_LARGO:
        iv[f"C{int(f)}"] = iv.B & (iv.T_rel <= f)
    iv["D"] = iv.C2 & iv.ambos_diurnos
    return iv


VARIANTES = {
    "A": "salidas consecutivas del mismo día, sin filtros",
    "B": "A + ambos viajes válidos (no cero, no duplicados, no cruzan medianoche), sin solape, sin los 5 primeros",
    "C2": "B + T ≤ 2 × mediana de la abeja en B",
    "C3": "B + T ≤ 3 × mediana de la abeja en B",
    "D": "C2 + ambas salidas en [6, 20) h",
}


def q(s, ps=(0.05, 0.25, 0.5, 0.75, 0.95)):
    return " / ".join(f"{s.quantile(p):.1f}" for p in ps)


def main():
    out = paths.derived_dir("empirico", "klein")
    log_dir = paths.output_dir("empirico", "klein")
    lineas = []

    def log(msg=""):
        lineas.append(msg)

    d = banderas_viaje(leer())
    log(f"[Klein 2019, Dataset S1] filas {len(d)}, columnas {list(d.columns[:12])}")
    log(f"  abejas (ID, colonia) {d.bee.nunique()} (IDs {d.ID.nunique()}); por colonia "
        f"{d.groupby('colony').bee.nunique().to_dict()}; viajes por colonia {d.colony.value_counts().sort_index().to_dict()}")
    log(f"  fechas: " + "; ".join(f"colonia {c}: {x.t_out.min()} → {x.t_in.max()}" for c, x in d.groupby("colony")))
    log(f"  resolución de las marcas: 1 s (microsegundos ≠ 0: {(d.t_out.dt.microsecond != 0).sum()})")
    log(f"  pollen: {d.pollen.value_counts().to_dict()}; w_out NaN {d.w_out.isna().sum()}, w_in NaN {d.w_in.isna().sum()}, "
        f"w_diff NaN {d.w_diff.isna().sum()}")
    log(f"  cumul_trip empieza en 1 en todas las abejas: {(d.groupby('bee').cumul_trip.min() == 1).all()}; "
        f"= rango por t_out: {(d.groupby('bee').cumul_trip.diff().dropna() == 1).all()}")

    nb = d.groupby("bee").size()
    log("\n[viajes por abeja] cuantiles 5/25/50/75/95: " + q(nb) + f"; máx {nb.max()}; media {nb.mean():.2f}")
    log(f"  abejas con 1 viaje {int((nb == 1).sum())}; con > {N_ORIENTACION} viajes {int((nb > N_ORIENTACION).sum())}")
    sub = d[~d.orientacion]
    con_carga = sub[sub.pollen != "na"].bee.nunique()
    log(f"  viajes con cumul_trip > {N_ORIENTACION}: {len(sub)}; abejas con ≥ 1 de esos viajes con carga conocida "
        f"(n/p): {con_carga} (Tabla 1 del artículo: 564 abejas, 10 523 viajes)")

    log("\n[banderas por viaje]")
    for c in ["cero", "desacuerdo", "duplicado", "cruza_dia", "orientacion", "diurno", "valido"]:
        log(f"  {c:12s} {int(d[c].sum()):6d}  ({d[c].mean():.3f}); por colonia "
            f"{d.groupby('colony')[c].sum().astype(int).to_dict()}")
    log(f"  trip_time de los viajes 'cero': {d.loc[d.cero, 'trip_time'].value_counts().to_dict()}")
    nz = d[~d.cero]
    log(f"  duración t_in − t_out (min) de los no cero, 5/25/50/75/95: {q(nz.dur_min)}; mín {nz.dur_min.min():.3f}; "
        f"máx {nz.dur_min.max():.0f}; > 6 h {int((nz.dur_min > 360).sum())}; > 24 h {int((nz.dur_min > 1440).sum())}")
    dif = (d.trip_time - d.dur_min)[d.desacuerdo]
    log(f"  desacuerdo trip_time − (t_in − t_out) (min), 5/25/50/75/95: {q(dif)}")
    log(f"  salidas fuera de [{HORA_MIN}, {HORA_MAX}) h por colonia: "
        f"{d[~d.diurno].groupby('colony').size().to_dict()}")
    rang = d.groupby("cumul_trip").dur_min.median()
    log("  mediana de t_in − t_out (min) por rango del viaje 1–10: "
        + ", ".join(f"{k}: {rang.get(k, np.nan):.1f}" for k in range(1, 11))
        + f"; rango > {N_ORIENTACION}: {d[~d.orientacion & ~d.cero].dur_min.median():.1f}")

    iv = intervalos(d)
    log(f"\n[intervalos salida → salida consecutivos] {len(iv)} (consecutivos en cumul_trip: {iv.consecutivo.all()})")
    log(f"  solapados (salida siguiente antes del regreso) {int(iv.solapado.sum())}; estadía = 0: "
        f"{int((iv.estadia_min == 0).sum())}; mismo día {int(iv.mismo_dia.sum())}")
    b = iv[iv.B]
    log(f"  en B (min), 5/25/50/75/95: T {q(b.T_min)}; vuelo {q(b.vuelo_min)}; estadía {q(b.estadia_min)}")
    log(f"  en B, T/mediana de la abeja > 2: {(b.T_rel > 2).mean():.3f}; > 3: {(b.T_rel > 3).mean():.3f}; "
        f"estadía > 60 min: {(b.estadia_min > 60).mean():.3f}; estadía < 1 min: {(b.estadia_min < 1).mean():.3f}")

    filas = []
    abejas = pd.DataFrame(index=sorted(d.bee.unique()))
    abejas["colony"] = d.groupby("bee").colony.first()
    abejas["n_viajes"] = nb
    abejas["n_dias"] = d.groupby("bee").day_out.nunique()
    log("\n[n de intervalos por variante]")
    for v, desc in VARIANTES.items():
        x = iv[iv[v]]
        n = x.groupby("bee").size().reindex(abejas.index, fill_value=0)
        abejas[f"n_{v}"] = n
        bd = x.groupby(["bee", "day"]).size()
        fila = {"variante": v, "descripcion": desc, "intervalos": len(x), "abejas_n>=1": int((n >= 1).sum())}
        for m in N_MIN:
            fila[f"abejas_n>={m}"] = int((n >= m).sum())
        for c in (1, 2):
            fila[f"colonia{c}_n>=8"] = int((n[abejas.colony == c] >= 8).sum())
            fila[f"colonia{c}_n>=16"] = int((n[abejas.colony == c] >= 16).sum())
        fila["n_mediana(n>=1)"] = float(n[n >= 1].median())
        fila["n_p90(n>=1)"] = float(n[n >= 1].quantile(0.9))
        fila["abeja_dia_n_mediana"] = float(bd.median())
        fila["abeja_dia_n_p90"] = float(bd.quantile(0.9))
        fila["abeja_dia_n_max"] = int(bd.max())
        filas.append(fila)
        log(f"  {v:3s} ({desc}): intervalos {len(x)}; abejas con n ≥ 1/5/8/16/30: "
            + "/".join(str(int((n >= m).sum())) for m in (1, 5, 8, 16, 30))
            + f"; n por abeja (n ≥ 1) 5/25/50/75/95: {q(n[n >= 1])}; por abeja-día 50/90/máx: "
            f"{bd.median():.0f}/{bd.quantile(.9):.0f}/{bd.max()}")
    tabla = pd.DataFrame(filas)

    d.to_csv(out / "klein_viajes.csv", index=False)
    iv.to_csv(out / "klein_intervalos.csv", index=False)
    abejas.rename_axis("bee").to_csv(out / "klein_abejas.csv")
    tabla.to_csv(out / "klein_n_por_abeja.csv", index=False)
    (log_dir / "log.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"listo: {out} y {log_dir / 'log.txt'}", file=sys.stderr)


if __name__ == "__main__":
    main()
