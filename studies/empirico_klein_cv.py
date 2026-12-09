"""
CV del ciclo de salida a salida dentro de cada abeja en el Dataset S1 de Klein et al. 2019 (Sci. Rep.,
doi:10.1038/s41598-019-42677-x), con las reglas fijadas por el chat del artículo 1 el 2026-10-10, antes de
calcular (docs/EMPIRICO_KLEIN_CV.md). Base: la inspección de factibilidad (docs/EMPIRICO_KLEIN_FACTIBILIDAD.md,
studies/empirico_klein_inventario.py), cuyas variantes se reutilizan sin cambios. Sin firmas: el conjunto
no tiene posiciones. Sin corridas del modelo.

Reglas:
1. Variante base C2 (B + T ≤ 2 × mediana de la abeja en B); sensibilidades B, C3 y D.
2. T = t_out(k+1) − t_out(k); t_in solo descarta viajes inválidos (variante B). trip_time no se usa.
3. Sin los cinco primeros viajes (cumul_trip ≤ 5) y sin el tag que aparece en las dos colonias.
4. CV dentro del día: s²_w = Σ_d Σ_k (T_dk − T̄_d)² / (n − D), sobre los días con ≥ 2 intervalos (n, D y T̄
   se cuentan solo en esos días); CV_w = s_w / T̄. Comparación: CV juntando los días (sd/media), en dos
   versiones: principal, con los mismos intervalos de CV_w (precisión del 2026-10-10, posterior a las
   reglas y anterior al cálculo), y literal, con todos los intervalos de la abeja en la variante.
5. n − D ≥ 15 (base), ≥ 7 y ≥ 29 (sensibilidad).
6. n del plano: la serie más larga de intervalos consecutivos que entran en la variante dentro de un
   mismo día; un intervalo descartado por cualquier regla, o el cambio de día, corta la serie.

Plano de detectabilidad: perfil agrupado de Stentiford (paso 2; supuesto, Klein no tiene posiciones),
F_osc armónico con la mediana de CV_w (C2) y lado de las fronteras de outputs/empirico/paso2/fronteras.csv
(interpolación lineal en log n). Con n < 8 (fuera de la rejilla): CV* crece con n, así que si CV > CV*(8)
el punto es no detectable; si no, queda censurado.

Uso: python -m studies.empirico_klein_cv     (segundos)
Salida: outputs/empirico/klein/{cv_por_abeja.csv, cv_resumen.csv, series_resumen.csv, detectabilidad.csv,
        detectabilidad_por_abeja.csv, bootstrap.csv, zona_horaria.csv, cv_log.txt}
"""

import hashlib
import sys

import numpy as np
import pandas as pd

import paths
from analysis import detectability as de
from analysis import profiles as pr
from studies.empirico_klein_inventario import ARCHIVO, banderas_viaje, intervalos, leer

SHA256 = "ca9223d9c82b0cc708193ed5a68ad35adbac386824756970392c5e559c55863c"
# Conteos de intervalos por variante de la inspección (EMPIRICO_KLEIN_FACTIBILIDAD.md §6), con el tag repetido.
CONTEOS_INVENTARIO = {"A": 14014, "B": 9623, "C2": 7326, "C3": 8218, "D": 6717}
VARIANTES = ("C2", "B", "C3", "D")
BASE = "C2"
NMIN = (15, 7, 29)            # sobre n − D
NMIN_BASE = 15
PERFIL = "stentiford_agrupado"
N_BOOT = 10_000
SEED = 2026_10_10
FIN_HORARIO_VERANO = pd.Timestamp("2015-04-05")   # AEDT → AEST, 03:00 → 02:00 (Sídney)
VENTANA_DIAS = 21
MIN_SALIDAS_DIA = 20
PLACEBO_DIAS = (-21, -14, -7, 7, 14, 21)


# --------------------------------------------------------------------------- reglas 4 y 6

def cv_dentro(T, dia):
    """Regla 4. Devuelve n, D, T̄, CV_w y el CV juntando días con los mismos intervalos (días con ≥ 2)."""
    x = pd.DataFrame({"T": np.asarray(T, float), "dia": np.asarray(dia)})
    x = x[x.groupby("dia").T.transform("size") >= 2]
    n, D = len(x), x.dia.nunique()
    if n - D < 1:
        return dict(n=n, D=D, T_media=np.nan, cv_w=np.nan, cv_juntando=np.nan)
    ss = ((x["T"] - x.groupby("dia")["T"].transform("mean")) ** 2).sum()
    tm = x["T"].mean()
    return dict(n=n, D=D, T_media=tm, cv_w=np.sqrt(ss / (n - D)) / tm, cv_juntando=x["T"].std(ddof=1) / tm)


def serie_max(k, dia, entra):
    """Regla 6. Racha más larga de intervalos que entran, con k consecutivo y el mismo día."""
    best = run = 0
    prev_k = prev_d = None
    for kk, dd, e in zip(k, dia, entra):
        if not e:
            run = 0
        elif run and kk == prev_k + 1 and dd == prev_d:
            run += 1
        else:
            run = 1
        best = max(best, run)
        prev_k, prev_d = kk, dd
    return best


def cv_simple(T):
    T = np.asarray(T, float)
    return T.std(ddof=1) / T.mean() if len(T) > 1 else np.nan


# --------------------------------------------------------------------------- plano

def cv_star(fr, n, col):
    """CV* de la frontera `col` en n (lineal en log n). n < 8: (CV*(8), 'n<8'), cota superior por monotonía."""
    g = fr.sort_values("n")
    if n < g.n.min():
        return float(g[col].iloc[0]), "n<8"
    return float(np.interp(np.log(n), np.log(g.n), g[col])), ""


def lado(cv, n, fr, col):
    cs, nota = cv_star(fr, n, col)
    if cv >= cs:
        return cs, "no detectable"
    return cs, "censurado (n < 8)" if nota else "detectable"


# --------------------------------------------------------------------------- zona horaria

def zona_horaria(d, fecha=FIN_HORARIO_VERANO):
    """Salto del centro diario de actividad en `fecha` (colonia 1; por defecto, el fin del horario de verano):
    MCO de la mediana, p10 y p90 diarios de la hora de salida sobre tendencia lineal + escalón, en
    ±VENTANA_DIAS días. Con otras fechas sirve de placebo."""
    x = d[d.colony == 1].copy()
    x["hora"] = x.t_out.dt.hour + x.t_out.dt.minute / 60 + x.t_out.dt.second / 3600
    x["fecha"] = x.t_out.dt.normalize()
    g = x.groupby("fecha").agg(mediana=("hora", "median"), p10=("hora", lambda h: h.quantile(.1)),
                               p90=("hora", lambda h: h.quantile(.9)), salidas=("hora", "size")).reset_index()
    g["t"] = (g.fecha - fecha).dt.days
    g = g[(g.t.abs() <= VENTANA_DIAS) & (g.salidas >= MIN_SALIDAS_DIA)]
    filas = []
    for y in ("mediana", "p10", "p90"):
        X = np.column_stack([np.ones(len(g)), g.t, (g.t >= 0).astype(float)])
        b, res, *_ = np.linalg.lstsq(X, g[y].to_numpy(), rcond=None)
        s2 = res[0] / (len(g) - 3)
        se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[2, 2])
        filas.append(dict(fecha=fecha.date(), estadistico=y, escalon_h=b[2], ee_h=se, pendiente_h_dia=b[1], dias=len(g),
                          dias_antes=int((g.t < 0).sum()), dias_despues=int((g.t >= 0).sum())))
    return pd.DataFrame(filas), g


# --------------------------------------------------------------------------- principal

def main():
    out = paths.output_dir("empirico", "klein")
    L = []
    log = L.append
    sha = hashlib.sha256((paths.KLEIN / ARCHIVO).read_bytes()).hexdigest()
    assert sha == SHA256, sha
    log(f"Klein 2019, CV de salida a salida (reglas del 2026-10-10); Python {sys.version.split()[0]}, "
        f"NumPy {np.__version__}, pandas {pd.__version__}; sha256 {sha[:12]}…")

    d = banderas_viaje(leer())
    # Regla d: el día es la fecha de las marcas; se comprueba que la validez de B no cambia con ella.
    assert (d.day_out == d.t_out.dt.strftime("%Y-%m-%d")).all()
    cruza_ts = d.t_out.dt.normalize() != d.t_in.dt.normalize()
    assert ((~d.cero & ~d.duplicado & ~cruza_ts) == d.valido).all()
    log(f"día = fecha de t_out (coincide con day_out en todas las filas); validez de B igual con day_in o con la "
        f"fecha de t_in (filas con day_in ≠ fecha(t_in): {int((d.day_in != d.t_in.dt.strftime('%Y-%m-%d')).sum())}, "
        f"ya inválidas por otra razón). trip_time no entra en ninguna regla.")

    iv = intervalos(d)
    for v, c in CONTEOS_INVENTARIO.items():
        assert int(iv[v].sum()) == c, (v, int(iv[v].sum()))
    log("variantes idénticas a la inspección: " + ", ".join(f"{v} {c}" for v, c in CONTEOS_INVENTARIO.items()))

    # Regla 3: tag repetido en las dos colonias.
    rep = d.groupby("ID").colony.nunique()
    rep = rep[rep > 1].index.tolist()
    assert len(rep) == 1
    iv = iv[~iv.bee.str.rsplit("_c", n=1).str[0].isin(rep)].sort_values(["bee", "k"]).reset_index(drop=True)
    log(f"excluido el tag {rep[0][:15]}… (las dos colonias: {int(d.ID.isin(rep).sum())} viajes); "
        f"intervalos por variante sin él: " + ", ".join(f"{v} {int(iv[v].sum())}" for v in VARIANTES))

    # Zona horaria
    zh, _ = zona_horaria(d)
    pl = pd.concat([zona_horaria(d, FIN_HORARIO_VERANO + pd.Timedelta(days=o))[0] for o in PLACEBO_DIAS])
    pd.concat([zh.assign(placebo=False), pl.assign(placebo=True)]).to_csv(out / "zona_horaria.csv", index=False)
    franja = iv[(iv.day == "2015-04-05") & iv.A]
    t0 = d.set_index(["bee", "cumul_trip"]).t_out
    so = pd.DatetimeIndex([t0[(b, k)] for b, k in zip(franja.bee, franja.k)])
    sn = so + pd.to_timedelta(franja.T_min.to_numpy(), "min")
    cruzan = int(((so < pd.Timestamp("2015-04-05 03:00")) & (sn > pd.Timestamp("2015-04-05 02:00"))).sum())
    log("\n[zona horaria] colonia 1, ±%d días alrededor del 2015-04-05 (días con ≥ %d salidas), escalón en la "
        "hora de salida sobre tendencia lineal (h; hora civil predice ≈ −1):" % (VENTANA_DIAS, MIN_SALIDAS_DIA))
    log(zh.round(3).to_string(index=False))
    log(f"  placebo (escalón en fechas desplazadas {PLACEBO_DIAS} días), escalón de la mediana (h): "
        + ", ".join(f"{r.fecha} {r.escalon_h:+.2f} ± {r.ee_h:.2f}" for r in pl[pl.estadistico == "mediana"].itertuples()))
    log(f"  intervalos de A del 2015-04-05 que abarcan la franja 02:00–03:00: {cruzan} (de {len(franja)})")

    # Por abeja y variante
    filas = []
    for b, g in iv.groupby("bee", sort=True):
        for v in VARIANTES:
            e = g[v].to_numpy()
            r = cv_dentro(g.T_min[e], g.day[e])
            filas.append(dict(bee=b, colony=int(g.colony.iloc[0]), variante=v, n_total=int(e.sum()), **r,
                              cv_juntando_literal=cv_simple(g.T_min[e]),
                              serie_max=serie_max(g.k.to_numpy(), g.day.to_numpy(), e)))
    ab = pd.DataFrame(filas)
    ab["n_menos_D"] = ab.n - ab.D
    ab.to_csv(out / "cv_por_abeja.csv", index=False)

    # Resumen por variante, n mínimo y colonia
    res = []
    for v in VARIANTES:
        for m in NMIN:
            s = ab[(ab.variante == v) & (ab.n_menos_D >= m)]
            for col, x in [("total", s), ("1", s[s.colony == 1]), ("2", s[s.colony == 2])]:
                f = dict(variante=v, nmin_n_menos_D=m, colonia=col, abejas=len(x))
                for c in ("cv_w", "cv_juntando", "cv_juntando_literal"):
                    for p in (0.25, 0.5, 0.75):
                        f[f"{c}_p{int(p * 100)}"] = x[c].quantile(p) if len(x) else np.nan
                f["n_mediana"] = x.n.median()
                f["D_mediana"] = x.D.median()
                f["serie_max_mediana"] = x.serie_max.median()
                res.append(f)
    res = pd.DataFrame(res)
    res.to_csv(out / "cv_resumen.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    log("\n[resumen] mediana [p25, p75] de CV_w, del CV juntando días (mismos intervalos) y literal (todos):")
    for _, r in res.iterrows():
        log(f"  {r.variante:3s} n−D ≥ {r.nmin_n_menos_D:2d} {r.colonia:5s} abejas {r.abejas:4d}  "
            f"CV_w {r.cv_w_p50:.3f} [{r.cv_w_p25:.3f}, {r.cv_w_p75:.3f}]  "
            f"juntando {r.cv_juntando_p50:.3f} [{r.cv_juntando_p25:.3f}, {r.cv_juntando_p75:.3f}]  "
            f"literal {r.cv_juntando_literal_p50:.3f} [{r.cv_juntando_literal_p25:.3f}, {r.cv_juntando_literal_p75:.3f}]  "
            f"n {r.n_mediana:.0f}, D {r.D_mediana:.0f}, serie {r.serie_max_mediana:.0f}")

    # Series más largas
    se = []
    for v in VARIANTES:
        for conj, x in [(f"n−D ≥ {NMIN_BASE}", ab[(ab.variante == v) & (ab.n_menos_D >= NMIN_BASE)]),
                        ("n_total ≥ 1", ab[(ab.variante == v) & (ab.n_total >= 1)])]:
            se.append(dict(variante=v, conjunto=conj, abejas=len(x), mediana=x.serie_max.median(),
                           p25=x.serie_max.quantile(.25), p75=x.serie_max.quantile(.75),
                           p90=x.serie_max.quantile(.9), maximo=int(x.serie_max.max()),
                           frac_ge8=float((x.serie_max >= 8).mean())))
    se = pd.DataFrame(se)
    se.to_csv(out / "series_resumen.csv", index=False)
    log("\n[serie consecutiva más larga dentro de un día, por abeja]")
    log(se.round(3).to_string(index=False))

    # Bootstrap por abejas de la mediana de CV_w (variante base, filtro base)
    rng = np.random.default_rng(np.random.SeedSequence([SEED]))
    bo = []
    for v in VARIANTES:
        base = ab[(ab.variante == v) & (ab.n_menos_D >= NMIN_BASE)]
        for col, x in [("total", base), ("1", base[base.colony == 1]), ("2", base[base.colony == 2])]:
            c = x.cv_w.to_numpy()
            meds = np.median(c[rng.integers(0, len(c), (N_BOOT, len(c)))], axis=1)
            bo.append(dict(variante=v, colonia=col, abejas=len(c), mediana=np.median(c),
                           ic95_inf=np.quantile(meds, .025), ic95_sup=np.quantile(meds, .975)))
    bo = pd.DataFrame(bo)
    bo.to_csv(out / "bootstrap.csv", index=False)
    log(f"\n[bootstrap por abejas, {N_BOOT} remuestreos, percentil 95 %] mediana de CV_w con n−D ≥ {NMIN_BASE}:")
    log(bo.round(3).to_string(index=False))

    # Plano de detectabilidad (perfil agrupado de Stentiford, supuesto)
    p2 = paths.output_dir("empirico", "paso2")
    ent = pd.read_csv(p2 / "entradas.csv").set_index("perfil").loc[PERFIL]
    perfil = pr.base_profile(de.Base(PERFIL, int(ent.d), float(ent.h), float(ent.r), disperso=False))
    fr = pd.read_csv(p2 / "fronteras.csv")
    fr = fr[fr.perfil == PERFIL]
    det = []
    for v in VARIANTES:
        base = ab[(ab.variante == v) & (ab.n_menos_D >= NMIN_BASE)]
        cvm = base.cv_w.median()
        for punto, n in [("típico (mediana de la serie)", base.serie_max.median()),
                         ("favorable (p90 de la serie)", base.serie_max.quantile(.9))]:
            f = dict(variante=v, punto=punto, cv_w_mediana=cvm, n_serie=n,
                     F_osc_armonico=pr.harmonic_fosc(perfil, cvm))
            for col, nom in (("cv_star", "E1"), ("cv_star_armonico", "armonica")):
                f[f"cv_star_{nom}"], f[f"lado_{nom}"] = lado(cvm, n, fr, col)
            det.append(f)
    det = pd.DataFrame(det)
    det.to_csv(out / "detectabilidad.csv", index=False)

    base = ab[(ab.variante == BASE) & (ab.n_menos_D >= NMIN_BASE)].copy()
    for col, nom in (("cv_star", "E1"), ("cv_star_armonico", "armonica")):
        lr = [lado(c, n, fr, col) for c, n in zip(base.cv_w, base.serie_max)]
        base[f"cv_star_{nom}"] = [x[0] for x in lr]
        base[f"lado_{nom}"] = [x[1] for x in lr]
    base["F_osc_armonico"] = [pr.harmonic_fosc(perfil, c) for c in base.cv_w]
    base.to_csv(out / "detectabilidad_por_abeja.csv", index=False)
    log(f"\n[plano] perfil agrupado de Stentiford (d = {int(ent.d)}, h = {ent.h:g}, r = {ent.r:g}; SUPUESTO: Klein "
        f"no tiene posiciones); fronteras de paso2/fronteras.csv (lineal en log n; n < 8 → cota CV*(8)):")
    log(det.round(3).to_string(index=False))
    log(f"\n[por abeja] {BASE}, n−D ≥ {NMIN_BASE} ({len(base)} abejas), cada una con su CV_w y su serie más larga:")
    for nom in ("E1", "armonica"):
        cnt = base[f"lado_{nom}"].value_counts()
        log(f"  frontera {nom}: " + "; ".join(f"{k} {c} ({c / len(base):.3f})" for k, c in cnt.items()))
    log(f"  F_osc armónico por abeja, 25/50/75: {base.F_osc_armonico.quantile([.25, .5, .75]).round(3).tolist()}")

    (out / "cv_log.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
