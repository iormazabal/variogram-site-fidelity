"""
Fase de análisis empírico, paso 1: inventario de factibilidad de tres conjuntos publicados
(docs/EMPIRICO_PASO1_FACTIBILIDAD.md). Solo descripción de las entradas: no calcula ninguna
firma (ni variogramas, ni Φ, ni R₁, ni D′). Los originales de data/external/ no se modifican.

Salidas:
- data/derived/empirico/paso1/: stentiford_tramos.csv (un tramo por fila), stentiford_abeja_dia.csv,
  stentiford_periodos.csv (salida → salida en secuencias O-I-O o I-O-I sin tramos del mismo sentido),
  hunt_hormigas.csv, hunt_retornos.csv, votier_viajes.csv, votier_aves.csv;
- outputs/empirico/paso1/log.txt.

Uso: python -m studies.empirico_paso1_inventario
"""

import sys

import numpy as np
import pandas as pd

import paths

R_EARTH_KM = 6371.0
# Hunt et al. 2016 (reanalizadas por Lecheval et al. 2024): umbrales de "retorno a las cercanías del nido" (mm): entra a r < R_in tras haber
# pasado r > R_out. Dos pares como sensibilidad; no son una segmentación definitiva.
HUNT_UMBRALES = [(15.0, 50.0), (30.0, 100.0)]
# Woodgate: intervalo largo > 2 × la mediana del individuo.
FACTOR_LARGO = 2.0


def cv(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / x.mean() if len(x) > 1 else np.nan


def stentiford(log, out):
    d = pd.read_csv(paths.STENTIFORD / "data" / "bee_traj_update.csv", parse_dates=["timestamp"])
    log(f"[Stentiford] filas {len(d)}, abejas {d.beeID.nunique()}, tramos {d.expID.nunique()}, "
        f"NaN {int(d.isna().sum().sum())}")
    g = d.groupby("expID")
    f = g.agg(bee=("beeID", "first"), route=("route", "first"), dir=("direction", "first"),
              t0=("timestamp", "min"), t1=("timestamp", "max"), n=("timestamp", "size"),
              e0=("east", "first"), n0=("north", "first"), e1=("east", "last"), n1=("north", "last"))
    f["dt_max"] = g.since_start.apply(lambda s: np.diff(s.values).max())
    f["dur_s"] = (f.t1 - f.t0).dt.total_seconds()
    f["day"] = f.t0.dt.date
    f = f.reset_index().sort_values(["bee", "t0"])
    feeder = f.loc[f.dir == "inbound", ["e0", "n0"]].median()
    log(f"  muestreo: dt máximo dentro de un tramo {f.dt_max.max():.3f} s; "
        f"duración del tramo (s) mediana {f.dur_s.median():.1f}, p5–p95 "
        f"{f.dur_s.quantile(.05):.1f}–{f.dur_s.quantile(.95):.1f}, CV ida {cv(f.dur_s[f.dir == 'outbound']):.2f}, "
        f"vuelta {cv(f.dur_s[f.dir == 'inbound']):.2f}")
    log(f"  alimentador (mediana del inicio de las vueltas): E {feeder.e0:.2f} m, N {feeder.n0:.2f} m, "
        f"distancia {np.hypot(feeder.e0, feeder.n0):.1f} m")
    di = f[f.dir == "inbound"]
    do = f[f.dir == "outbound"]
    log(f"  dispersión de extremos (m, mediana [p90]): inicio de vuelta–alimentador "
        f"{np.hypot(di.e0 - feeder.e0, di.n0 - feeder.n0).median():.2f} "
        f"[{np.hypot(di.e0 - feeder.e0, di.n0 - feeder.n0).quantile(.9):.2f}]; fin de ida–alimentador "
        f"{np.hypot(do.e1 - feeder.e0, do.n1 - feeder.n0).median():.2f} "
        f"[{np.hypot(do.e1 - feeder.e0, do.n1 - feeder.n0).quantile(.9):.2f}]; fin de vuelta–colmena "
        f"{np.hypot(di.e1, di.n1).median():.2f} [{np.hypot(di.e1, di.n1).quantile(.9):.2f}]")
    # ruido de alta frecuencia: residuo frente a una media móvil de 0.5 s (precisión, no exactitud)
    res = [np.nanstd(s[c].values - s[c].rolling(25, center=True).mean().values)
           for _, s in d.groupby("expID") for c in ("east", "north")]
    log(f"  residuo horizontal frente a media móvil de 0.5 s: mediana {np.median(res) * 100:.1f} cm, "
        f"p90 {np.percentile(res, 90) * 100:.1f} cm")
    # solapamiento temporal entre tramos de abejas distintas
    s = f.sort_values("t0")
    solape = int(((s.t0.values[1:] < s.t1.values[:-1]) & (s.bee.values[1:] != s.bee.values[:-1])).sum())
    log(f"  tramos de abejas distintas que se solapan en el tiempo: {solape} (el dron sigue a una abeja por vez)")
    f.to_csv(out / "stentiford_tramos.csv", index=False)

    rows, per, hstay, fstay = [], [], [], []
    for (b, day), s in f.groupby(["bee", "day"]):
        s = s.sort_values("t0")
        dirs = s.dir.str[0].str.upper().tolist()
        t0, t1 = s.t0.tolist(), s.t1.tolist()
        same = sum(dirs[i] == dirs[i + 1] for i in range(len(dirs) - 1))
        run = best = 1
        for i in range(1, len(dirs)):
            run = run + 1 if dirs[i] != dirs[i - 1] else 1
            best = max(best, run)
        for i in range(len(dirs) - 1):
            gap = (t0[i + 1] - t1[i]).total_seconds()
            if dirs[i] + dirs[i + 1] == "OI":
                fstay.append((b, gap))
            if dirs[i] + dirs[i + 1] == "IO":
                hstay.append((b, gap))
        for i in range(len(dirs) - 2):
            k = "".join(dirs[i:i + 3])
            if k in ("OIO", "IOI"):
                per.append(dict(bee=b, day=day, tipo=k, T_s=(t0[i + 2] - t0[i]).total_seconds()))
        rows.append(dict(bee=b, day=day, tramos=len(dirs), ida=dirs.count("O"), vuelta=dirs.count("I"),
                         mismo_sentido_adyacentes=same, faltantes_min_frac=same / (len(dirs) + same),
                         racha_alternada_max=best, rodea=(s.route == "around").sum(),
                         sobre_seto=(s.route == "over").sum(), amplia=(s.route == "wide").sum(),
                         inicio=t0[0], fin=t1[-1], lapso_min=(t1[-1] - t0[0]).total_seconds() / 60))
    bd = pd.DataFrame(rows)
    bd.to_csv(out / "stentiford_abeja_dia.csv", index=False)
    log(f"  abejas por número de días: {bd.groupby('bee').size().value_counts().sort_index().to_dict()}")
    nb = bd.groupby("bee").tramos.sum()
    log(f"  tramos por abeja: {sorted(nb.tolist())}")
    log(f"  tramos faltantes (cota inferior: pares adyacentes del mismo sentido): "
        f"{bd.mismo_sentido_adyacentes.sum()} de {bd.tramos.sum() + bd.mismo_sentido_adyacentes.sum()} "
        f"({bd.mismo_sentido_adyacentes.sum() / (bd.tramos.sum() + bd.mismo_sentido_adyacentes.sum()):.2f}); "
        f"por abeja-día, mediana {bd.faltantes_min_frac.median():.2f}, máx {bd.faltantes_min_frac.max():.2f}")
    log(f"  racha máxima de tramos alternados por abeja-día: {sorted(bd.racha_alternada_max.tolist())}")
    q = [10, 25, 50, 75, 90]
    hs = np.array([x for _, x in hstay])
    fs = np.array([x for _, x in fstay])
    log(f"  estadía en la colmena (fin de vuelta → inicio de ida), n = {len(hs)}, s, p10/25/50/75/90: "
        f"{np.percentile(hs, q).round(0).tolist()}, máx {hs.max():.0f}")
    log(f"  estadía en el alimentador (fin de ida → inicio de vuelta), n = {len(fs)}, s, p10/25/50/75/90: "
        f"{np.percentile(fs, q).round(0).tolist()}, máx {fs.max():.0f}")
    p = pd.DataFrame(per)
    med = p.groupby("bee").T_s.transform("median")
    p["largo"] = p.T_s > FACTOR_LARGO * med
    p.to_csv(out / "stentiford_periodos.csv", index=False)
    for nombre, sel in (("sin filtro", p), (f"sin intervalos > {FACTOR_LARGO:g} × mediana de la abeja", p[~p.largo])):
        pb = sel.groupby("bee").T_s.agg(["size", "median", cv])
        log(f"  períodos salida → salida ({nombre}): {len(sel)} en {sel.bee.nunique()} abejas; mediana "
            f"{sel.T_s.median():.0f} s; CV global {cv(sel.T_s):.2f}; por abeja con ≥ 3: "
            + ", ".join(f"{b} n={int(r['size'])} T̃={r['median']:.0f} CV={r['cv']:.2f}"
                        for b, r in pb[pb["size"] >= 3].iterrows()))
    rt = pd.crosstab(f.bee, [f.dir, f.route])
    log("  rutas por abeja y sentido:\n" + rt.to_string())


def hunt(log, out):
    files = sorted((paths.HUNT / "Ant+exploration+trajectories").glob("*.txt"))
    rows, rets = [], []
    for fn in files:
        t, x, y = np.loadtxt(fn, delimiter=",").T
        r = np.hypot(x, y)
        dt = np.diff(t)
        trat, col, ant = fn.stem.split("_")
        row = dict(archivo=fn.name, tratamiento=trat, colonia=col, hormiga=int(ant), n=len(t), T_s=t[-1],
                   dt_mediana=np.median(dt), dt_max=dt.max(), frac_faltante=1 - len(t) / (round(t[-1] / 0.1) + 1),
                   huecos_mayores_1s=int((dt > 1).sum()), r_mediana_mm=np.median(r), r_max_mm=r.max(),
                   frac_r_menor_20mm=(r < 20).mean())
        for r_in, r_out in HUNT_UMBRALES:
            state, times = 0, []
            for ti, ri in zip(t, r):
                if state == 0 and ri > r_out:
                    state = 1
                elif state == 1 and ri < r_in:
                    state = 0
                    times.append(ti)
            iv = np.diff(times)
            row[f"retornos_{r_in:g}_{r_out:g}"] = len(times)
            row[f"cv_intervalo_{r_in:g}_{r_out:g}"] = cv(iv)
            rets += [dict(archivo=fn.name, umbral=f"{r_in:g}/{r_out:g}", t_retorno_s=ti) for ti in times]
        rows.append(row)
    a = pd.DataFrame(rows)
    a.to_csv(out / "hunt_hormigas.csv", index=False)
    pd.DataFrame(rets).to_csv(out / "hunt_retornos.csv", index=False)
    log(f"[Hunt 2016] {len(a)} hormigas: {a.groupby(['tratamiento', 'colonia']).size().to_dict()}")
    log(f"  duración {a.T_s.min():.0f}–{a.T_s.max():.0f} s; dt mediano {a.dt_mediana.median():.3f} s; "
        f"fracción de cuadros faltantes mediana {a.frac_faltante.median():.3f} (máx {a.frac_faltante.max():.3f}); "
        f"hueco máximo {a.dt_max.max():.2f} s; hormigas con huecos > 1 s: {(a.huecos_mayores_1s > 0).sum()}")
    log(f"  r máx (mm) {a.r_max_mm.min():.0f}–{a.r_max_mm.max():.0f}; |x|,|y| ≤ 450 (arena de 90 cm, nido al centro)")
    for r_in, r_out in HUNT_UMBRALES:
        k = f"{r_in:g}_{r_out:g}"
        log(f"  retornos (r < {r_in:g} mm tras r > {r_out:g} mm) por hormiga: mediana "
            f"{a[f'retornos_{k}'].median():.0f}, rango {a[f'retornos_{k}'].min()}–{a[f'retornos_{k}'].max()}; "
            f"CV del intervalo entre retornos (hormigas con ≥ 3 intervalos): mediana "
            f"{a.loc[a[f'retornos_{k}'] >= 4, f'cv_intervalo_{k}'].median():.2f}")


def votier(log, out):
    d = pd.read_csv(paths.VOTIER / "Tracking+data+for+submission.csv", lineterminator="\r")
    d["dt"] = pd.to_datetime(d.datetime, format="%d/%m/%y %H:%M")
    log(f"[Votier] filas {len(d)}, aves {d.birdID.nunique()}, viajes {d.bird_trip_year.nunique()}; "
        f"sin marca de tiempo: {int(d.dt.isna().sum())} filas "
        f"({d[d.dt.isna()].groupby(['status', 'year']).birdID.nunique().to_dict()} aves)")
    ends = pd.concat([d.groupby("bird_trip_year")[["lon", "lat"]].first(),
                      d.groupby("bird_trip_year")[["lon", "lat"]].last()])
    lon0, lat0 = ends.lon.median(), ends.lat.median()
    log(f"  colonia (mediana de los extremos de los viajes): {lat0:.4f} N, {-lon0:.4f} W (Grassholm)")
    d["x_km"] = np.radians(d.lon - lon0) * R_EARTH_KM * np.cos(np.radians(lat0))
    d["y_km"] = np.radians(d.lat - lat0) * R_EARTH_KM
    d["r_km"] = np.hypot(d.x_km, d.y_km)
    d = d.sort_values(["bird_trip_year", "dt"], kind="stable")
    d["dt_min"] = d.groupby("bird_trip_year").dt.diff().dt.total_seconds() / 60
    for k, s in d.groupby(["status", "year"]):
        if s.dt_min.notna().any():
            log(f"  muestreo {k}: dt (min) p10/50/90 {s.dt_min.quantile(.1):.0f}/{s.dt_min.median():.0f}/"
                f"{s.dt_min.quantile(.9):.0f}, máx {s.dt_min.max():.0f}")
    g = d.groupby("bird_trip_year")
    T = g.agg(bird=("birdID", "first"), trip=("tripID", "first"), year=("year", "first"),
              status=("status", "first"), sex=("sex", "first"), n=("lon", "size"), t0=("dt", "min"),
              t1=("dt", "max"), r0=("r_km", "first"), r1=("r_km", "last"), rmin=("r_km", "min"),
              rmax=("r_km", "max"), dt_max_min=("dt_min", "max"))
    T["dur_h"] = (T.t1 - T.t0).dt.total_seconds() / 3600
    far = d.loc[g.r_km.idxmax()].set_index("bird_trip_year")
    T["x_distal_km"], T["y_distal_km"] = far.x_km, far.y_km
    T["rumbo_distal"] = np.degrees(np.arctan2(T.x_distal_km, T.y_distal_km)) % 360
    T = T.reset_index().sort_values(["status", "year", "bird", "t0", "trip"])
    T.to_csv(out / "votier_viajes.csv", index=False)
    for k, s in T.groupby(["status", "year"]):
        log(f"  {k}: viajes {len(s)}; extremos a < 5 km de la colonia {((s.r0 < 5) & (s.r1 < 5)).mean():.2f}; "
            f"pasa a < 5 km {(s.rmin < 5).mean():.2f}; distancia máx (km) mediana {s.rmax.median():.0f}; "
            f"duración (h) mediana {s.dur_h.median():.1f}")
    rows = []
    for (b, y), s in T.groupby(["bird", "year"]):
        s = s.sort_values(["t0", "trip"])
        ids = sorted(s.trip)
        con_t = s.t0.notna().all()
        gap = ((s.t0.shift(-1) - s.t1).dt.total_seconds() / 3600).iloc[:-1] if con_t else pd.Series(dtype=float)
        per = (s.t0.diff().dt.total_seconds() / 3600).iloc[1:] if con_t else pd.Series(dtype=float)
        ang = np.radians(s.rumbo_distal)
        rows.append(dict(bird=b, year=y, status=s.status.iloc[0], sex=s.sex.iloc[0], viajes=len(s),
                         ids_consecutivos=bool(np.all(np.diff(ids) == 1) and ids[0] == 1), con_tiempo=con_t,
                         inicio=s.t0.min(), fin=s.t1.max(), dur_mediana_h=s.dur_h.median(),
                         hueco_mediano_h=gap.median(), periodo_mediano_h=per.median(),
                         cv_periodo=cv(per) if len(per) > 1 else np.nan,
                         frac_ciclo_fuera=(s.dur_h.iloc[:-1].sum() / per.sum()) if len(per) else np.nan,
                         rumbo_distal_medio=np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360,
                         R_rumbo=np.hypot(np.sin(ang).mean(), np.cos(ang).mean()),
                         rmax_mediana_km=s.rmax.median()))
    B = pd.DataFrame(rows).sort_values(["status", "year", "bird"])
    B.to_csv(out / "votier_aves.csv", index=False)
    for k, s in B.groupby("status"):
        log(f"  {k}: aves {len(s)} (años {s.groupby('year').size().to_dict()}); viajes por ave "
            f"{sorted(s.viajes.tolist())}; CV del período salida → salida (aves con ≥ 3 viajes) mediana "
            f"{s.loc[s.viajes >= 3, 'cv_periodo'].median():.2f}; período mediano {s.periodo_mediano_h.median():.1f} h; "
            f"fracción del ciclo fuera de la colonia mediana {s.frac_ciclo_fuera.median():.2f}")
    log(f"  aves en más de un año: {B.groupby('bird').year.nunique().loc[lambda x: x > 1].index.tolist()}")
    for y, s in B[B.con_tiempo].groupby("year"):
        log(f"  ventanas de seguimiento {y}: " + "; ".join(
            f"{k} n={len(u)} {u.inicio.min():%d/%m}–{u.fin.max():%d/%m}" for k, u in s.groupby("status")))


def main():
    out = paths.derived_dir("empirico", "paso1")
    log_dir = paths.output_dir("empirico", "paso1")
    lines = []

    def log(msg):
        lines.append(msg)

    log(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}")
    stentiford(log, out)
    hunt(log, out)
    votier(log, out)
    (log_dir / "log.txt").write_text("\n".join(lines) + "\n")
    print(f"listo: {out} y {log_dir / 'log.txt'}")


if __name__ == "__main__":
    main()
