"""
Fase de análisis empírico, paso 2 (cierre): detectabilidad predicha con las entradas del
predictor medidas en el paso 1 (CV, perfil y n). **No se calcula ninguna firma con datos
reales** (el chat del artículo 1 decidió que ningún conjunto cumple la regla de inclusión).
Sin corridas del modelo: proceso de renovación del estudio de detectabilidad (`analysis/detectability.py`, variante
"cv_igual" del estudio de F_osc y de la firma estática) y predicción armónica (`analysis/profiles.py`).

Perfiles (T̄ = 120 pasos, vuelo a un paso de Chebyshev por paso, destino puntual (d, d)):
- **Stentiford** (*Apis*, un alimentador): por abeja (las 11 con ≥ 3 períodos de salida a salida
  tras quitar los intervalos > 2 × su mediana), con f_vuelo = 2·tramo/T_p, f_parche =
  alimentador/T_p y T_p = 2·tramo + alimentador + colmena (medianas de la abeja; si le falta
  una estadía, la mediana de todas), su CV y su n (períodos). Perfil agrupado con las medianas
  de todas las abejas y la mediana de los CV por abeja.
- **Votier** (reproductores): fracción del ciclo fuera de la colonia 0.61, CV 0.35. El reparto
  del viaje entre vuelo y estadía en la zona distal sale de q = fracción mediana de las
  fijaciones del viaje con r > r_máx/2 (0.75 en 139 viajes con ≥ 6 fijaciones): con ida y vuelta
  a velocidad constante y h pasos en el destino, q = (d + h)/(2d + h), así que h = d(2q − 1)/(1 − q)
  = 2d. Sensibilidad: q = 0.5 (ida y vuelta sin estadía) y q = 0.8 (h = 3d). Depende de la
  definición de viaje del artículo (el archivo solo trae las fijaciones de los viajes).
- **Woodgate** (abeja 1, *Bombus*): base `BOMBUS` del estudio de detectabilidad (T̄ = 126), CV 0.24 (0.20–0.33), n = 123;
  ya calculado en los estudios de detectabilidad y de F_osc (D′: potencia ≤ 0.24; Φ y R₁: 1.00), se repite aquí para la figura.

Cálculos:
(1) F_osc predicho: armónico (Debye–Waller, `harmonic_fosc`) con el perfil determinista y el CV;
    como referencia, F_osc medido en Δ ∈ T ± 3 en trayectorias sintéticas largas (200 × 300 ciclos).
(2) Stentiford: **precisión** de D′_i (sin nulo: un solo alimentador, límite de identificabilidad):
    sd y semianchura del intervalo central del 95 % (q97.5 − q2.5)/2 de D′_i en R = 1000 réplicas
    con el perfil, el CV y el n de cada abeja, y en n ∈ N_PREC; n necesario para semianchura 0.05
    (interpolación log–log). **Mejor caso:** la simulación supone posiciones completas durante
    todo el ciclo; los datos tienen ≥ 25 % de tramos faltantes y no tienen posición fuera de los
    vuelos.
    Votier: **potencia** de D′_i frente al nulo equivalente a `C-a` (parche al azar entre cuatro,
    pareado) con el perfil, el CV y los n empíricos, y el n necesario para potencia 0.8.
(3) Firma estática: no se predice con los datos (ver el informe).
(4) Mapa del plano (CV × n) por perfil (la frontera depende del perfil): frontera del estudio de detectabilidad
    (potencia 0.8 de D′_i frente a `C-a`) y frontera del predictor armónico (CV en que el F_osc
    armónico iguala el umbral q95 del nulo en ese n), con los conjuntos ubicados. Geometría
    sintética del estudio de detectabilidad (cuatro parches): para Stentiford, la frontera es la que tendría su perfil
    si hubiera varios destinos.

Semillas: SeedSequence([2026_10_04, bloque, i_perfil, i_cv, i_n]).
Uso:  python -m studies.empirico_paso2_detectabilidad [--figura | --votier]   (≈ 10 min con 5 procesos;
      --votier solo exporta votier_reproductores.csv, sin simular)
Salida: outputs/empirico/paso2/{entradas.csv, fosc.csv, precision_stentiford.csv,
        necesario_stentiford.csv, potencia_votier.csv, mapa.csv, fronteras.csv,
        mapa_detectabilidad.png, mapa_detectabilidad.pdf, votier_reproductores.csv, log.txt}
"""

import sys
import time
from multiprocessing import get_context

# procesos con "spawn" en todas las plataformas: el método con que se produjeron los resultados (macOS) y sin el
# riesgo de bloqueo de "fork" en un proceso con varios hilos (Linux)
Pool = get_context("spawn").Pool

import numpy as np
import pandas as pd

import paths
from analysis import detectability as de
from analysis import profiles as pr

OUT = paths.output_dir("empirico", "paso2")
DER = paths.derived_dir("empirico", "paso1")
SEED = 2026_10_04
T_STEPS = 120
FACTOR_LARGO = 2.0
VARIANT = "cv_igual"
R_POW = 400
R_PREC = 1000
N_PREC = (8, 16, 32, 64, 128, 256, 512)
CVS_MAP = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60)
NS_MAP = (8, 16, 32, 64, 123, 250, 500)
NS_VOTIER_EXTRA = (3, 4, 5, 1000)          # además de NS_MAP, solo en CV 0.35
HALF_TARGET = 0.05
LEVEL = 0.8
VOTIER = {"cv": 0.35, "f_fuera": 0.61, "q": 0.75, "q_sens": (0.5, 0.8)}
WOOD = {"cv": 0.24, "cv_rango": (0.20, 0.33), "n": 123}


def base_from(name, f_v, f_p, T=T_STEPS):
    d = max(1, int(round(f_v * T / 2)))
    h = int(round(f_p * T))
    r = T - 2 * d - h
    if r < 1:
        raise ValueError(f"{name}: perfil no realizable")
    return de.Base(name, d, float(h), float(r), disperso=False)


def votier_base(q, name):
    away = VOTIER["f_fuera"] * T_STEPS
    d = min(int(round(away / (2 + (2 * q - 1) / (1 - q)))), int(round(away)) // 2)   # 2d + h = away, h = d(2q−1)/(1−q)
    h = int(round(away)) - 2 * d
    return de.Base(name, d, float(h), float(T_STEPS - 2 * d - h), disperso=False)


def cv(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / x.mean() if len(x) > 1 else np.nan


def stentiford_inputs():
    """Por abeja: medianas de tramo, estadías y período (filtrado), CV y n."""
    f = pd.read_csv(DER / "stentiford_tramos.csv", parse_dates=["t0", "t1"])
    p = pd.read_csv(DER / "stentiford_periodos.csv")
    p = p[~p.largo]
    stays = []
    for (b, day), s in f.sort_values("t0").groupby(["bee", "day"]):
        dirs = s.dir.str[0].str.upper().tolist()
        t0, t1 = s.t0.tolist(), s.t1.tolist()
        for i in range(len(dirs) - 1):
            k = dirs[i] + dirs[i + 1]
            if k in ("OI", "IO"):
                stays.append(dict(bee=b, sitio="alimentador" if k == "OI" else "colmena",
                                  s=(t0[i + 1] - t1[i]).total_seconds()))
    st = pd.DataFrame(stays)
    pool = st.groupby("sitio").s.median()
    leg_all = f.dur_s.median()
    rows = []
    for b, g in p.groupby("bee"):
        if len(g) < 3:
            continue
        sb = st[st.bee == b].groupby("sitio").s.median()
        fe = sb.get("alimentador", np.nan)
        hi = sb.get("colmena", np.nan)
        leg = f.loc[f.bee == b, "dur_s"].median()
        Tp = 2 * leg + (fe if np.isfinite(fe) else pool["alimentador"]) + (hi if np.isfinite(hi) else pool["colmena"])
        rows.append(dict(conjunto="stentiford", perfil=b, n=len(g), cv=cv(g.T_s), T_mediana_s=g.T_s.median(),
                         tramo_s=leg, alimentador_s=fe, colmena_s=hi, T_perfil_s=Tp,
                         f_vuelo=2 * leg / Tp,
                         f_parche=(fe if np.isfinite(fe) else pool["alimentador"]) / Tp,
                         estadia_imputada=not (np.isfinite(fe) and np.isfinite(hi))))
    a = pd.DataFrame(rows)
    Tp = 2 * leg_all + pool["alimentador"] + pool["colmena"]
    agg = dict(conjunto="stentiford", perfil="stentiford_agrupado", n=int(a.n.median()), cv=float(a.cv.median()),
               T_mediana_s=float(p.T_s.median()), tramo_s=leg_all, alimentador_s=pool["alimentador"],
               colmena_s=pool["colmena"], T_perfil_s=Tp, f_vuelo=2 * leg_all / Tp,
               f_parche=pool["alimentador"] / Tp, estadia_imputada=False)
    return pd.concat([a, pd.DataFrame([agg])], ignore_index=True)


def votier_inputs():
    B = pd.read_csv(DER / "votier_aves.csv")
    B = B[(B.status == "breeder") & (B.viajes >= 3)]
    return B[["bird", "year", "viajes", "cv_periodo"]].rename(columns={"viajes": "n", "cv_periodo": "cv"})


def all_bases(sin):
    bases = {}
    for _, r in sin.iterrows():
        bases[r.perfil] = base_from(r.perfil, r.f_vuelo, r.f_parche)
    bases["votier_q0.75"] = votier_base(VOTIER["q"], "votier_q0.75")
    for q in VOTIER["q_sens"]:
        bases[f"votier_q{q:g}"] = votier_base(q, f"votier_q{q:g}")
    bases["woodgate_bombus"] = de.Base("woodgate_bombus", de.BOMBUS.d, de.BOMBUS.h, de.BOMBUS.r, disperso=False)
    return bases


# --------------------------------------------------------------------------- tareas

def task(args):
    """(tipo, clave, base, cv, n, R): 'pot' → potencia frente a `C-a`; 'prec' → D′ fiel;
    'fosc' → F_osc medido en trayectorias largas."""
    kind, key, base, c, n, reps = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, *key]))
    row = {"tipo": kind, "perfil": base.name, "cv": c, "n": n, "R": reps}
    if kind == "fosc":
        sim = de.simulate_cell(rng, VARIANT, c, 300, 200, base=base)
        T = int(round(de.mean_period(VARIANT, base)))
        m = pr.measured_factors(sim["X_fiel"], T, 4 * T)
        Fo = m["F_osc"]
        return {**row, "F_osc_medido_T": float(Fo[T]), "F_osc_medido_max_T3": float(Fo[T - 3:T + 4].max()),
                "D_estacionario": pr.dprime_from_correlation(m["C"], m["C0"], T),
                "cv_realizado": float(sim["periods"].std() / sim["periods"].mean())}
    sim = de.simulate_cell(rng, VARIANT, c, n, reps, base=base)
    Df, _ = de.d_prime(sim["X_fiel"], sim["trips"])
    ok = np.isfinite(Df)
    row.update({"frac_nan": float(1 - ok.mean()), "D_mediana": float(np.nanmedian(Df)),
                "D_media": float(np.nanmean(Df)), "D_sd": float(np.nanstd(Df, ddof=1)),
                "D_q025": float(np.nanquantile(Df, 0.025)), "D_q975": float(np.nanquantile(Df, 0.975))})
    row["semianchura95"] = (row["D_q975"] - row["D_q025"]) / 2
    if kind == "pot":
        Dn, _ = de.d_prime(sim["X_nulo"], sim["trips"])
        if ok.any() and np.isfinite(Dn).any():
            row.update(de.power(Df, Dn))
        else:                     # n < 4: la ventana no alcanza la meseta [2T, 4T)
            row.update({"umbral": np.nan, "potencia": np.nan, "n_fiel": 0, "n_nulo": 0})
        row["D_nulo_mediana"] = float(np.nanmedian(Dn))
    return row


def needed_n(ns, y, target, decreasing=True):
    """n en que y cruza target (interpolación lineal en log n y log y para la semianchura; en
    log n para la potencia). NaN con censura '>' si no cruza en la rejilla."""
    ns, y = np.asarray(ns, float), np.asarray(y, float)
    ok = np.isfinite(y)
    ns, y = ns[ok], y[ok]
    good = y <= target if decreasing else y >= target
    # primer n desde el cual se cumple en todo el resto de la rejilla (evita cruces espurios)
    hit = np.array([k for k in range(len(y)) if good[k:].all()], int)
    if hit.size == 0:
        return np.nan, f"> {int(ns.max())}"
    k = hit[0]
    if k == 0:
        return float(ns[0]), f"≤ {int(ns[0])}"
    x0, x1 = np.log(ns[k - 1]), np.log(ns[k])
    if decreasing:
        y0, y1, t = np.log(y[k - 1]), np.log(y[k]), np.log(target)
    else:
        y0, y1, t = y[k - 1], y[k], target
    return float(np.exp(x0 + (t - y0) * (x1 - x0) / (y1 - y0))), ""


def harmonic_frontier(base, g):
    """CV en que el F_osc armónico iguala el umbral q95 del nulo (interpolado en CV), por n."""
    rows = []
    p = pr.base_profile(base)
    for n, h in g.groupby("n"):
        h = h.sort_values("cv")
        diff = np.array([pr.harmonic_fosc(p, c) for c in h.cv]) - h.umbral.to_numpy()
        k = np.nonzero(diff < 0)[0]
        if k.size == 0:
            cs, cens = float(h.cv.max()), "der"
        elif k[0] == 0:
            cs, cens = float(h.cv.min()), "izq"
        else:
            j = k[0]
            c0, c1 = h.cv.iloc[j - 1], h.cv.iloc[j]
            cs, cens = float(c0 + diff[j - 1] * (c1 - c0) / (diff[j - 1] - diff[j])), ""
        rows.append({"perfil": base.name, "n": n, "cv_star_armonico": cs, "censura_armonico": cens})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- exportación (figura 6)

MARCA_VOTIER = ("# --- inicio: exportación de reproductores de Votier (votier_reproductores.csv) ---",
                "# --- fin: exportación de reproductores de Votier ---")


def exportar_votier():
    """Exporta las aves que entran al mapa (mismo filtro que `votier_inputs`) a votier_reproductores.csv
    y reemplaza en log.txt el bloque de comprobaciones (entre MARCA_VOTIER). No simula ni toca la figura."""
    B = pd.read_csv(DER / "votier_aves.csv")
    B = B[(B.status == "breeder") & (B.viajes >= 3)]
    t = B[["bird", "year", "viajes", "cv_periodo", "frac_ciclo_fuera", "periodo_mediano_h"]].rename(
        columns={"viajes": "n", "cv_periodo": "cv"})
    assert not t.duplicated(["bird", "year"]).any()
    vot = votier_inputs()
    assert (vot.reset_index(drop=True)[["bird", "year", "n", "cv"]] == t.reset_index(drop=True)[["bird", "year", "n", "cv"]]).all().all()
    t.to_csv(OUT / "votier_reproductores.csv", index=False)
    cuenta = t.n.value_counts().sort_index().to_dict()
    bloque = [MARCA_VOTIER[0],
              f"votier_reproductores.csv ({time.strftime('%Y-%m-%d')}): aves de votier_inputs() (breeder, viajes ≥ 3), "
              f"las mismas filas y en el mismo orden que dibuja mapa_detectabilidad.png",
              f"  aves {len(t)}; CV mín {t.cv.min():.4f}, máx {t.cv.max():.4f}, mediana {t.cv.median():.4f}; "
              f"aves por n {cuenta}; NaN en frac_ciclo_fuera {int(t.frac_ciclo_fuera.isna().sum())}, "
              f"en periodo_mediano_h {int(t.periodo_mediano_h.isna().sum())}",
              f"  comprobación del encargo (n = 30; CV 0.009–1.32, mediana 0.355; n = 3: 14, 4: 10, 5: 4, 8: 2): "
              + ("OK" if (len(t) == 30 and round(t.cv.min(), 3) == 0.009 and round(t.cv.max(), 2) == 1.32
                          and round(t.cv.median(), 3) == 0.355 and cuenta == {3: 14, 4: 10, 5: 4, 8: 2}) else "FALLA"),
              MARCA_VOTIER[1]]
    log_path = OUT / "log.txt"
    txt = log_path.read_text() if log_path.exists() else ""
    if MARCA_VOTIER[0] in txt:
        i, j = txt.index(MARCA_VOTIER[0]), txt.index(MARCA_VOTIER[1]) + len(MARCA_VOTIER[1])
        txt = txt[:i].rstrip("\n") + txt[j:].lstrip("\n")
    log_path.write_text(txt.rstrip("\n") + "\n\n" + "\n".join(bloque) + "\n")
    print("\n".join(bloque))


# --------------------------------------------------------------------------- figura

COLORS = {"stentiford_agrupado": "#2a78d6", "votier_q0.75": "#eb6834", "woodgate_bombus": "#1baf7a"}
LABELS = {"stentiford_agrupado": "Stentiford (Apis), perfil agrupado",
          "votier_q0.75": "Votier (alcatraces reproductores)",
          "woodgate_bombus": "Woodgate (Bombus, abeja 1)"}


def figure(fr, ent, vot, nec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for name, g in fr.groupby("perfil"):
        if name not in COLORS:
            continue
        g = g.sort_values("n")
        col = COLORS[name]
        ax.plot(g.cv_star, g.n, "-", color=col, lw=2, label=f"{LABELS[name]}: frontera de E1 (D′, potencia 0.8)")
        ax.plot(g.cv_star_armonico, g.n, "--", color=col, lw=2, label="    predictor armónico (F_osc = umbral q95)")
        cz = g[g.censura == "izq"]
        ax.plot(cz.cv_star, cz.n, "<", color=col, ms=8, mec="white", mew=1.5, ls="none")
    st = ent[(ent.conjunto == "stentiford") & (ent.perfil != "stentiford_agrupado")]
    ax.plot(st.cv, st.n, "o", color=COLORS["stentiford_agrupado"], ms=8, mec="white", mew=2, ls="none",
            label="abejas de Stentiford (n ≤ 8)")
    jit = (np.random.default_rng(0).random(len(vot)) - 0.5) * 0.25
    ax.plot(vot.cv, vot.n * np.exp(jit), "s", color=COLORS["votier_q0.75"], ms=8, mec="white", mew=2,
            ls="none", label="reproductores de Votier (≥ 3 viajes)")
    ax.errorbar([WOOD["cv"]], [WOOD["n"]], xerr=[[WOOD["cv"] - WOOD["cv_rango"][0]], [WOOD["cv_rango"][1] - WOOD["cv"]]],
                fmt="D", color=COLORS["woodgate_bombus"], ms=8, mec="white", mew=2, lw=2, capsize=0,
                label="abeja 1 de Woodgate (CV 0.20–0.33)")
    n05 = nec.loc[nec.perfil == "stentiford_agrupado", "n_semianchura_0.05"]
    if n05.notna().any():
        ax.axhline(float(n05.iloc[0]), color=COLORS["stentiford_agrupado"], lw=1, ls=":")
        ax.text(0.47, float(n05.iloc[0]) * 1.08, f"Stentiford: n para ±{HALF_TARGET:g} en D′ ≈ {float(n05.iloc[0]):.0f} (sin nulo)",
                color=ink, fontsize=8, ha="left")
    ax.set_yscale("log")
    ax.set_xlim(0, 0.76)
    ax.set_ylim(2, 1200)
    ax.set_xlabel("CV del período (salida → salida)")
    ax.set_ylabel("n (ciclos consecutivos por individuo)")
    ax.grid(True, which="major", color="#e4e3df", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h, l = ax.get_legend_handles_labels()          # 6 líneas en la 1.ª columna, 3 conjuntos en la 2.ª
    blank = matplotlib.lines.Line2D([], [], ls="none")
    h, l = h + [blank] * 3, l + [""] * 3
    ax.legend(h, l, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.11), ncol=2)
    ax.set_title("Plano de detectabilidad de D′ con los perfiles empíricos (geometría sintética de E1)",
                 fontsize=9, color=ink, loc="left")
    fig.text(0.01, 0.01, "Detectable a la izquierda de cada frontera (CV bajo) y por encima (n alto); ◁: frontera ≤ 0.05.\n"
             "Votier: con n = 3 viajes, el CV sale de 2 períodos (muy ruidoso). Hunt et al. 2016 (hormigas): sin destino,\n"
             "sin firma temporal posible; no se ubica.", fontsize=7, color=muted, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "mapa_detectabilidad.png", dpi=200)
    fig.savefig(OUT / "mapa_detectabilidad.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- principal

def main():
    t = time.time()
    ent = stentiford_inputs()
    vot = votier_inputs()
    bases = all_bases(ent[ent.conjunto == "stentiford"])
    ent = pd.concat([ent, pd.DataFrame([
        dict(conjunto="votier", perfil=f"votier_q{q:g}", n=8, cv=VOTIER["cv"], f_vuelo=2 * bases[f"votier_q{q:g}"].d / T_STEPS,
             f_parche=bases[f"votier_q{q:g}"].h / T_STEPS) for q in (VOTIER["q"],) + VOTIER["q_sens"]] + [
        dict(conjunto="woodgate", perfil="woodgate_bombus", n=WOOD["n"], cv=WOOD["cv"],
             f_vuelo=2 * de.BOMBUS.d / 126, f_parche=de.BOMBUS.h / 126)])], ignore_index=True)
    ent["d"] = [bases[p].d for p in ent.perfil]
    ent["h"] = [bases[p].h for p in ent.perfil]
    ent["r"] = [bases[p].r for p in ent.perfil]
    ent.to_csv(OUT / "entradas.csv", index=False)
    names = list(bases)
    idx = {k: i for i, k in enumerate(names)}

    tasks = []
    # (1) F_osc medido (referencia) con el CV de cada perfil
    for _, r in ent.iterrows():
        tasks.append(("fosc", (1, idx[r.perfil], 0, 0), bases[r.perfil], float(r.cv), 300, 200))
    # (2a) precisión, Stentiford: n propio y rejilla
    for _, r in ent[ent.conjunto == "stentiford"].iterrows():
        for j, n in enumerate((int(r.n),) + N_PREC):
            tasks.append(("prec", (2, idx[r.perfil], 0, j), bases[r.perfil], float(r.cv), n, R_PREC))
    # (2b) potencia, Votier: CV 0.35 (perfil principal y sensibilidad), n empíricos y rejilla
    for p in ("votier_q0.75",) + tuple(f"votier_q{q:g}" for q in VOTIER["q_sens"]):
        ns = sorted(set(NS_VOTIER_EXTRA + NS_MAP + (8,))) if p == "votier_q0.75" else sorted(set((3, 4, 5, 8) + NS_MAP))
        for j, n in enumerate(ns):
            tasks.append(("pot", (3, idx[p], 0, j), bases[p], VOTIER["cv"], n, R_POW))
    # (4) mapa: tres perfiles × CV × n
    for p in COLORS:
        for i, c in enumerate(CVS_MAP):
            for j, n in enumerate(NS_MAP):
                tasks.append(("pot", (4, idx[p], i, j), bases[p], c, n, R_POW))
    tasks.sort(key=lambda a: -a[4] * (a[5] if a[0] != "fosc" else 1))      # las más caras primero
    with Pool(5) as pool:
        res = pd.DataFrame(pool.map(task, tasks, chunksize=1))

    lines = [f"Paso 2 de la fase empírica (cierre), {time.strftime('%Y-%m-%d')}; Python {sys.version.split()[0]}, "
             f"NumPy {np.__version__}, pandas {pd.__version__}; T̄ = {T_STEPS} pasos, variante {VARIANT}", ""]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    lines += ["Entradas:", ent.round(3).to_string(index=False), ""]

    fo = res[res.tipo == "fosc"].drop(columns=["tipo", "n", "R"]).copy()
    fo["F_osc_armonico"] = [pr.harmonic_fosc(pr.base_profile(bases[p]), c) for p, c in zip(fo.perfil, fo.cv)]
    fo["A_T"] = np.exp(-2 * np.pi ** 2 * fo.cv ** 2)
    fo = fo.merge(ent[["perfil", "conjunto", "n", "f_vuelo", "f_parche"]], on="perfil")
    fo.to_csv(OUT / "fosc.csv", index=False)
    lines += ["(1) F_osc predicho (armónico) y medido en trayectorias sintéticas largas:",
              fo[["conjunto", "perfil", "cv", "n", "f_vuelo", "f_parche", "A_T", "F_osc_armonico",
                  "F_osc_medido_max_T3", "D_estacionario"]].round(3).to_string(index=False), ""]

    pre = res[res.tipo == "prec"].drop(columns=["tipo"])
    pre.to_csv(OUT / "precision_stentiford.csv", index=False)
    nec = []
    for _, r in ent[ent.conjunto == "stentiford"].iterrows():
        g = pre[pre.perfil == r.perfil]
        own = g[g.n == int(r.n)].iloc[0]
        grid = g[g.n.isin(N_PREC)].drop_duplicates("n").sort_values("n")
        n05, cens = needed_n(grid.n, grid.semianchura95, HALF_TARGET)
        nec.append({"perfil": r.perfil, "n": int(r.n), "cv": r.cv,
                    "F_osc_armonico": float(fo.loc[fo.perfil == r.perfil, "F_osc_armonico"].iloc[0]),
                    "D_mediana_n": own.D_mediana, "D_sd_n": own.D_sd, "semianchura95_n": own.semianchura95,
                    "frac_nan_n": own.frac_nan, "D_mediana_n512": float(grid.loc[grid.n == 512, "D_mediana"].iloc[0]),
                    "n_semianchura_0.05": n05, "censura": cens})
    nec = pd.DataFrame(nec)
    abejas = nec[nec.perfil != "stentiford_agrupado"]
    # agrupando las k abejas: semianchura de la media ≈ semianchura individual media / √k
    k = len(abejas)
    nec.to_csv(OUT / "necesario_stentiford.csv", index=False)
    lines += ["(2) Stentiford: precisión de D′_i (sin nulo; mejor caso: posiciones completas en todo el ciclo):",
              nec.round(3).to_string(index=False),
              f"   agrupando las {k} abejas (media de D′_i): semianchura ≈ "
              f"{np.sqrt((abejas.semianchura95_n ** 2).mean() / k):.3f} con sus n", ""]

    pv = res[(res.tipo == "pot") & res.perfil.str.startswith("votier") & (res.cv == VOTIER["cv"])]
    pv = pv.drop_duplicates(["perfil", "n"]).sort_values(["perfil", "n"])
    pv.to_csv(OUT / "potencia_votier.csv", index=False)
    vn = []
    pv["potencia_efectiva"] = pv.potencia.fillna(0) * (1 - pv.frac_nan)     # NaN de D′ = no detección
    for p, g in pv.groupby("perfil"):
        g = g[g.frac_nan < 0.05]           # con n < 5, D′ no está definido en muchas réplicas (W < 4T̄_i)
        n08, cens = needed_n(g.n, g.potencia, LEVEL, decreasing=False)
        vn.append({"perfil": p, "n_potencia_0.8": n08, "censura": cens})
    vn = pd.DataFrame(vn)
    # potencia efectiva en la distribución empírica de n de los reproductores (≥ 3 viajes)
    g0 = pv[pv.perfil == "votier_q0.75"].set_index("n").potencia_efectiva
    emp_pow = float(np.mean([g0.loc[n] if n in g0.index else np.interp(n, g0.index, g0.values) for n in vot.n]))
    lines += ["(2) Votier (reproductores, CV 0.35): potencia de D′_i frente al nulo C-a:",
              pv[["perfil", "n", "frac_nan", "D_mediana", "D_nulo_mediana", "umbral", "potencia", "potencia_efectiva"]].round(3).to_string(index=False),
              vn.to_string(index=False),
              f"   potencia efectiva media sobre la distribución empírica de n (reproductores con ≥ 3 viajes, n = "
              f"{sorted(vot.n.tolist())}): {emp_pow:.3f}", ""]

    mp = res[(res.tipo == "pot") & res.perfil.isin(list(COLORS)) & res.cv.isin(CVS_MAP) & res.n.isin(NS_MAP)]
    mp = mp.drop_duplicates(["perfil", "cv", "n"]).sort_values(["perfil", "n", "cv"])
    mp.to_csv(OUT / "mapa.csv", index=False)
    fr = []
    for (p, n), g in mp.groupby(["perfil", "n"]):
        cs, cens = pr.frontier_cv(g.cv, g.potencia, LEVEL)
        fr.append({"perfil": p, "n": n, "cv_star": cs, "censura": cens})
    fr = pd.DataFrame(fr).merge(pd.concat([harmonic_frontier(bases[p], mp[mp.perfil == p]) for p in COLORS]),
                                on=["perfil", "n"])
    fr.to_csv(OUT / "fronteras.csv", index=False)
    lines += ["(4) Fronteras por perfil (CV*, potencia 0.8; armónica: F_osc = umbral q95):",
              fr.round(3).to_string(index=False), "", f"{time.time() - t:.0f} s"]
    (OUT / "log.txt").write_text("\n".join(lines) + "\n")
    figure(fr, ent, vot, nec)
    print("\n".join(lines))
    exportar_votier()


if __name__ == "__main__":
    if "--votier" in sys.argv:
        exportar_votier()
    elif "--figura" in sys.argv:
        figure(pd.read_csv(OUT / "fronteras.csv"), pd.read_csv(OUT / "entradas.csv"), votier_inputs(),
               pd.read_csv(OUT / "necesario_stentiford.csv"))
    else:
        main()
