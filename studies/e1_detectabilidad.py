"""
e1_detectabilidad.py — estudio de detectabilidad: frontera de detectabilidad de D'_i en el plano (CV, n)
(S1.23). Proceso, bases y nulo:
analysis/detectability.py.

Bases (segunda corrida, pedido del autor 2026-09-29):
- `apis_instant` y `apis_incremental`: vuelo y estadías medidos en el modelo (`Rinf-I1`,
  reglas nuevas, geometría simétrica, destino disperso). En los dos modos toda la
  variabilidad del ciclo viene de la celda de destino (período 2c + 6 y 4c + 32), así que
  **el punto del modelo es la variante disperso con CV = CV_geom** (0.136 y 0.100). Se
  evalúa con R = 2000 en n = W/T̄ para las ventanas mínimas (W = 600 y
  3000: n ≈ 22 y 40) y en n = 300 (una corrida de producción de 10⁵ pasos tiene
  ≈ 3600 y ≈ 1330 ciclos por abeja, fuera de la rejilla).
- `bombus`: vuelo = 5 % del tiempo fuera del nido; ahí se ubica la abeja 1 de Woodgate
  (n = 123; CV 0.20 / 0.24 / 0.33 según el umbral de intervalo largo), R = 2000.
- **Empírico** (abeja 1): ciclos remuestreados con reemplazo de sus 123 pares observados
  (tiempo fuera del nido, tiempo en el nido) con el umbral principal (intervalo > 2 × la
  mediana, excluido) y los de sensibilidad (1.5× y 3×). Conversión a pasos:
  s = (tiempo fuera medio con el umbral principal)/120 s por paso; vuelo fijo de 6 pasos
  (5 %), h = round(fuera/s) − 6 (≥ 0), r = round(nido/s). R = 2000, n = 123.
- `generica` (referencia, la primera corrida): vuelo 20, estadías 10 + 10. Mismas semillas
  que en la primera corrida, así que sus resultados son idénticos.

Rejilla en todas las bases: CV ∈ {0.05, …, 0.50} × n ∈ {10, 13, 16, 20, 25, 30, 40, 50, 75,
100, 123, 150, 200, 300}, variantes a, b, c, d y disperso (sin disperso en bombus), R = 400.
Celdas con n < 16 marcadas (`n_menor_16`). Semillas: SeedSequence(2026_09_29) con la clave
(variante, i_CV, i_n) en la genérica y (100 + i_base, variante, i_CV, i_n) en las demás.

Uso:  python studies/e1_detectabilidad.py   (≈ 11 min con 6 procesos; --figuras: solo figuras)
Salida: outputs/detectability/power_grid/{rejilla.csv, woodgate.csv, modelo.csv,
        potencia_<base>.png, dprime.png, log.txt}
"""

import sys
import time
from multiprocessing import get_context

# procesos con "spawn" en todas las plataformas: el método con que se produjeron los resultados (macOS) y sin el
# riesgo de bloqueo de "fork" en un proceso con varios hilos (Linux)
Pool = get_context("spawn").Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis import detectability as de  # noqa: E402
from analysis import empirical as emp  # noqa: E402

CVS = np.round(np.arange(0.05, 0.501, 0.05), 2)
NS = [10, 13, 16, 20, 25, 30, 40, 50, 75, 100, 123, 150, 200, 300]
R, R_PUNTO = 400, 2000
WOOD = {"n": 123, "cv": 0.24, "cv_rango": (0.20, 0.33)}
W_GUIA = {"apis_instant": 600, "apis_incremental": 3000}     # ventanas mínimas
SEED = 2026_09_29
OUT = paths.output_dir("detectability", "power_grid")
NAMES = {"a": "(a) solo parche", "b": "(b) solo nido", "c": "(c) 50/50",
         "d": "(d) distancia de vuelo", "disperso": "disperso (celda del parche)",
         "empirico": "empírico (pares remuestreados)"}
BASE_ORDER = ["generica", "apis_instant", "apis_incremental", "bombus"]
TITLES = {"generica": "base genérica (vuelo 20, estadías 10 + 10; referencia)",
          "apis_instant": "Apis, instant (período 2c + 6, medido en el modelo)",
          "apis_incremental": "Apis, incremental (período 4c + 32, medido en el modelo)",
          "bombus": "Bombus (vuelo = 5 % del tiempo fuera del nido)"}


def woodgate_pools():
    """Pares (fuera, nido) de la abeja 1 en pasos, por umbral de intervalo largo."""
    f = emp.woodgate_flights(pd.read_excel(paths.WOODGATE / emp.WOODGATE_FILE))
    bee1 = f.bee.unique()[0]
    c = {k: emp.woodgate_cycles(f, max_rel=k) for k in (1.5, 2.0, 3.0)}
    c = {k: v[v.bee == bee1].assign(nest=v.cycle - v.flight_duration) for k, v in c.items()}
    s = c[2.0].flight_duration.mean() / 120.0
    pools, info = {}, []
    for k, v in c.items():
        h = np.maximum(np.round(v.flight_duration / s) - 2 * de.BOMBUS.d, 0).astype(int)
        r = np.maximum(np.round(v.nest / s), 0).astype(int)
        pools[k] = de.empirical_base(f"woodgate_{k:g}x", h, r, de.BOMBUS.d)
        per = v.cycle.to_numpy()
        info.append({"umbral": k, "n_ciclos": len(v), "fuera_s": v.flight_duration.mean(),
                     "nido_s": v.nest.mean(), "vuelo_s": v.time_in_flight.mean(),
                     "cv_datos": per.std(ddof=1) / per.mean(), "s_por_paso": s,
                     "corr_fuera_nido": float(np.corrcoef(v.flight_duration, v.nest)[0, 1])})
    return pools, pd.DataFrame(info)


def one(args):
    key, base, variant, cv, n, reps = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, *key]))
    return de.run_cell(rng, variant, float(cv), n, reps, base=base)


def _edges(c):
    c = np.asarray(c, float)
    m = (c[1:] + c[:-1]) / 2
    return np.concatenate([[c[0] - (m[0] - c[0])], m, [c[-1] + (c[-1] - m[-1])]])


def _plot_power(df, bname, points, foot=None):
    """points: lista de (etiqueta, cv, cv_lo, cv_hi, n, {variante: potencia})."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    variants = [v for v in de.VARIANTS if df[(df.base == bname) & (df.variante == v)].alcanzable.any()]
    fig, axs = plt.subplots(1, len(variants), figsize=(3.4 * len(variants) + 1, 4.2), sharey=True,
                            constrained_layout=True)
    norm = BoundaryNorm(np.linspace(0, 1, 11), 256)
    for ax, v in zip(np.atleast_1d(axs), variants):
        d = df[(df.base == bname) & (df.variante == v)].pivot(index="n", columns="cv", values="potencia")
        cvs, ns = d.columns.to_numpy(float), d.index.to_numpy(float)
        Z = d.to_numpy(float)
        cf = ax.pcolormesh(_edges(cvs), _edges(np.log10(ns)), np.ma.masked_invalid(Z), cmap="Blues",
                           norm=norm, shading="flat")
        if np.isfinite(Z).sum() > 4:
            cs = ax.contour(cvs, np.log10(ns), Z, levels=[0.5, 0.8, 0.95],
                            colors=["#555555", "#222222", "#000000"], linewidths=[1, 1.6, 1],
                            linestyles=["--", "-", ":"])
            ax.clabel(cs, fmt="%.2f", fontsize=7)
        ax.axvline(1 / (2 * np.pi), color="#b35806", lw=1.2)
        ax.text(1 / (2 * np.pi) + 0.005, np.log10(290), "CV = 1/2π", color="#b35806", fontsize=7,
                va="top", rotation=90)
        ax.axhspan(_edges(np.log10(ns))[0], np.log10(15.5), color="#999999", lw=0, hatch="///", fill=False)
        ax.axhline(np.log10(15.5), color="#777777", lw=0.8)
        for k, (lab, cv, lo, hi, n, pw) in enumerate(points):
            xerr = None if lo is None else [[cv - lo], [hi - cv]]
            ax.errorbar([cv], [np.log10(n)], xerr=xerr, fmt="o", ms=7, mfc="white", mec="black",
                        ecolor="black", capsize=3, zorder=5)
            txt = pw.get(v)
            if txt is not None:
                ax.annotate(f"{lab}: {txt}", (cv, np.log10(n)), xytext=(6, 7 - 14 * (k % 2)),
                            textcoords="offset points", fontsize=7,
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        ax.set_title(NAMES[v], fontsize=9)
        ax.set_xlabel("CV del período (salida → salida)")
        ax.set_xlim(0.025, 0.525)
    a0 = np.atleast_1d(axs)[0]
    a0.set_ylabel("n ciclos por individuo")
    ticks = [10, 16, 22, 40, 100, 123, 300]
    a0.set_yticks(np.log10(ticks), [str(t) for t in ticks])
    fig.colorbar(cf, ax=axs, label="potencia de D′ᵢ (α = 0.05, nulo de parche al azar)", shrink=0.9)
    fig.suptitle(f"E1, {TITLES[bname]}. Rayado: n < 16. Contornos 0.5 / 0.8 / 0.95.", fontsize=10)
    if foot:
        fig.text(0.01, -0.02, foot, fontsize=8, ha="left", va="top")
    fig.savefig(OUT / f"potencia_{bname}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_dprime(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"a": "#2a6fbb", "b": "#e08214", "c": "#1a9850", "d": "#b2182b", "disperso": "#6a51a3"}
    markers = {"a": "o", "b": "s", "c": "^", "d": "v", "disperso": "D"}
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True, constrained_layout=True)
    for ax, b in zip(axs, BASE_ORDER):
        for v in de.VARIANTS:
            d = df[(df.base == b) & (df.variante == v) & (df.n == 123) & df.alcanzable.astype(bool)]
            if len(d):
                ax.plot(d.cv, d.D_fiel_mediana, marker=markers[v], ms=5, lw=2, color=colors[v], label=NAMES[v])
                ax.plot(d.cv, d.umbral, marker=markers[v], ms=3, lw=1, ls=":", color=colors[v])
        c = np.linspace(0.05, 0.5, 100)
        ax.plot(c, np.exp(-2 * np.pi ** 2 * c ** 2), color="black", lw=1.2, ls="--",
                label=r"$A(T)=e^{-2\pi^2\mathrm{CV}^2}$")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_title(f"{b}, n = 123", fontsize=9)
        ax.set_xlabel("CV")
    axs[0].set_ylabel("mediana de D′ᵢ fiel (línea); umbral 95 % del nulo (punteado)")
    axs[0].legend(fontsize=7, loc="upper right")
    fig.savefig(OUT / "dprime.png", dpi=140)
    plt.close(fig)


def figures(df, modelo, wood):
    for bname in BASE_ORDER:
        points, foot = [], None
        if bname.startswith("apis"):
            m = modelo[modelo.base == bname]
            for _, row in m[m.n < 100].iterrows():
                points.append((f"modelo (W = {W_GUIA[bname]})", row.cv, None, None, row.n,
                               {"disperso": f"{row.potencia:.2f}"}))
        if bname == "bombus":
            w = wood[wood.base == "bombus"].set_index(["variante", "cv"]).potencia
            pw = {v: f"{w[(v, 0.24)]:.2f} ({w[(v, 0.20)]:.2f}–{w[(v, 0.33)]:.2f})" for v in ("a", "b", "c", "d")}
            e = wood[wood.variante == "empirico"].set_index("etiqueta").potencia
            foot = ("Abeja 1 de Woodgate (n = 123): potencia en CV 0.24 (CV 0.20–0.33). Empírico (pares "
                    f"remuestreados): {e['empirico_2x']:.2f} (umbral 2×), {e['empirico_1.5x']:.2f} (1.5×), "
                    f"{e['empirico_3x']:.2f} (3×).")
            points.append(("W1", WOOD["cv"], *WOOD["cv_rango"], WOOD["n"], pw))
        if bname == "generica":
            points.append(("W1", WOOD["cv"], *WOOD["cv_rango"], WOOD["n"], {}))
        _plot_power(df, bname, points, foot)
    _plot_dprime(df)


def main():
    t = time.time()
    pools, winfo = woodgate_pools()
    jobs = []
    for bi, bname in enumerate(BASE_ORDER):
        base = de.BASES[bname]
        for vi, v in enumerate(de.VARIANTS):
            if v == "disperso" and not base.disperso:
                continue
            for ci, cv in enumerate(CVS):
                for ni, n in enumerate(NS):
                    key = (vi, ci, ni) if bname == "generica" else (100 + bi, vi, ci, ni)
                    jobs.append((key, base, v, cv, n, R))
    pjobs, ptags = [], []
    for bi, bname in enumerate(("apis_instant", "apis_incremental")):     # puntos del modelo
        base = de.BASES[bname]
        T, sd = de.geometric_cv(base)
        for k, n in enumerate((W_GUIA[bname] / T, 123, 300)):
            pjobs.append(((200 + bi, k), base, "disperso", sd / T, float(n), R_PUNTO))
            ptags.append(("modelo", bname, n))
    for vi, v in enumerate(("a", "b", "c", "d")):                       # abeja 1, base bombus
        for k, cv in enumerate((0.20, 0.24, 0.33)):
            pjobs.append(((300, vi, k), de.BOMBUS, v, cv, WOOD["n"], R_PUNTO))
            ptags.append(("woodgate", "bombus", WOOD["n"]))
    for k, (thr, base) in enumerate(pools.items()):                    # empírico
        pjobs.append(((400, k), base, "empirico", 0.0, WOOD["n"], R_PUNTO))
        ptags.append(("woodgate", f"empirico_{thr:g}x", WOOD["n"]))
    with Pool(6) as p:
        rows = p.map(one, jobs + pjobs, chunksize=1)
    df = pd.DataFrame(rows[:len(jobs)])
    pts = pd.DataFrame(rows[len(jobs):])
    pts["tipo"] = [a for a, _, _ in ptags]
    pts["etiqueta"] = [b for _, b, _ in ptags]
    df.to_csv(OUT / "rejilla.csv", index=False)
    modelo = pts[pts.tipo == "modelo"]
    wood = pts[pts.tipo == "woodgate"]
    modelo.to_csv(OUT / "modelo.csv", index=False)
    wood.to_csv(OUT / "woodgate.csv", index=False)
    winfo.to_csv(OUT / "woodgate_pares.csv", index=False)

    figures(df, modelo, wood)

    pd.set_option("display.width", 220)
    with open(OUT / "log.txt", "w") as f:
        f.write(f"E1, R = {R} por celda, {len(jobs)} celdas; puntos con R = {R_PUNTO}\n\n")
        for bname in BASE_ORDER:
            f.write(f"===== base {bname}: {de.BASES[bname]}\n")
            for v in de.VARIANTS:
                d = df[(df.base == bname) & (df.variante == v)]
                if not d.alcanzable.any():
                    continue
                d = d.pivot(index="n", columns="cv", values="potencia")
                d.index = [f"{i}{'*' if i < 16 else ''}" for i in d.index]
                f.write(f"Potencia, variante {v} (filas n, columnas CV; * = n < 16):\n{d.round(2).to_string()}\n\n")
            f.write("Mediana de D'_i fiel (n = 123):\n")
            f.write(df[(df.base == bname) & (df.n == 123)].pivot(index="variante", columns="cv",
                                                               values="D_fiel_mediana").round(3).to_string())
            f.write("\n|χ(2π/T̄)| exacto (n = 123):\n")
            f.write(df[(df.base == bname) & (df.n == 123)].pivot(index="variante", columns="cv",
                                                               values="chi_exacto").round(3).to_string())
            f.write("\n\n")
        cols = ["base", "variante", "cv", "cv_realizado", "n", "T_medio", "potencia", "D_fiel_mediana",
                "umbral", "D_nulo_mediana", "A_T", "chi_exacto"]
        f.write("Puntos del modelo (disperso con CV = CV_geom):\n")
        f.write(modelo[["etiqueta"] + cols].round(3).to_string(index=False))
        f.write("\n\nAbeja 1 de Woodgate (n = 123):\n")
        f.write(wood[["etiqueta"] + cols].round(3).to_string(index=False))
        f.write("\n\nPares de la abeja 1 (s = segundos por paso):\n")
        f.write(winfo.round(3).to_string(index=False))
        f.write(f"\n\n{time.time() - t:.0f} s\n")
    print((OUT / "log.txt").read_text())


if __name__ == "__main__":
    if "--figuras" in sys.argv:          # solo las figuras, desde los CSV ya calculados
        figures(pd.read_csv(OUT / "rejilla.csv"), pd.read_csv(OUT / "modelo.csv"), pd.read_csv(OUT / "woodgate.csv"))
    else:
        main()
