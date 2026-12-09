"""
e1b_frontera.py — estudio de F_osc y de la firma estática, puntos (1), (3) y (4). Proceso y nulo: analysis/detectability.py; perfiles y τ_g:
analysis/profiles.py; firma estática: analysis/fidelity.py (`static_signature`).

(1) **Familia de perfiles** (`profiles.family_base`): período medio T̄ = 120 pasos, vuelo
    2d = f_v·T̄ con f_v ∈ {0.05, 0.2, 0.4} (d = 3, 12, 24; distancia y velocidad fijas),
    estadía en el parche f_p·T̄ con f_p ∈ {0.1, 0.3, 0.5, 0.7, 0.9} y el nido con lo que
    resulta (se exige f_nido ≥ 0.05): 12 perfiles. Variabilidad gamma en las dos estadías con
    el mismo CV en cada una (variante "cv_igual"). Referencias: las cuatro bases del estudio de detectabilidad
    (genérica, Apis instant e incremental con destino puntual, Bombus) con la misma variante.
    τ_g del perfil determinista (semianchura a media altura de g_osc/g_osc(0), y la de
    curvatura como alternativa). Rejilla CV ∈ {0.02, …, 0.6} (15 valores) × n ∈ {123, 1000},
    R = 400 réplicas pareadas (fiel y nulo de parche al azar, `C-a`). Potencia de D′_i.
    Frontera CV* (potencia 0.8) por interpolación lineal en CV; colapso sobre
    CV* = c·τ_g/T̄: c_i = CV*_i/(τ_g/T̄)_i (media, sd y CV de los c_i) y ajuste log–log
    log CV* = log c + β·log(τ_g/T̄) (β = 1 si colapsa).
(3) **Firma estática** (con --firmas): además de D′_i, Φ_i y R₁,i de las posiciones con
    ρ > 2 (euclidiana) y su potencia frente al mismo nulo, en la misma rejilla y con las
    mismas semillas (las trayectorias y D′_i son idénticos a los de (1)).
(4) **Abeja 1 de Woodgate** (con --firmas): potencia de D′_i, Φ_i y R₁,i con la base Bombus
    del estudio de detectabilidad, variantes (a), (c) y empírica (pares remuestreados), CV 0.20 / 0.24 / 0.33, n = 123,
    R = 2000; mismas semillas que el estudio de detectabilidad (D′ idéntico al del estudio de detectabilidad).

Semillas: SeedSequence([2026_09_29, 500, i_perfil, i_CV, i_n]); Woodgate: las del estudio de detectabilidad.

Uso:  python studies/e1b_frontera.py [--firmas | --woodgate] [--figuras]
      (1): ≈ 23 min con 5 procesos, ≈ 4 GB por proceso con n = 1000; (3): --firmas; (4): --woodgate
Salida: outputs/detectability/profiles/{perfiles.csv, frontera.csv, frontera_resumen.csv,
        colapso.csv, potencia_mapa.png, colapso.png, frontera_log.txt}; con --firmas,
        además firmas.csv, firmas_resumen.csv, potencia_firmas.png, woodgate_firmas.csv,
        firmas_log.txt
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
from analysis import profiles as pr  # noqa: E402

OUT = paths.output_dir("detectability", "profiles")
SEED = 2026_09_29
T_FAM = 120
F_VUELO = (0.05, 0.2, 0.4)
F_PARCHE = (0.1, 0.3, 0.5, 0.7, 0.9)
CVS = [0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
NS = (123, 1000)
R = 400
LEVEL = 0.8
STATS = ("D", "Phi", "R1")


def profiles():
    out = []
    for fv in F_VUELO:
        for fp in F_PARCHE:
            if 1 - fv - fp < 0.05 - 1e-9:
                continue
            out.append(("familia", pr.family_base(T_FAM, fv, fp), fv, fp))
    for name in ("generica", "apis_instant", "apis_incremental", "bombus"):
        b = de.BASES[name]
        T = 2 * b.d + b.h + b.r
        out.append(("base E1", b, 2 * b.d / T, b.h / T))
    return out


def profile_table():
    rows = []
    for i, (kind, b, fv, fp) in enumerate(profiles()):
        t = pr.tau_g(pr.base_profile(b))
        rows.append({"i_perfil": i, "tipo": kind, "perfil": b.name, "d": b.d, "h": b.h, "r": b.r,
                     "T": t["L"], "f_vuelo": fv, "f_parche": fp, "f_nido": 1 - fv - fp,
                     "tau_hwhm": t["hwhm"], "tau_curv": t["curv"],
                     "tau_hwhm_rel": t["hwhm_rel"], "tau_curv_rel": t["curv_rel"]})
    return pd.DataFrame(rows)


def cell(args, seed=None):
    key, base, variant, cv, n, reps, firmas = args
    rng = np.random.default_rng(np.random.SeedSequence([SEED, *key] if seed is None else seed))
    row = {"perfil": base.name, "variante": variant, "cv": cv, "n": n, "R": reps}
    sim = de.simulate_cell(rng, variant, cv, n, reps, base=base)
    if sim is None:
        return {**row, "alcanzable": False}
    per = sim["periods"]
    row.update({"alcanzable": True, "T_medio": float(per.mean()), "cv_realizado": float(per.std() / per.mean()),
                "W": sim["W"]})
    res = {}
    if firmas != "solo":          # en la rejilla de (3) D′ ya está en frontera.csv (mismas semillas)
        res["D"] = (de.d_prime(sim["X_fiel"], sim["trips"])[0], de.d_prime(sim["X_nulo"], sim["trips"])[0])
    if firmas:
        from analysis.fidelity import static_signature
        sf, sn = static_signature(sim["X_fiel"]), static_signature(sim["X_nulo"])
        res["Phi"] = (sf["Phi"], sn["Phi"])
        res["R1"] = (sf["R1"], sn["R1"])
    for k, (f, z) in res.items():
        p = de.power(f, z)
        row.update({f"potencia_{k}": p["potencia"], f"umbral_{k}": p["umbral"],
                    f"{k}_fiel_mediana": float(np.nanmedian(f)), f"{k}_nulo_mediana": float(np.nanmedian(z))})
    return row


def collapse(summary, tau_col):
    """Colapso por n (`profiles.collapse_fit`), sin las fronteras censuradas."""
    rows = []
    for n, g in summary.groupby("n"):
        ok = g[g.censura == ""]
        rows.append({"n": n, "tau": tau_col, **pr.collapse_fit(ok[tau_col], ok.cv_star)})
    return pd.DataFrame(rows)


def summarize(df, ptab, stat="D"):
    rows = []
    for (name, n), g in df.groupby(["perfil", "n"]):
        g = g.sort_values("cv")
        cs, cens = pr.frontier_cv(g.cv, g[f"potencia_{stat}"], LEVEL)
        rows.append({"perfil": name, "n": n, "cv_star": cs, "censura": cens})
    s = pd.DataFrame(rows).merge(ptab, on="perfil")
    if stat == "D":           # criterio en la frontera: F_osc armónico, umbral del nulo y D′ fiel
        bases = {b.name: b for _, b, _, _ in profiles()}
        extra = []
        for _, r in s.iterrows():
            g = df[(df.perfil == r.perfil) & (df.n == r.n)].sort_values("cv")
            extra.append({"F_osc_armonica_en_cv_star": pr.harmonic_fosc(pr.base_profile(bases[r.perfil]), r.cv_star),
                          "umbral_nulo_en_cv_star": float(np.interp(r.cv_star, g.cv, g.umbral_D)),
                          "D_fiel_en_cv_star": float(np.interp(r.cv_star, g.cv, g.D_fiel_mediana))})
        s = pd.concat([s.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    return s.sort_values(["n", "i_perfil"])


def _plot_map(df, ptab, summ, col, fname, title, coll=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(NS), figsize=(6.2 * len(NS), 4.8), sharey=True, constrained_layout=True)
    d = df.merge(ptab[["perfil", "tau_hwhm_rel", "tipo"]], on="perfil")
    for ax, n in zip(axs, NS):
        g = d[d.n == n]
        for kind, mk in (("familia", "s"), ("base E1", "D")):
            h = g[g.tipo == kind]
            sc = ax.scatter(h.cv, h.tau_hwhm_rel, c=h[col], cmap="Blues", vmin=0, vmax=1, marker=mk,
                            s=70, edgecolors="#444444", linewidths=0.4)
        if summ is not None:
            s = summ[(summ.n == n) & (summ.censura == "")]
            ax.plot(s.cv_star, s.tau_hwhm_rel, "o", mfc="none", mec="#b2182b", ms=9, mew=1.6,
                    label="frontera (potencia 0.8)")
            if coll is not None:
                c = coll[(coll.n == n) & (coll.tau == "tau_hwhm_rel")].iloc[0]
                yy = np.linspace(0.02, 0.18, 50)
                ax.plot(c.c_mc * yy, yy, color="#b2182b", lw=1.2,
                        label=f"CV* = c·τ_g/T̄, c = {c.c_mc:.2f} (CV de c_i {c.c_cv:.2f})")
        yy = np.linspace(0.02, 0.18, 50)
        ax.plot(np.full_like(yy, 1 / (2 * np.pi)), yy, color="#b35806", lw=1, ls="--", label="CV = 1/2π")
        ax.set_xscale("log")
        ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.3, 0.6], ["0.02", "0.05", "0.1", "0.2", "0.3", "0.6"])
        ax.set_xlabel("CV del período")
        ax.set_title(f"n = {n} ciclos", fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    axs[0].set_ylabel("τ_g/T̄ (semianchura a media altura de g_osc)")
    fig.colorbar(sc, ax=axs, label="potencia (α = 0.05, nulo C-a)", shrink=0.9)
    fig.suptitle(title + "  Cuadrados: familia (T̄ = 120); rombos: bases de E1.", fontsize=10)
    fig.savefig(OUT / fname, dpi=140)
    plt.close(fig)


def _plot_collapse(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    colors = {123: "#2a6fbb", 1000: "#b2182b"}
    for ax, tau, lab in zip(axs, ("tau_hwhm_rel", "tau_curv_rel"),
                            ("semianchura a media altura", "curvatura (Debye–Waller)")):
        for n in NS:
            s = summ[summ.n == n]
            ok = s.censura == ""
            for kind, mk in (("familia", "s"), ("base E1", "D")):
                m = ok & (s.tipo == kind)
                ax.plot(s[m][tau], s[m].cv_star, mk, color=colors[n], ms=6,
                        label=f"n = {n}" if kind == "familia" else None)
                m = (~ok) & (s.tipo == kind)
                ax.plot(s[m][tau], s[m].cv_star, mk, mfc="none", color=colors[n], ms=6)
            x = s[ok][tau].to_numpy()
            c = np.sum(x * s[ok].cv_star) / np.sum(x * x)
            xx = np.linspace(0, 0.2, 10)
            ax.plot(xx, c * xx, color=colors[n], lw=1, ls="--")
        xx = np.linspace(0, 0.2, 10)
        ax.plot(xx, xx, color="#777777", lw=0.8, ls=":", label="CV* = τ_g/T̄")
        ax.set_xlabel(f"τ_g/T̄ ({lab})")
        ax.set_ylabel("CV* (potencia de D′ = 0.8)")
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
        ax.legend(fontsize=8)
    fig.suptitle("E1b (1): frontera de D′ frente a τ_g/T̄. Huecos: censurada (fuera de la rejilla). "
                 "Rombos: bases de E1. Rayas: CV* = c·τ_g/T̄ por mínimos cuadrados.", fontsize=9)
    fig.savefig(OUT / "colapso.png", dpi=140)
    plt.close(fig)


def jobs(firmas):
    out = []
    for i, (_, b, _, _) in enumerate(profiles()):
        for ci, cv in enumerate(CVS):
            for ni, n in enumerate(NS):
                out.append(((500, i, ci, ni), b, "cv_igual", cv, n, R, firmas))
    return out


def main_frontier():
    t = time.time()
    ptab = profile_table()
    ptab.to_csv(OUT / "perfiles.csv", index=False)
    J = sorted(jobs(False), key=lambda j: -j[4])          # primero n = 1000 (las más largas)
    with Pool(5, maxtasksperchild=4) as p:
        rows = p.map(cell, J, chunksize=1)
    df = pd.DataFrame(rows).sort_values(["perfil", "n", "cv"])
    df.to_csv(OUT / "frontera.csv", index=False)
    figures_frontier(df, ptab, time.time() - t)


def figures_frontier(df, ptab, elapsed=None):
    summ = summarize(df, ptab, "D")
    summ.to_csv(OUT / "frontera_resumen.csv", index=False)
    coll = pd.concat([collapse(summ[summ.tipo == "familia"], tau).assign(con_bases=False)
                      for tau in ("tau_hwhm_rel", "tau_curv_rel")]
                     + [collapse(summ, tau).assign(con_bases=True) for tau in ("tau_hwhm_rel", "tau_curv_rel")],
                     ignore_index=True)
    coll.to_csv(OUT / "colapso.csv", index=False)
    _plot_map(df, ptab, summ, "potencia_D", "potencia_mapa.png", "E1b (1): potencia de D′ᵢ.",
              coll[~coll.con_bases.astype(bool)])
    _plot_collapse(summ)
    pd.set_option("display.width", 250)
    with open(OUT / "frontera_log.txt", "w") as f:
        f.write(f"E1b (1): R = {R}, variante cv_igual, T̄ = {T_FAM} en la familia\n\nPerfiles:\n")
        f.write(ptab.round(3).to_string(index=False))
        for n in NS:
            d = df[df.n == n].pivot(index="perfil", columns="cv", values="potencia_D")
            f.write(f"\n\nPotencia de D′ (n = {n}):\n{d.round(2).to_string()}")
        f.write("\n\nFrontera (potencia 0.8):\n")
        f.write(summ[["perfil", "tipo", "n", "cv_star", "censura", "tau_hwhm_rel", "tau_curv_rel",
                      "F_osc_armonica_en_cv_star", "umbral_nulo_en_cv_star", "D_fiel_en_cv_star"]].round(3)
                .to_string(index=False))
        f.write("\n\nColapso CV* = c·τ_g/T̄:\n" + coll.round(3).to_string(index=False))
        if elapsed is not None:
            f.write(f"\n\n{elapsed:.0f} s\n")
    print((OUT / "frontera_log.txt").read_text())


def main_firmas():
    t = time.time()
    ptab = pd.read_csv(OUT / "perfiles.csv")
    J = sorted(jobs("solo"), key=lambda j: -j[4])
    with Pool(5, maxtasksperchild=4) as p:
        rows = p.map(cell, J, chunksize=1)
    df = pd.DataFrame(rows).sort_values(["perfil", "n", "cv"])
    df.to_csv(OUT / "firmas.csv", index=False)
    figures_firmas(df, ptab, time.time() - t)


def figures_firmas(df, ptab, elapsed=None):
    fr = pd.read_csv(OUT / "frontera.csv")
    full = df.merge(fr[["perfil", "n", "cv", "potencia_D", "umbral_D", "D_fiel_mediana"]], on=["perfil", "n", "cv"])
    summ = pd.concat([summarize(full, ptab, st)[["perfil", "tipo", "n", "cv_star", "censura", "tau_hwhm_rel"]]
                      .assign(estadistico=st) for st in STATS], ignore_index=True)
    summ.to_csv(OUT / "firmas_resumen.csv", index=False)
    for st, lab in (("Phi", "Φᵢ"), ("R1", "R₁,ᵢ")):
        _plot_map(full, ptab, None, f"potencia_{st}", f"potencia_{st}.png", f"E1b (3): potencia de {lab}.")
    pd.set_option("display.width", 250)
    with open(OUT / "firmas_log.txt", "w") as f:
        f.write(f"E1b (3): firma estática (ρ > 2), R = {R}, variante cv_igual; nulo C-a pareado\n")
        for st in ("Phi", "R1"):
            for n in NS:
                d = full[full.n == n].pivot(index="perfil", columns="cv", values=f"potencia_{st}")
                f.write(f"\nPotencia de {st} (n = {n}):\n{d.round(2).to_string()}\n")
            for n in NS:
                d = full[full.n == n].pivot(index="perfil", columns="cv", values=f"{st}_fiel_mediana")
                f.write(f"\nMediana de {st} fiel (n = {n}):\n{d.round(3).to_string()}\n")
                d = full[full.n == n].pivot(index="perfil", columns="cv", values=f"umbral_{st}")
                f.write(f"\nUmbral 95 % del nulo de {st} (n = {n}):\n{d.round(3).to_string()}\n")
        f.write("\nFronteras (potencia 0.8; 'der' = no baja de 0.8 en la rejilla):\n")
        f.write(summ.pivot_table(index=["perfil", "n"], columns="estadistico", values="cv_star").round(3).to_string())
        f.write("\n\nCensura:\n" + summ.pivot_table(index=["perfil", "n"], columns="estadistico", values="censura",
                                                     aggfunc="first").to_string())
        if elapsed is not None:
            f.write(f"\n\n{elapsed:.0f} s\n")
    print((OUT / "firmas_log.txt").read_text())


def main_woodgate():
    """(4): abeja 1 de Woodgate con la base Bombus; mismas semillas que el estudio de detectabilidad."""
    t = time.time()
    from studies.e1_detectabilidad import SEED as SEED_E1, woodgate_pools
    pools, _ = woodgate_pools()
    J = []
    for vi, v in enumerate(("a", "b", "c", "d")):
        if v not in ("a", "c"):
            continue
        for k, cv in enumerate((0.20, 0.24, 0.33)):
            J.append(((300, vi, k), de.BOMBUS, v, cv, 123, 2000, True, f"{v}"))
    for k, (thr, b) in enumerate(pools.items()):
        J.append(((400, k), b, "empirico", 0.0, 123, 2000, True, f"empirico_{thr:g}x"))

    def run(j):
        key, b, v, cv, n, reps, firmas, lab = j
        return {"etiqueta": lab, **cell(((None,), b, v, cv, n, reps, firmas), seed=[SEED_E1, *key])}

    rows = [run(j) for j in J]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "woodgate_firmas.csv", index=False)
    cols = ["etiqueta", "cv", "cv_realizado", "potencia_D", "potencia_Phi", "potencia_R1", "D_fiel_mediana",
            "umbral_D", "Phi_fiel_mediana", "umbral_Phi", "R1_fiel_mediana", "umbral_R1"]
    txt = (f"E1b (4): abeja 1 de Woodgate, base Bombus, n = 123, R = 2000 (semillas de E1)\n\n"
           f"{df[cols].round(3).to_string(index=False)}\n\n{time.time() - t:.0f} s\n")
    (OUT / "woodgate_firmas_log.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    if "--woodgate" in sys.argv:
        main_woodgate()
    elif "--firmas" in sys.argv and "--figuras" in sys.argv:
        figures_firmas(pd.read_csv(OUT / "firmas.csv"), pd.read_csv(OUT / "perfiles.csv"))
    elif "--firmas" in sys.argv:
        main_firmas()
    elif "--figuras" in sys.argv:
        figures_frontier(pd.read_csv(OUT / "frontera.csv"), pd.read_csv(OUT / "perfiles.csv"))
    else:
        main_frontier()
