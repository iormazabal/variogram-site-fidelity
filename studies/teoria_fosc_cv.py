"""
Figura 2 del artículo 1: predictor armónico de F_osc en función del CV y coeficientes de Fourier del
perfil, para las bases del estudio de detectabilidad (apis_instant, apis_incremental, bombus; outputs/detectability/profiles/perfiles.csv).
Sin corridas del modelo. Salida estable para el manuscrito (paths.TEORIA, versionada con git add -f).

fosc_cv.csv (objetivo puntual (d, d), perfil determinista con las estadías medias, `pr.base_profile`):
- F_osc_armonico: `profiles.harmonic_fosc` (χ_k gaussiano, e^{−2π²k²CV²}; válido con CV ≲ 0.15, S1.23);
- A = e^{−2π²CV²};
- F_osc_gamma / F_osc_gamma_re: Σ P_k χ_k / Σ P_k con la función característica exacta de una gamma de
  media 1 y el mismo CV, χ_k = (1 − 2πik·CV²)^{−1/CV²}: módulo (envolvente) y parte real (en fase a Δ = T̄);
- F_osc_exacto / F_osc_exacto_maxT3: F_osc exacto de renovación (`profiles.stays_renewal_correlation`)
  con las estadías del reparto "cv_igual" del estudio de F_osc y de la firma estática y del paso 2 (h y r gamma independientes, sd ∝ media, CV del
  período = cv), discretizadas a enteros como en el estudio de detectabilidad (redondeo: pmf = F(k + ½) − F(k − ½)), en
  Δ = round(T̄) y máximo en T ± 3 (el mínimo del MSD que usa D′); cv_realizado: el CV del período con
  las pmf discretizadas;
- valido_gauss = (cv ≤ 0.15).
Objetivo disperso (solo las bases de Apis): un punto en CV_geom, con el F_osc exacto del destino i.i.d.
de R1 (`dispersed_cells` + `iid_destination_correlation`); sin perfil periódico único, así que las
columnas armónica, gamma y A quedan vacías.

coef_fourier.csv: P_k (la misma P de `harmonic_fosc`, sumando ±k) y P_k_rel = P_k / Σ P_k, k ≥ 1.

Uso: python -m studies.teoria_fosc_cv     (segundos)
Salida: outputs/teoria/{fosc_cv.csv, coef_fourier.csv, log.txt}
"""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import paths
from analysis import detectability as de
from analysis import profiles as pr

OUT = paths.TEORIA
PERFILES = ("apis_instant", "apis_incremental", "bombus")
CVS = np.round(np.arange(0, 0.4 + 1e-9, 0.005), 3)
CV_GAUSS = 0.15
COLA = 1e-12
UMBRAL_SEP = 0.02


# --------------------------------------------------------------------------- funciones

def pesos(p):
    """|k| y P_k del perfil (mismo cálculo que profiles.harmonic_fosc)."""
    q = np.asarray(p, float) - np.mean(p, axis=0)
    P = (np.abs(np.fft.fft(q, axis=0)) ** 2).sum(axis=1)
    k = np.abs(np.fft.fftfreq(len(q), 1 / len(q))).astype(int)
    return k, P


def chi_gamma(cv, K):
    """E e^{2πi k u}, k = 0…K, con u ~ gamma de media 1 y CV dado (complejo; 1 con CV = 0)."""
    if cv == 0:
        return np.ones(K + 1, complex)
    return (1 - 2j * np.pi * np.arange(K + 1) * cv ** 2) ** (-1 / cv ** 2)


def fosc_chi(k, P, chi):
    return float(np.sum(P * np.asarray(chi)[k]) / np.sum(P))


def pmf_gamma_entera(media, sd):
    """pmf de round(X), X ~ gamma(media, sd), en los enteros ≥ 0 (cola superior < COLA)."""
    if sd <= 0 or media <= 0:
        return np.array([int(round(media))]), np.array([1.0])
    g = stats.gamma(a=(media / sd) ** 2, scale=sd ** 2 / media)
    kmax = int(np.ceil(g.isf(COLA))) + 1
    ks = np.arange(kmax + 1)
    p = np.diff(g.cdf(np.concatenate([[0.0], ks + 0.5])))
    keep = p > 0
    return ks[keep], p[keep] / p[keep].sum()


def fosc_exacto_cv_igual(b, cv):
    """F_osc exacto (Δ = round T̄ y máximo en T ± 3) y CV realizado, reparto cv_igual."""
    T = 2 * b.d + b.h + b.r
    cs = cv * T / np.hypot(b.h, b.r)
    hv, ph = pmf_gamma_entera(b.h, cs * b.h)
    rv, prr = pmf_gamma_entera(b.r, cs * b.r)
    mh, mr = np.sum(hv * ph), np.sum(rv * prr)
    var = np.sum(ph * (hv - mh) ** 2) + np.sum(prr * (rv - mr) ** 2)
    Tbar = 2 * b.d + mh + mr
    T0 = int(round(Tbar))
    lags = np.arange(T0 - 3, T0 + 4)
    ex = pr.stays_renewal_correlation(b.d, hv, ph, rv, prr, lags)
    assert abs(ex["Tbar"] - Tbar) < 1e-9
    return float(ex["F_osc"][3]), float(ex["F_osc"].max()), float(np.sqrt(var) / Tbar), Tbar


def fosc_exacto_disperso(b):
    prof, per, pi, _ = pr.dispersed_cells(b)
    per, pi = np.asarray(per, float), np.asarray(pi, float)
    Tbar = float(np.sum(pi * per))
    T0 = int(round(Tbar))
    ex = pr.iid_destination_correlation(prof, per.astype(int), pi, np.arange(T0 - 3, T0 + 4))
    cvr = float(np.sqrt(np.sum(pi * (per - Tbar) ** 2)) / Tbar)
    return float(ex["F_osc"][3]), float(ex["F_osc"].max()), cvr, Tbar


def git_info(archivos):
    def run(*a):
        return subprocess.run(["git", *a], cwd=paths.ROOT, capture_output=True, text=True).stdout.strip()
    sucio = run("status", "--porcelain", "--", *archivos)
    return run("rev-parse", "HEAD"), sucio


def primer_cv(x, y, cvs, umbral=UMBRAL_SEP):
    d = np.abs(np.asarray(x) - np.asarray(y))
    i = np.nonzero(d > umbral)[0]
    return f"{cvs[i[0]]:.3f}" if i.size else "ninguno ≤ 0.40"


# --------------------------------------------------------------------------- principal

def main():
    script = Path(__file__).resolve()
    commit, sucio = git_info([str(script.relative_to(paths.ROOT)), "analysis/profiles.py", "paths.py"])
    L = [f"Figura 2: predictor armónico de F_osc frente al CV ({pd.Timestamp.now():%Y-%m-%d}); "
         f"Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}",
         f"script studies/teoria_fosc_cv.py, sha256 {hashlib.sha256(script.read_bytes()).hexdigest()}; "
         f"commit {commit}" + (f" (con cambios sin commit: {sucio!r})" if sucio else " (sin cambios sin commit en "
                                 "el script, analysis/profiles.py ni paths.py)"),
         ""]
    log = L.append

    pf = pd.read_csv(paths.output_dir("detectability", "profiles") / "perfiles.csv")
    pf = pf[pf.tipo == "base E1"].set_index("perfil")
    filas, coefs, sep = [], [], []
    for nombre in PERFILES:
        b = de.BASES[nombre]
        r = pf.loc[nombre]
        assert (int(r.d), float(r.h), float(r.r)) == (b.d, float(b.h), float(b.r)), nombre
        p = pr.base_profile(b)
        k, P = pesos(p)
        K = int(k.max())
        for kk in range(1, K + 1):
            coefs.append(dict(perfil=nombre, objetivo="puntual", k=kk, P_k=float(P[k == kk].sum()),
                              P_k_rel=float(P[k == kk].sum() / P.sum())))
        for cv in CVS:
            cg = chi_gamma(cv, K)
            fe, fe3, cvr, Tbar = fosc_exacto_cv_igual(b, cv)
            filas.append(dict(perfil=nombre, objetivo="puntual", cv=cv,
                              F_osc_armonico=pr.harmonic_fosc(p, cv), A=np.exp(-2 * np.pi ** 2 * cv ** 2),
                              F_osc_gamma=fosc_chi(k, P, np.abs(cg)), F_osc_gamma_re=fosc_chi(k, P, cg.real),
                              F_osc_exacto=fe, F_osc_exacto_maxT3=fe3, cv_realizado=cvr, T_medio=Tbar,
                              valido_gauss=bool(cv <= CV_GAUSS)))
        if b.disperso:
            Tg, sd = de.geometric_cv(b)
            fe, fe3, cvr, Tbar = fosc_exacto_disperso(b)
            filas.append(dict(perfil=nombre, objetivo="disperso", cv=sd / Tg, F_osc_armonico=np.nan, A=np.nan,
                              F_osc_gamma=np.nan, F_osc_gamma_re=np.nan, F_osc_exacto=fe, F_osc_exacto_maxT3=fe3,
                              cv_realizado=cvr, T_medio=Tbar, valido_gauss=bool(sd / Tg <= CV_GAUSS)))
    df = pd.DataFrame(filas)
    cf = pd.DataFrame(coefs)
    assert np.allclose(cf.groupby("perfil").P_k_rel.sum(), 1.0)
    df.to_csv(OUT / "fosc_cv.csv", index=False)
    cf.to_csv(OUT / "coef_fourier.csv", index=False)

    # Comprobaciones del encargo
    log("[comprobaciones] objetivo puntual (F_osc_armonico = harmonic_fosc, χ gaussiano):")
    pu = df[df.objetivo == "puntual"].set_index(["perfil", "cv"])
    for nombre, cv, esp, a_esp in (("apis_instant", 0.136, 0.690, 0.694), ("apis_incremental", 0.100, 0.779, 0.821),
                                   ("bombus", 0.240, 0.056, None)):
        f = pr.harmonic_fosc(pr.base_profile(de.BASES[nombre]), cv)      # 0.136 no está en la rejilla
        a = np.exp(-2 * np.pi ** 2 * cv ** 2)
        log(f"  {nombre}, CV {cv:.3f}: F_osc_armonico {f:.4f} (esperado {esp}: "
            f"{'OK' if round(f, 3) == esp else 'difiere en el 3.er decimal'})"
            + (f"; A {a:.4f} (esperado {a_esp}: {'OK' if round(a, 3) == a_esp else 'FALLA'})" if a_esp else ""))
    for nombre in ("apis_instant", "apis_incremental"):
        b = de.BASES[nombre]
        Tg, sd = de.geometric_cv(b)
        log(f"  {nombre} con su CV_geom exacto ({sd / Tg:.4f}, el del texto §3.2): F_osc_armonico "
            f"{pr.harmonic_fosc(pr.base_profile(b), sd / Tg):.4f}, A {np.exp(-2 * np.pi ** 2 * (sd / Tg) ** 2):.4f}")
    p2 = pd.read_csv(paths.output_dir("empirico", "paso2") / "fosc.csv").set_index("perfil").loc["woodgate_bombus"]
    rb = pu.loc[("bombus", 0.24)]
    log(f"  bombus, CV 0.24: paso2/fosc.csv F_osc_armonico {p2.F_osc_armonico:.4f} (gaussiano, el mismo cálculo); "
        f"simulado con estadías gamma (cv_igual, 200 × 300 ciclos) F_osc en Δ = T {p2.F_osc_medido_T:.4f}, "
        f"máx en T ± 3 {p2.F_osc_medido_max_T3:.4f}; aquí exacto {rb.F_osc_exacto:.4f} (máx T ± 3 "
        f"{rb.F_osc_exacto_maxT3:.4f}), gamma {rb.F_osc_gamma:.4f}, gamma en fase {rb.F_osc_gamma_re:.4f}")
    log(f"  NOTA: en bombus con CV 0.24 el gaussiano coincide con la simulación con estadías gamma dentro de 0.002 "
        f"({p2.F_osc_armonico:.4f} frente a {p2.F_osc_medido_T:.4f}), aunque CV 0.24 esté fuera de su rango nominal "
        f"(CV ≲ 0.15, S1.23): la validez de la aproximación gaussiana depende del perfil, no solo del CV.")

    log("\n[separación] primer CV de la rejilla en que |diferencia| > %.2f (objetivo puntual):" % UMBRAL_SEP)
    for nombre, g in pu.groupby(level="perfil"):
        g = g.droplevel(0)
        cvs = g.index.to_numpy()
        fila = dict(perfil=nombre,
                    gamma_vs_armonico=primer_cv(g.F_osc_gamma, g.F_osc_armonico, cvs),
                    gamma_re_vs_armonico=primer_cv(g.F_osc_gamma_re, g.F_osc_armonico, cvs),
                    exacto_vs_armonico=primer_cv(g.F_osc_exacto, g.F_osc_armonico, cvs),
                    exacto_maxT3_vs_armonico=primer_cv(g.F_osc_exacto_maxT3, g.F_osc_armonico, cvs),
                    exacto_vs_gamma=primer_cv(g.F_osc_exacto, g.F_osc_gamma, cvs),
                    exacto_vs_gamma_re=primer_cv(g.F_osc_exacto, g.F_osc_gamma_re, cvs),
                    cv_realizado_max_desvio=float(np.max(np.abs(g.cv_realizado - cvs))))
        sep.append(fila)
    sep = pd.DataFrame(sep)
    pd.set_option("display.width", 250)
    log(sep.to_string(index=False))

    log("\n[tabla] F_osc en CV 0, 0.05, …, 0.40 (objetivo puntual):")
    t = df[(df.objetivo == "puntual") & df.cv.isin(np.round(np.arange(0, 0.41, 0.05), 3))]
    log(t[["perfil", "cv", "F_osc_armonico", "A", "F_osc_gamma", "F_osc_gamma_re", "F_osc_exacto",
           "F_osc_exacto_maxT3", "cv_realizado"]].round(4).to_string(index=False))
    log("\n[disperso] (solo Apis; un punto en CV_geom, F_osc exacto del destino i.i.d. de R1):")
    log(df[df.objetivo == "disperso"][["perfil", "cv", "cv_realizado", "T_medio", "F_osc_exacto",
                                      "F_osc_exacto_maxT3"]].round(4).to_string(index=False))
    log("\n[coeficientes] P_k_rel en k = 1…5:")
    log(cf[cf.k <= 5].pivot(index="perfil", columns="k", values="P_k_rel").round(4).to_string())

    (OUT / "log.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
