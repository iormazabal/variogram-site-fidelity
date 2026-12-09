"""
Contraste con la función característica empírica del período (Klein et al. 2019; docs/EMPIRICO_KLEIN_CV.md
§3.5). Predicción adicional, pedida por el chat del artículo 1 después de EMPIRICO_KLEIN_CV (commit 514e5f7);
no cambia las reglas fijadas. Motivo: el F_osc armónico del informe usa χ_k gaussiano, e^{−2π²k²CV²},
válido solo con CV ≲ 0.15 (S1.23); con CV ≈ 0.56 el χ₁ de una gamma es ≈ 0.08 (S1.8).

Por abeja (C2 y B, n − D ≥ 15; mismos intervalos que CV_w: días con ≥ 2 intervalos):
- u_dk = T_dk / T̄_d (período normalizado por la media de su día) y χ̂_k = |(1/n) Σ e^{2πi k u_dk}|,
  k = 1…L/2 (los armónicos de `profiles.harmonic_fosc` con el perfil de L = 120 pasos);
- F_osc = Σ_k P_k χ_|k| / Σ_k P_k con los pesos P_k = |c_k|² del perfil agrupado de Stentiford
  (paso 2; supuesto, Klein no tiene posiciones), con χ̂ empírico, gaussiano y gamma del mismo CV_w
  (gamma de media 1: χ_k = (1 + 4π²k²CV⁴)^{−1/(2CV²)});
- piso de n chico: 1/√n (E|χ̂| con fases uniformes ≈ √(π/4n)) y nulo directo: χ̂_k con u ~ U[0, 1) y el
  mismo n, N_NULO repeticiones; fracción de abejas con χ̂₁ > q95 del nulo.
Umbral q95 del nulo de D′ del perfil agrupado (outputs/empirico/paso2/mapa.csv; el que usa la frontera
armónica), interpolado en CV a la mediana de CV_w, y n de cruce con la mediana de F_osc empírico.

Semillas: SeedSequence([20261010, 2, i_variante, i_abeja]).
Uso: python -m studies.empirico_klein_chi     (≈ 1 min)
Salida: outputs/empirico/klein/{chi_por_abeja.csv, chi_k.csv, chi_resumen.csv, chi_umbrales.csv, chi_log.txt}
"""

import sys

import numpy as np
import pandas as pd

import paths
from analysis import detectability as de
from analysis import profiles as pr
from studies.empirico_klein_cv import NMIN_BASE, PERFIL, SEED, cv_dentro
from studies.empirico_klein_inventario import banderas_viaje, intervalos, leer

VARIANTES = ("C2", "B")
N_NULO = 2000
NS = (8, 16, 32, 64, 123, 250, 500)


# --------------------------------------------------------------------------- funciones

def pesos(p):
    """|k| y P_k del perfil (mismo cálculo que profiles.harmonic_fosc)."""
    q = np.asarray(p, float) - np.mean(p, axis=0)
    P = (np.abs(np.fft.fft(q, axis=0)) ** 2).sum(axis=1)
    k = np.abs(np.fft.fftfreq(len(q), 1 / len(q))).astype(int)
    return k, P


def fosc_chi(k, P, chi):
    """F_osc = Σ P_k χ_|k| / Σ P_k; `chi[j]` es χ_j para j = 0…max|k| (χ_0 = 1)."""
    return float(np.sum(P * np.asarray(chi)[k]) / np.sum(P))


def chi_compleja(u, K):
    """(1/n) Σ e^{2πi k u}, k = 0…K (complejo)."""
    kk = np.arange(K + 1)[:, None]
    return np.exp(2j * np.pi * kk * np.asarray(u, float)[None, :]).mean(axis=1)


def chi_empirica(u, K):
    """χ̂_k = |(1/n) Σ e^{2πi k u}|, k = 0…K."""
    return np.abs(chi_compleja(u, K))


def chi_corregida(chi_hat, n):
    """|χ| sin el sesgo de n chico: E|χ̂|² = |χ|² + (1 − |χ|²)/n → |χ|² = (n|χ̂|² − 1)/(n − 1), con piso 0."""
    return np.sqrt(np.clip((n * chi_hat ** 2 - 1) / (n - 1), 0, None))


def chi_gauss(cv, K):
    return np.exp(-2 * np.pi ** 2 * np.arange(K + 1) ** 2 * cv ** 2)


def chi_gamma(cv, K, re=False):
    """|E e^{2πi k u}| (o su parte real, en fase a Δ = T̄) con u ~ gamma de media 1 y CV dado:
    E e^{2πi k u} = (1 − 2πi k CV²)^{−1/CV²}."""
    z = (1 - 2j * np.pi * np.arange(K + 1) * cv ** 2) ** (-1 / cv ** 2)
    return z.real if re else np.abs(z)


def chi_nulo(rng, n, K, reps):
    """χ̂_k (k = 0…K) con u ~ U[0, 1): (reps, K + 1)."""
    u = rng.random((reps, n))
    return np.stack([np.abs(np.exp(2j * np.pi * k * u).mean(axis=1)) for k in range(K + 1)], axis=1)


def periodos_normalizados(T, dia):
    x = pd.DataFrame({"T": np.asarray(T, float), "dia": np.asarray(dia)})
    x = x[x.groupby("dia").T.transform("size") >= 2]
    return (x["T"] / x.groupby("dia")["T"].transform("mean")).to_numpy()


# --------------------------------------------------------------------------- principal

def main():
    out = paths.output_dir("empirico", "klein")
    p2 = paths.output_dir("empirico", "paso2")
    L = [f"Klein 2019, contraste con la función característica empírica; Python {sys.version.split()[0]}, "
         f"NumPy {np.__version__}, pandas {pd.__version__}; N_NULO = {N_NULO}"]
    log = L.append

    ent = pd.read_csv(p2 / "entradas.csv").set_index("perfil").loc[PERFIL]
    perfil = pr.base_profile(de.Base(PERFIL, int(ent.d), float(ent.h), float(ent.r), disperso=False))
    k, P = pesos(perfil)
    K = int(k.max())
    assert abs(fosc_chi(k, P, chi_gauss(0.3, K)) - pr.harmonic_fosc(perfil, 0.3)) < 1e-12
    log(f"perfil {PERFIL} (d = {int(ent.d)}, h = {ent.h:g}, r = {ent.r:g}; L = {len(perfil)}, k = 1…{K}); "
        f"fracción de Σ P_k en |k| = 1, 2, 3: " + ", ".join(f"{P[k == j].sum() / P.sum():.3f}" for j in (1, 2, 3)))

    d = banderas_viaje(leer())
    iv = intervalos(d)
    rep = d.groupby("ID").colony.nunique()
    rep = rep[rep > 1].index
    iv = iv[~iv.bee.str.rsplit("_c", n=1).str[0].isin(rep)].sort_values(["bee", "k"]).reset_index(drop=True)
    ref = pd.read_csv(out / "cv_por_abeja.csv")

    filas, largas = [], []
    for iv_i, v in enumerate(VARIANTES):
        bees = sorted(ref[(ref.variante == v) & (ref.n_menos_D >= NMIN_BASE)].bee)
        for ib, b in enumerate(bees):
            g = iv[(iv.bee == b) & iv[v]]
            r = cv_dentro(g.T_min, g.day)
            u = periodos_normalizados(g.T_min, g.day)
            n = len(u)
            assert n == r["n"] and n - r["D"] >= NMIN_BASE
            cz = chi_compleja(u, K)
            ce, cg, cm = np.abs(cz), chi_gauss(r["cv_w"], K), chi_gamma(r["cv_w"], K)
            cc = chi_corregida(ce, n)
            cc[0] = 1.0
            nu = chi_nulo(np.random.default_rng(np.random.SeedSequence([SEED, 2, iv_i, ib])), n, K, N_NULO)
            nu[:, 0] = 1.0
            f_nulo = (nu[:, k] * P).sum(axis=1) / P.sum()
            q95 = np.quantile(nu[:, 1], 0.95)
            filas.append(dict(
                bee=b, colony=int(g.colony.iloc[0]), variante=v, n=n, D=r["D"], cv_w=r["cv_w"],
                cv_u=u.std(ddof=1) / u.mean(),
                chi1_emp=ce[1], chi1_gauss=cg[1], chi1_gamma=cm[1], chi2_emp=ce[2], chi3_emp=ce[3],
                piso_1_raiz_n=1 / np.sqrt(n), chi1_nulo_mediana=np.median(nu[:, 1]), chi1_nulo_q95=q95,
                chi1_sobre_nulo=bool(ce[1] > q95),
                F_osc_emp=fosc_chi(k, P, ce), F_osc_gauss=fosc_chi(k, P, cg), F_osc_gamma=fosc_chi(k, P, cm),
                chi1_emp_re=cz[1].real, chi1_gamma_re=chi_gamma(r["cv_w"], K, re=True)[1], chi1_emp_corr=cc[1],
                F_osc_emp_corr=fosc_chi(k, P, cc), F_osc_emp_re=fosc_chi(k, P, cz.real),
                F_osc_gamma_re=fosc_chi(k, P, chi_gamma(r["cv_w"], K, re=True)),
                F_osc_nulo_mediana=np.median(f_nulo), F_osc_nulo_q95=np.quantile(f_nulo, 0.95)))
            largas.append(pd.DataFrame(dict(bee=b, variante=v, k=np.arange(1, K + 1), chi_emp=ce[1:],
                                            chi_gauss=cg[1:], chi_gamma=cm[1:])))
    ab = pd.DataFrame(filas)
    ab["F_osc_emp_sobre_nulo"] = ab.F_osc_emp > ab.F_osc_nulo_q95
    ab.to_csv(out / "chi_por_abeja.csv", index=False)
    pd.concat(largas).to_csv(out / "chi_k.csv", index=False)

    def q3(s):
        return s.quantile(0.5), s.quantile(0.25), s.quantile(0.75)

    res = []
    for v, x in ab.groupby("variante", sort=False):
        f = dict(variante=v, abejas=len(x), cv_w_mediana=x.cv_w.median(), n_mediana=x.n.median())
        for c in ("F_osc_emp", "F_osc_gauss", "F_osc_gamma", "F_osc_nulo_mediana", "F_osc_emp_corr", "F_osc_emp_re",
                  "F_osc_gamma_re", "chi1_emp", "chi1_gauss", "chi1_gamma", "piso_1_raiz_n", "chi1_nulo_mediana",
                  "chi1_nulo_q95", "chi1_emp_corr", "chi1_emp_re", "chi1_gamma_re"):
            f[f"{c}_p50"], f[f"{c}_p25"], f[f"{c}_p75"] = q3(x[c])
        cvm = x.cv_w.median()
        f["F_osc_gauss_en_cv_mediana"] = pr.harmonic_fosc(perfil, cvm)
        f["F_osc_gamma_en_cv_mediana"] = fosc_chi(k, P, chi_gamma(cvm, K))
        f["frac_chi1_sobre_nulo"] = x.chi1_sobre_nulo.mean()
        f["frac_F_osc_sobre_nulo"] = x.F_osc_emp_sobre_nulo.mean()
        res.append(f)
    res = pd.DataFrame(res)
    res.to_csv(out / "chi_resumen.csv", index=False)

    log("\n[F_osc por abeja, n − D ≥ %d] mediana [p25, p75]:" % NMIN_BASE)
    for r in res.itertuples():
        log(f"  {r.variante:2s} ({r.abejas} abejas; CV_w mediana {r.cv_w_mediana:.3f}, n mediana {r.n_mediana:.0f})")
        for c, nom in (("F_osc_emp", "empírico"), ("F_osc_gauss", "gaussiano"), ("F_osc_gamma", "gamma"),
                       ("F_osc_nulo_mediana", "nulo (fases U, mediana)"), ("F_osc_emp_corr", "empírico, corregido por n"),
                       ("F_osc_emp_re", "empírico, Re χ̂ (Δ = T̄)"), ("F_osc_gamma_re", "gamma, Re χ (Δ = T̄)")):
            log(f"     F_osc {nom:26s} {getattr(r, c + '_p50'):.4f} [{getattr(r, c + '_p25'):.4f}, "
                f"{getattr(r, c + '_p75'):.4f}]")
        log(f"     con la mediana de CV_w: gaussiano {r.F_osc_gauss_en_cv_mediana:.4f}, gamma {r.F_osc_gamma_en_cv_mediana:.4f}")
        for c, nom in (("chi1_emp", "χ̂₁ empírico"), ("chi1_gauss", "χ₁ gaussiano"), ("chi1_gamma", "χ₁ gamma"),
                       ("piso_1_raiz_n", "piso 1/√n"), ("chi1_nulo_mediana", "χ̂₁ nulo, mediana"),
                       ("chi1_nulo_q95", "χ̂₁ nulo, q95"), ("chi1_emp_corr", "χ̂₁ corregido por n"),
                       ("chi1_emp_re", "Re χ̂₁ empírico"), ("chi1_gamma_re", "Re χ₁ gamma")):
            log(f"     {nom:26s} {getattr(r, c + '_p50'):.4f} [{getattr(r, c + '_p25'):.4f}, {getattr(r, c + '_p75'):.4f}]")
        log(f"     fracción de abejas con χ̂₁ > q95 del nulo: {r.frac_chi1_sobre_nulo:.3f}; con F_osc empírico > "
            f"q95 del F_osc nulo: {r.frac_F_osc_sobre_nulo:.3f}")

    # Umbral q95 del nulo de D′ (paso 2) y n de cruce
    mp = pd.read_csv(p2 / "mapa.csv")
    mp = mp[mp.perfil == PERFIL]
    fr = pd.read_csv(p2 / "fronteras.csv").set_index(["perfil", "n"])
    um = []
    for n in NS:
        h = mp[mp.n == n].sort_values("cv")
        f = dict(n=n, umbral_min_cv=h.umbral.min(), umbral_max_cv=h.umbral.max())
        for r in res.itertuples():
            f[f"umbral_{r.variante}"] = float(np.interp(r.cv_w_mediana, h.cv, h.umbral))
            for c in ("F_osc_emp", "F_osc_emp_corr", "F_osc_gamma"):
                f[f"{c}_{r.variante}"] = getattr(r, c + "_p50")
                f[f"supera_{c}_{r.variante}"] = bool(getattr(r, c + "_p50") > f[f"umbral_{r.variante}"])
            # D′ simulado en el estudio de detectabilidad con estadías gamma (cv_igual), en la celda de CV de la rejilla más cercana
            cel = h.iloc[(h.cv - r.cv_w_mediana).abs().argmin()]
            f[f"cv_rejilla_{r.variante}"], f[f"D_mediana_{r.variante}"], f[f"potencia_{r.variante}"] = \
                cel.cv, cel.D_mediana, cel.potencia
        um.append(f)
    um = pd.DataFrame(um)
    um.to_csv(out / "chi_umbrales.csv", index=False)
    log("\n[umbral q95 del nulo de D′, perfil agrupado de Stentiford (paso2/mapa.csv), interpolado en CV a la "
        "mediana de CV_w de cada variante (rejilla 0.50, 0.60 para C2; 0.60 = borde para B)]")
    log(um.round(4).to_string(index=False))
    for r in res.itertuples():
        for c in ("F_osc_emp", "F_osc_emp_corr", "F_osc_gamma"):
            s = um[um[f"supera_{c}_{r.variante}"]]
            log(f"  {r.variante}: n de cruce (mediana de {c} > umbral): "
                + (f"{int(s.n.iloc[0])}" if len(s) else "ninguno en n ≤ 500"))
    c500 = fr.loc[(PERFIL, 500)]
    log(f"  fronteras.csv, {PERFIL}, n = 500: CV* E1 {c500.cv_star:.4f}, CV* armónico {c500.cv_star_armonico:.4f}")

    (out / "chi_log.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
