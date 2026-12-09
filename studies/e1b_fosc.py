"""
e1b_fosc.py — estudio de F_osc y de la firma estática, punto (2): F_osc frente a F y A(T). Fórmulas: analysis/profiles.py.

Perfiles:
- **identidad de fase** (el de la prueba `test_identidad_sigma_W_factor_de_fase`): destino puntual
  (10, 10), 5 pasos en el destino, viaje de 25 pasos, período T_k = máx(round(Gamma), 26)
  con media 40 y el CV pedido (la variabilidad va en el nido). **Predicción exacta**
  (`renewal_correlation`, con 4·10⁵ períodos) y **medida** (Ĉ de M1 en 300 trayectorias de
  8000 pasos). CV = 0.1 y 0.2.
- **Bases del estudio de detectabilidad** (`analysis/detectability.py`), como referencia de los valores de D′ que
  cita la sesión de literatura: Apis instant e incremental (variante disperso con
  CV = CV_geom, el ciclo del modelo; e incremental también con CV = 0.2), genérica (c) y
  Bombus (a) y (c), con CV = 0.1 y 0.2 (Bombus también 0.24, la abeja 1). Solo **medida**
  (el perfil cambia de viaje a viaje; no hay fórmula cerrada): R = 300 trayectorias fieles
  de 300 ciclos.

Columnas: F y F_osc en Δ = round(T̄) y el máximo de F_osc en T ± 3 (el mínimo del MSD que
usa D′); A(T) = e^{−2π²CV²}; |χ| = |⟨e^{2πiT_k/T̄}⟩| con los períodos realizados; la predicción
armónica (Debye–Waller) con el perfil determinista de las estadías medias; D′ estacionario
esperado desde C(Δ) (mínimo en T ± 3 y meseta [2T, 4T)); y la mediana de D′_i fiel en
ventanas de n = 123 ciclos (R = 400, como el estudio de detectabilidad).

Uso:  python studies/e1b_fosc.py   (≈ 1 min)
Salida: outputs/detectability/profiles/fosc.csv, fosc_log.txt
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis import detectability as de  # noqa: E402
from analysis import profiles as pr  # noqa: E402

OUT = paths.output_dir("detectability", "profiles")
SEED = 2026_09_29
O26 = {"d": 10, "h": 5, "T": 40}


def o26_periods(rng, cv, n):
    k = 1 / cv ** 2
    Lt = 2 * O26["d"] + O26["h"]
    return np.maximum(np.round(rng.gamma(k, O26["T"] / k, n)).astype(int), Lt + 1)


def o26_tracks(rng, cv, R=300, W=8000):
    Lt = 2 * O26["d"] + O26["h"]
    X = np.zeros((W, R, 2), np.int16)
    for i in range(R):
        P = o26_periods(rng, cv, int(1.5 * W / O26["T"]) + 20)
        n = len(P)
        cyc = {"tx": np.full(n, O26["d"]), "ty": np.full(n, O26["d"]), "h": np.full(n, O26["h"]), "r": P - Lt}
        off = int(rng.integers(0, P[0]))
        X[:, i] = de.build_track(cyc, np.zeros(n, int))[off:off + W]
    return X


def row_common(label, origin, cv, periods, p_det):
    per = np.asarray(periods, float)
    return {"perfil": label, "origen": origin, "cv": cv, "cv_realizado": per.std() / per.mean(),
            "T_medio": per.mean(), "A_T": float(np.exp(-2 * np.pi ** 2 * cv ** 2)),
            "chi": float(np.abs(np.mean(np.exp(2j * np.pi * per / per.mean())))),
            "F_osc_armonica": pr.harmonic_fosc(p_det, cv), **{f"tau_{k}": v for k, v in pr.tau_g(p_det).items()}}


def factors(C, C0, Cinf, T):
    F = C / C0
    Fo = (C - Cinf) / (C0 - Cinf)
    return {"F": float(F[T]), "F_osc": float(Fo[T]), "F_osc_max_T3": float(Fo[T - 3:T + 4].max()),
            "D_estacionario": pr.dprime_from_correlation(C, C0, T)}


def dprime_median(rng, variant, cv, base):
    s = de.run_cell(rng, variant, cv, 123, 400, base=base)
    return s.get("D_fiel_mediana", np.nan), s.get("umbral", np.nan), s.get("potencia", np.nan)


def main():
    t = time.time()
    rows = []
    o26_base = de.Base("o26", O26["d"], O26["h"], O26["T"] - 2 * O26["d"] - O26["h"], disperso=False)
    a = pr.trip_profile(O26["d"], O26["h"])
    p_det = pr.cycle_profile(O26["d"], O26["h"], O26["T"] - len(a))
    for ci, cv in enumerate((0.1, 0.2)):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, ci]))
        P = o26_periods(rng, cv, 400_000)
        T = O26["T"]
        ex = pr.renewal_correlation(a, P, np.arange(4 * T + 1))
        X = o26_tracks(rng, cv)
        m = pr.measured_factors(X, T, 4 * T)
        dm, thr, pw = dprime_median(rng, "b", cv, o26_base)
        base = row_common("O26 (d = 10, h = 5, T̄ = 40, variabilidad en el nido)", "exacta", cv, P, p_det)
        rows.append({**base, **factors(ex["C"], ex["C0"], ex["Cinf"], T), "D_fiel_mediana_n123": dm,
                     "umbral_n123": thr, "potencia_n123": pw})
        rows.append({**base, "origen": "medida", **factors(m["C"], m["C0"], m["Cinf"], T)})

    cases = [("apis_instant", "disperso", None), ("apis_incremental", "disperso", None),
             ("apis_incremental", "disperso", 0.2), ("generica", "c", 0.1), ("generica", "c", 0.2),
             ("bombus", "a", 0.1), ("bombus", "a", 0.2), ("bombus", "a", 0.24),
             ("bombus", "c", 0.1), ("bombus", "c", 0.2), ("bombus", "c", 0.24)]
    for j, (bname, variant, cv) in enumerate(cases):
        b = de.BASES[bname]
        if cv is None:
            Tg, sd = de.geometric_cv(b)
            cv = sd / Tg
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, j]))
        sim = de.simulate_cell(rng, variant, cv, 300, 300, base=b)
        T = int(round(de.mean_period(variant, b)))
        m = pr.measured_factors(sim["X_fiel"], T, 4 * T)
        h = int(round(b.h if variant != "disperso" else de._cell_rule(b, 11)[0]))
        r = int(round(b.r if variant != "disperso" else de._cell_rule(b, 11)[1]))
        p_det = pr.cycle_profile(b.d, h, r)
        dm, thr, pw = dprime_median(rng, variant, cv, b)
        rows.append({**row_common(f"{bname} ({variant})", "medida", cv, sim["periods"], p_det),
                     **factors(m["C"], m["C0"], m["Cinf"], T), "D_fiel_mediana_n123": dm,
                     "umbral_n123": thr, "potencia_n123": pw})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fosc.csv", index=False)
    cols = ["perfil", "origen", "cv", "F", "F_osc", "F_osc_max_T3", "A_T", "chi", "F_osc_armonica",
            "D_estacionario", "D_fiel_mediana_n123", "umbral_n123", "potencia_n123", "tau_hwhm_rel", "tau_curv_rel"]
    pd.set_option("display.width", 250)
    txt = (f"E1b (2): F_osc frente a F y A(T)\n\n{df[cols].round(3).to_string(index=False)}\n\n"
           f"{time.time() - t:.0f} s\n")
    (OUT / "fosc_log.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
