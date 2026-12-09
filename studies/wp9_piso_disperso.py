"""
wp9_piso_disperso.py — tarea 0(a) previa al piloto v2.1: de dónde sale la diferencia de ≈ 0.05 entre la
predicción armónica con destino puntual y el F_osc con destino disperso (Guía v1.8 §16.1,
§17.2 y S1.23: "la separación entre el piso y la variación del perfil queda pendiente").

Perfiles de Apis del modelo (`analysis.detectability`, bases APIS_INSTANT y APIS_INCREMENTAL;
`Rinf-I1`, reglas nuevas): celda uniforme de {6..13}², c = Chebyshev de la celda, período
2c + 6 (instant) y 4c + 32 (incremental). Toda la variabilidad del ciclo es geométrica.

Cadena de predicciones de F_osc en Δ = T (y su máximo en T ± 3, que es lo que ve D′):
1. A(T) = e^{−2π²CV²} (primer armónico).
2. Predicción armónica con destino puntual, c = 11 (la de la Guía: 0.690 y 0.779).
3. **Predicción armónica promediada sobre la distribución de distancias de R1**,
   P(c = 6 + u) = (2u + 1)/64: media simple de F_osc,arm(perfil de c) y versión ponderada por
   la potencia oscilante de cada perfil (cociente de sumas). Mide la **variación del perfil
   entre viajes** (forma y duración con c) dentro del modelo armónico.
4. **Exacta, diagonal**: destino (c, c) con la misma distribución de c (mismas duraciones y
   perfiles radiales que R1, sin la dispersión angular); `profiles.iid_destination_correlation`.
   Mide la variación del perfil entre viajes de forma exacta (incluye el acoplamiento
   duración–perfil y el desajuste radial entre viajes con c distinto).
5. **Exacta, dispersa** (R1): debe reproducir el F_osc medido del estudio de F_osc y de la firma estática (0.644 y 0.728).
   4 → 5 es el **piso espacial** (angular) de la celda sorteada.
6. Forma cerrada del piso angular: si la dispersión angular multiplica por κ = |⟨e^{iδ}⟩|² la
   correlación entre viajes distintos y la media de la posición al cuadrado, y deja C(0),
   F_osc,5 ≈ F_osc,4 · κ(1 − F∞)/(1 − κF∞), con F∞ = C(∞)/C(0) de (4). La componente constante
   del perfil amplifica el piso: el factor es menor que κ.

Uso:  python studies/wp9_piso_disperso.py   (unos segundos)
Salida: outputs/model_checks/floor_and_peak/piso_disperso.csv, piso_disperso_log.txt
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis import detectability as de  # noqa: E402
from analysis import profiles as pr  # noqa: E402

OUT = paths.output_dir("model_checks", "floor_and_peak")
MEDIDO_E1B = {"apis_instant": 0.644, "apis_incremental": 0.728}     # fosc.csv (estudio de F_osc y de la firma estática, Δ = T)


def harmonic_parts(p, cv):
    """(Σ_k P_k χ_k, Σ_k P_k), por paso del ciclo, del perfil p (como `harmonic_fosc`)."""
    q = np.asarray(p, float) - np.mean(p, axis=0)
    P = (np.abs(np.fft.fft(q, axis=0)) ** 2).sum(axis=1) / len(q)
    k = np.fft.fftfreq(len(q), 1 / len(q))
    return float(np.sum(P * np.exp(-2 * np.pi ** 2 * k ** 2 * cv ** 2))), float(P.sum())


def kappa_cells():
    """κ = |⟨e^{iδ}⟩|², δ = ángulo de la celda respecto de la diagonal, celda uniforme."""
    ang = np.arctan2(de.PATCH0[:, 1], de.PATCH0[:, 0]) - np.pi / 4
    return float(np.abs(np.mean(np.exp(1j * ang))) ** 2)


def main():
    rows, lines = [], []
    kap = kappa_cells()
    cs = np.arange(6, 14)
    Pc = (2 * (cs - 6) + 1) / 64
    for b in (de.APIS_INSTANT, de.APIS_INCREMENTAL):
        Tg, sd = de.geometric_cv(b)
        cv, T = sd / Tg, int(round(Tg))
        h11, r11 = (int(round(v)) for v in de._cell_rule(b, 11))
        punto = pr.harmonic_fosc(pr.cycle_profile(11, h11, r11), cv)
        Fh, num, den = [], 0.0, 0.0
        for c, p in zip(cs, Pc):
            h, r = (int(round(v)) for v in de._cell_rule(b, c))
            prof = pr.cycle_profile(int(c), h, r)
            Fh.append(pr.harmonic_fosc(prof, cv))
            n_, d_ = harmonic_parts(prof, cv)
            num, den = num + p * n_, den + p * d_
        Fh = np.array(Fh)
        ex = {}
        for name, diag in (("diagonal", True), ("dispersa", False)):
            prof, per, pi, _ = pr.dispersed_cells(b, diagonal=diag)
            r = pr.iid_destination_correlation(prof, per, pi, np.arange(0, 4 * T + 1))
            win = r["F_osc"][T - 3:T + 4]
            ex[name] = {"F_osc_T": float(r["F_osc"][T]), "F_osc_max_T3": float(win.max()),
                        "lag_max": int(T - 3 + np.argmax(win)), "F_T": float(r["F"][T]),
                        "Finf": r["Cinf"] / r["C0"], "D_est": pr.dprime_from_correlation(r["C"], r["C0"], T)}
        g = ex["diagonal"]
        factor = kap * (1 - g["Finf"]) / (1 - kap * g["Finf"])
        row = {"modo": b.name, "T_medio": Tg, "CV": cv, "T_lag": T, "A_T": float(np.exp(-2 * np.pi ** 2 * cv ** 2)),
               "armonica_puntual_c11": punto, "armonica_prom_c_media": float(Pc @ Fh),
               "armonica_prom_c_ponderada": num / den, "armonica_c_min": float(Fh.min()),
               "armonica_c_max": float(Fh.max())}
        for name in ex:
            row.update({f"exacta_{name}_{k}": v for k, v in ex[name].items()})
        row.update({"kappa": kap, "factor_piso_cerrado": factor,
                    "dispersa_pred_cerrada_T": g["F_osc_T"] * factor,
                    "dispersa_pred_cerrada_max_T3": g["F_osc_max_T3"] * factor,
                    "medido_E1b": MEDIDO_E1B[b.name]})
        rows.append(row)
        d, s = ex["diagonal"], ex["dispersa"]
        lines += [
            f"{b.name}: T̄ = {Tg:.2f}, CV = {cv:.4f}, Δ = T = {T}",
            f"  A(T)                                  {row['A_T']:.4f}",
            f"  armónica, destino puntual c = 11      {punto:.4f}",
            f"  armónica promediada sobre P(c)        {row['armonica_prom_c_media']:.4f} (media), "
            f"{row['armonica_prom_c_ponderada']:.4f} (ponderada); por c: {Fh.round(3).tolist()}",
            f"  exacta diagonal (sin dispersión ang.) {d['F_osc_T']:.4f} en T; máx. T±3 {d['F_osc_max_T3']:.4f} (lag {d['lag_max']}); D′ est. {d['D_est']:.4f}",
            f"  exacta dispersa (R1)                  {s['F_osc_T']:.4f} en T; máx. T±3 {s['F_osc_max_T3']:.4f} (lag {s['lag_max']}); D′ est. {s['D_est']:.4f}; medido E1b {MEDIDO_E1B[b.name]}",
            f"  piso angular, forma cerrada: κ = {kap:.4f}, F∞(diag) = {d['Finf']:.4f}, factor {factor:.4f} → "
            f"{d['F_osc_T'] * factor:.4f} en T (exacta {s['F_osc_T']:.4f}), {d['F_osc_max_T3'] * factor:.4f} en el máx. ({s['F_osc_max_T3']:.4f})",
            f"  reparto de puntual − dispersa = {punto - s['F_osc_T']:+.4f} en T: variación del perfil (puntual − diagonal) "
            f"{punto - d['F_osc_T']:+.4f}; piso angular (diagonal − dispersa) {d['F_osc_T'] - s['F_osc_T']:+.4f}",
            f"  ídem con el máximo en T ± 3 (lo que ve D′): variación del perfil {punto - d['F_osc_max_T3']:+.4f}; "
            f"piso {d['F_osc_max_T3'] - s['F_osc_max_T3']:+.4f}", ""]
    pd.DataFrame(rows).to_csv(OUT / "piso_disperso.csv", index=False)
    txt = "Tarea 0(a) de WP9: piso del destino disperso\n\n" + "\n".join(lines)
    (OUT / "piso_disperso_log.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
