"""
Potencia de la firma estática (Φ_i y R₁,i) con registros cortos (pedido del chat del artículo 1,
2026-10-17). Cálculo **sintético**, sin corridas del modelo: proceso de renovación del estudio de detectabilidad
(`analysis/detectability.py`, variante "cv_igual" del estudio de F_osc y de la firma estática) con **cuatro destinos simétricos**
(destino puntual (d, d) rotado a los cuatro cuadrantes).

Mismo diseño que `outputs/detectability/profiles/firmas.csv` (`studies/e1b_frontera.py --firmas`):
- forrajera fiel: todos los viajes al mismo destino; nulo pareado: los mismos ciclos (mismas
  duraciones) con destino al azar entre los cuatro en cada viaje (equivalente a `C-a`; coincide con
  el nulo de individuo intercambiable con reparto w uniforme);
- Φ_i y R₁,i con las posiciones fuera del nido (ρ > 2, euclidiana; `static_signature`);
- ventana W = round(n·T̄) con desfase uniforme en el primer ciclo;
- umbral = cuantil 95 % del nulo; potencia = fracción de fieles por encima.

Perfiles (columnas d, h, r de `outputs/empirico/paso2/entradas.csv`, T̄ = 120, salvo Bombus 126):
- `stentiford_agrupado` (abeja melífera con alimentador), CV 0.30; y con CV 0.56 (forrajeo libre, Klein);
- `votier_q0.75` (alcatraz), CV 0.35;
- `woodgate_bombus` (abejorro), CV 0.24.
n ∈ {4, 8, 16, 32} ciclos (tabla principal) más n ∈ {2, 3, 5, 6} para ubicar el n mínimo con
potencia ≥ 0.8 si hiciera falta. R = 2000 réplicas pareadas por celda (firmas.csv usó 400).

Semillas: SeedSequence([2026_10_17, i_celda, n]).
Uso:  python -m studies.firma_estatica_n_corto   (≈ 1 min)
Salida: outputs/empirico/firma_n_corto/{potencia.csv, log.txt}
"""

import time

import numpy as np
import pandas as pd

import paths
from analysis import detectability as de
from analysis.fidelity import static_signature

OUT = paths.output_dir("empirico", "firma_n_corto")
ENTRADAS = paths.output_dir("empirico", "paso2", mkdir=False) / "entradas.csv"
SEED = 2026_10_17
VARIANT = "cv_igual"
R = 2000
NS = (4, 8, 16, 32)
NS_FINO = (2, 3, 5, 6)
LEVEL = 0.8
CELDAS = (("abeja melífera con alimentador (Stentiford)", "stentiford_agrupado", 0.30),
          ("abeja melífera, forrajeo libre (Klein)", "stentiford_agrupado", 0.56),
          ("alcatraz (Votier)", "votier_q0.75", 0.35),
          ("abejorro (Woodgate)", "woodgate_bombus", 0.24))


def bases():
    e = pd.read_csv(ENTRADAS).set_index("perfil")
    return {p: de.Base(p, int(e.loc[p, "d"]), float(e.loc[p, "h"]), float(e.loc[p, "r"]), disperso=False)
            for p in {c[1] for c in CELDAS}}


def cell(i, label, base, cv, n):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, i, n]))
    sim = de.simulate_cell(rng, VARIANT, cv, n, R, base=base)
    per = sim["periods"]
    row = {"perfil_campo": label, "perfil": base.name, "d": base.d, "h": base.h, "r": base.r, "cv": cv, "n": n,
           "R": R, "T_medio": float(per.mean()), "cv_realizado": float(per.std() / per.mean()), "W": sim["W"]}
    sf, sn = static_signature(sim["X_fiel"]), static_signature(sim["X_nulo"])
    for k in ("Phi", "R1"):
        f, z = sf[k], sn[k]
        p = de.power(f, z)
        row.update({f"potencia_{k}": p["potencia"], f"umbral_{k}": p["umbral"],
                    f"{k}_fiel_mediana": float(np.nanmedian(f)), f"{k}_fiel_q05": float(np.nanquantile(f, 0.05)),
                    f"{k}_nulo_mediana": float(np.nanmedian(z)), f"nan_{k}": int(np.isnan(f).sum() + np.isnan(z).sum())})
    return row


def n_min(g, col):
    """Menor n de la rejilla desde el cual la potencia es ≥ LEVEL en todo el resto."""
    g = g.sort_values("n")
    ok = (g[col] >= LEVEL).to_numpy()
    hit = [k for k in range(len(ok)) if ok[k:].all()]
    return int(g.n.iloc[hit[0]]) if hit else np.nan


def main():
    t = time.time()
    B = bases()
    rows = [cell(i, lab, B[p], cv, n) for i, (lab, p, cv) in enumerate(CELDAS) for n in sorted(NS + NS_FINO)]
    df = pd.DataFrame(rows)
    df["rejilla_principal"] = df.n.isin(NS)
    df.to_csv(OUT / "potencia.csv", index=False)
    lines = [f"Firma estática con registros cortos (sintético, cuatro destinos simétricos), {VARIANT}, R = {R}, "
             f"ρ > 2, nulo de destino al azar (C-a pareado), q95; {time.time() - t:.0f} s", ""]
    cols = ["perfil_campo", "cv", "n", "cv_realizado", "potencia_Phi", "umbral_Phi", "Phi_fiel_mediana",
            "Phi_fiel_q05", "Phi_nulo_mediana", "potencia_R1", "umbral_R1", "R1_fiel_mediana", "R1_nulo_mediana"]
    lines.append(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    lines += ["", f"n mínimo (rejilla {sorted(NS + NS_FINO)}) con potencia ≥ {LEVEL}:"]
    for (lab, cv), g in df.groupby(["perfil_campo", "cv"], sort=False):
        lines.append(f"  {lab}, CV {cv}: Φ {n_min(g, 'potencia_Phi')}, R₁ {n_min(g, 'potencia_R1')}")
    txt = "\n".join(lines) + "\n"
    (OUT / "log.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
