# %% [markdown]
# # Figura S4.1 del suplemento del artículo 1: contraste oscilatorio frente al CV
#
# Solo lee `outputs/teoria/fosc_cv.csv` (calculado por el código del modelo).
# Objetivo puntual; un panel por perfil: (a) carga instantánea (`apis_instant`), (b) carga incremental
# (`apis_incremental`), (c) abejorro (`bombus`). Curvas:
#
# - predictor armónico con χ_k gaussiano (`F_osc_armonico`), la ecuación del texto principal;
# - predictor con el módulo |φ_k| de la gamma (`F_osc_gamma`);
# - predictor con la componente en fase Re φ_k de la gamma (`F_osc_gamma_re`);
# - F_osc exacto de un proceso de renovación con estadías gamma del mismo CV, en Δ = round(T̄)
#   (`F_osc_exacto`), y su máximo en T̄ ± 3 (`F_osc_exacto_maxT3`), el que estima Ψ_i;
# - primera aproximación armónica A = e^{−2π²CV²} (`A`), como referencia tenue.
#
# Uso desde la terminal (cualquier carpeta): `python figuras/scripts/figS4_fosc.py`

# %% Parámetros de ajuste manual
ALTO = 5.6                     # alto al 2×, en pulgadas (ancho: estilo.ANCHO_2COL)
MARGENES = dict(left=0.065, right=0.99, bottom=0.36, top=0.90)
ESPACIO = dict(wspace=0.28)
X_MAX = 0.40
Y_LIM = (0, 1.02)
LW = 2.4
LW_TENUE = 1.6
MS = 6                         # marcadores del F_osc exacto
CADA = 5                       # un marcador del exacto cada CADA puntos de la rejilla (paso 0.005 en CV)
Y_LEYENDA = -0.26              # anclaje vertical de la leyenda común, en fracción del eje central
PANELES = [("apis_instant", "instantaneous loading"),
           ("apis_incremental", "incremental loading"),
           ("bombus", "bumblebee profile")]

# %% Importación y lectura de datos
import pandas as pd
import matplotlib.pyplot as plt

import estilo

RUTA_FOSC = estilo.OUTPUTS / "teoria" / "fosc_cv.csv"
fosc = pd.read_csv(RUTA_FOSC)
fosc = fosc[fosc.objetivo == "puntual"].sort_values(["perfil", "cv"])

CURVAS = [
    ("F_osc_armonico", dict(color="#000000", ls="-", lw=LW), r"harmonic predictor, Gaussian $\chi_k$"),
    ("F_osc_gamma", dict(color="#E69F00", ls="--", lw=LW), r"modulus $|\varphi_k|$ (gamma)"),
    ("F_osc_gamma_re", dict(color="#0072B2", ls=":", lw=LW), r"in-phase $\mathrm{Re}\,\varphi_k$ (gamma)"),
]

# %% Figura
fig = plt.figure(figsize=(estilo.ANCHO_2COL, ALTO))
ejes = fig.subplots(1, 3, sharey=True)
fig.subplots_adjust(**MARGENES, **ESPACIO)
for ax, (perfil, titulo) in zip(ejes, PANELES):
    d = fosc[fosc.perfil == perfil]
    assert len(d) > 0, perfil
    ax.plot(d.cv, d.A, color=estilo.GRIS, lw=LW_TENUE, ls="-", label=r"first-harmonic approximation $A$")
    for col, fmt, nombre in CURVAS:
        ax.plot(d.cv, d[col], label=nombre, **fmt)
    ex = d.dropna(subset=["F_osc_exacto"])
    ax.plot(ex.cv, ex.F_osc_exacto, color="#D55E00", ls="none", marker="o", ms=MS, markevery=CADA,
            label=r"exact, $\Delta=\bar T$")
    ax.plot(ex.cv, ex.F_osc_exacto_maxT3, color="#D55E00", ls="-", lw=LW_TENUE,
            label=r"exact, maximum within $\bar T\pm3$")
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(*Y_LIM)
    ax.set_xlabel(r"CV of the cycle duration")
    ax.set_title(titulo, fontsize=plt.rcParams["axes.labelsize"])
ejes[0].set_ylabel(r"oscillatory contrast $F_\mathrm{osc}$")
y_rotulo = None
for ax, letra in zip(ejes, "abc"):
    estilo.rotulo(ax, letra)
mano, texto = ejes[0].get_legend_handles_labels()
ejes[1].legend(mano, texto, loc="upper center", bbox_to_anchor=(0.5, Y_LEYENDA), ncol=3,
               handlelength=2.2, columnspacing=1.2)

# %% Guardar
if __name__ == "__main__":
    for ruta in estilo.guardar(fig, "figS4_fosc"):
        print(ruta)
