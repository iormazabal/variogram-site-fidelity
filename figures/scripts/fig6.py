# %% [markdown]
# # Figura 6 del artículo 1: plano de detectabilidad de Ψ_i con datos publicados
#
# Solo lee `outputs/empirico/`; no recalcula nada.
#
# - Fronteras por perfil (`paso2/fronteras.csv`): E1, potencia 0.8 (`cv_star`, continua) y predictor
#   armónico, F_osc = umbral q95 (`cv_star_armonico`, discontinua). Calculadas en n = 8…500.
# - Abejas de Stentiford en el alimentador (`paso2/entradas.csv`, conjunto stentiford, sin el agrupado).
# - Abejas de Klein en la entrada de la colmena (`klein/detectabilidad_por_abeja.csv`: `cv_w`,
#   `serie_max`; criterio de inclusión n − D ≥ 15).
# - Abeja 1 de Woodgate (`paso2/entradas.csv`: CV 0.24, n = 123; rango de CV a mano, ver abajo).
# - n para ±0.05 en Ψ_i sin nulo (`paso2/necesario_stentiford.csv`, stentiford_agrupado): solo se imprime,
#   para trazabilidad (la línea horizontal se quitó el 2026-10-11).
# - Reproductores de Votier (`paso2/votier_reproductores.csv`): 30 aves; todas en su CV real.
#   Fronteras de Votier: perfil votier_q0.75 de `fronteras.csv`.
#
# Uso desde la terminal (cualquier carpeta): `python figuras/scripts/fig6.py`

# %% Parámetros de ajuste manual
ALTO = 6.5                     # alto de la figura al 2×, en pulgadas (ancho: estilo.ANCHO_2COL)
MARGENES = dict(left=0.08, right=0.985, bottom=0.12, top=0.975)
X_MAX = 1.5                    # eje x: CV de 0 a X_MAX (incluye las 30 aves de Votier; máximo 1.32)
MARCAS_X = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
Y_LIM = (2, 1000)

LW_FRONTERA = 2.4
MS_FEEDER = 11
MS_KLEIN = 6.5
MEW_KLEIN = 1.1                # borde de los círculos huecos de la entrada de la colmena
MEW_FEEDER = 0.6               # borde oscuro fino del alimentador
MS_WOOD = 11
MS_VOTIER = 10
MEW = 0.9
JITTER_KLEIN = 0.06            # jitter multiplicativo en n (serie entera) para Klein, ±6 %

LEYENDA = dict(loc="upper right", bbox_to_anchor=(1.0, 0.79), handlelength=2.6, labelspacing=0.45)
POS_DETECTABLE = (0.012, 780)   # "← detectable region: lower CV or more cycles" (CV, n): arriba a la izquierda,
                                # sobre los extremos de las fronteras (n = 500) y sus rótulos de perfil
POS_PERFIL_ABEJORRO = (0.185, 380)      # rótulo de las fronteras del abejorro (CV, n), a la derecha de su extremo
POS_PERFIL_MELIFERA = (0.405, 380)      # rótulo de las fronteras de abeja melífera y alcatraz (CV, n)
SEMILLA_JITTER = 20261010

# %% Importación y lectura de datos
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

import estilo
from estilo import CAMPO

EMP = estilo.OUTPUTS / "empirico"
P2 = EMP / "paso2"
# Rango de CV de la abeja 1 de Woodgate: constante WOOD["cv_rango"] de
# del script de detectabilidad empírica (no está en outputs/; `entradas.csv` solo trae 0.24)
WOOD_CV_RANGO = (0.20, 0.33)

fronteras = pd.read_csv(P2 / "fronteras.csv")
entradas = pd.read_csv(P2 / "entradas.csv")
necesario = pd.read_csv(P2 / "necesario_stentiford.csv")
klein = pd.read_csv(EMP / "klein" / "detectabilidad_por_abeja.csv")
RUTA_VOTIER = P2 / "votier_reproductores.csv"
votier = pd.read_csv(RUTA_VOTIER)

PERFIL = {"stentiford_agrupado": "feeder", "votier_q0.75": "gannet", "woodgate_bombus": "bumblebee"}
rng = np.random.default_rng(SEMILLA_JITTER)

# Comprobaciones de las cifras del texto
fr = fronteras.set_index(["perfil", "n"])
print("CV*(8):  feeder {:.3f}, gannet {:.3f}, bumblebee {:.3f} ({})".format(
    fr.loc[("stentiford_agrupado", 8), "cv_star"], fr.loc[("votier_q0.75", 8), "cv_star"],
    fr.loc[("woodgate_bombus", 8), "cv_star"], fr.loc[("woodgate_bombus", 8), "censura"]))
print("CV*(123): feeder {:.3f}, gannet {:.3f}, bumblebee {:.3f}; CV*(500) feeder {:.3f}".format(
    fr.loc[("stentiford_agrupado", 123), "cv_star"], fr.loc[("votier_q0.75", 123), "cv_star"],
    fr.loc[("woodgate_bombus", 123), "cv_star"], fr.loc[("stentiford_agrupado", 500), "cv_star"]))
print(f"Klein: {len(klein)} abejas; detectables (E1) {(klein.lado_E1 != 'no detectable').sum()}; "
      f"mediana CV_w {klein.cv_w.median():.3f}, serie {klein.serie_max.median():g}; "
      f"todas n − D ≥ 15: {(klein.n_menos_D >= 15).all()}")


def log_entero(ax, marcas):
    ax.yaxis.set_major_locator(FixedLocator(marcas))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{m:g}" for m in marcas]))
    ax.yaxis.set_minor_locator(NullLocator())


# %% Fronteras de detectabilidad
def capa_fronteras(ax):
    for perfil, clave in PERFIL.items():
        g = fronteras[fronteras.perfil == perfil].sort_values("n")
        col = CAMPO[clave]["linea"]
        ax.plot(g.cv_star, g.n, color=col, lw=LW_FRONTERA, ls="-", zorder=2)
        ax.plot(g.cv_star_armonico, g.n, color=col, lw=LW_FRONTERA, ls="--", zorder=2)
        cz = g[g.censura == "izq"]                 # frontera ≤ 0.05 (censurada a la izquierda)
        ax.plot(cz.cv_star, cz.n, ls="none", marker="<", ms=10, color=col, mec="white", mew=MEW,
                zorder=3)


def rotulos_perfiles(ax):
    """Rótulo de cada par de fronteras con su perfil, junto al extremo superior de las líneas."""
    for (x, y), texto in [(POS_PERFIL_ABEJORRO, "bumblebee\nprofile"),
                          (POS_PERFIL_MELIFERA, "honeybee and gannet\nprofiles")]:
        ax.text(x, y, texto, ha="left", va="center", fontsize=plt.rcParams["xtick.labelsize"],
                color="0.25", linespacing=1.1)


# %% Datos de abeja melífera (alimentador y entrada de la colmena)
def capa_abeja_melifera(ax):
    k = CAMPO["hive_entrance"]
    y = klein.serie_max * np.exp(rng.uniform(-JITTER_KLEIN, JITTER_KLEIN, len(klein)))
    ax.plot(klein.cv_w, y, ls="none", marker=k["marker"], ms=MS_KLEIN, mfc=k["color"],
            mec=k["borde"], mew=MEW_KLEIN, zorder=4)
    f = CAMPO["feeder"]
    st = entradas[(entradas.conjunto == "stentiford") & (entradas.perfil != "stentiford_agrupado")]
    ax.plot(st.cv, st.n, ls="none", marker=f["marker"], ms=MS_FEEDER, mfc=f["color"],
            mec=f["borde"], mew=MEW_FEEDER, zorder=6)
    n05 = float(necesario.loc[necesario.perfil == "stentiford_agrupado", "n_semianchura_0.05"].iloc[0])
    print(f"Stentiford: {len(st)} abejas, n {st.n.min()}–{st.n.max()}; n para ±0.05 = {n05:.1f}")


# %% Abeja 1 de Woodgate
def capa_woodgate(ax):
    w = CAMPO["bumblebee"]
    r = entradas[entradas.perfil == "woodgate_bombus"].iloc[0]
    ax.errorbar([r.cv], [r.n], xerr=[[r.cv - WOOD_CV_RANGO[0]], [WOOD_CV_RANGO[1] - r.cv]],
                ls="none", marker=w["marker"], ms=MS_WOOD, mfc=w["color"], mec=w["borde"], mew=MEW,
                color=w["color"], lw=2, capsize=0, zorder=6)


# %% Reproductores de Votier
def capa_votier(ax):
    """Aves de paso2/votier_reproductores.csv (CV y n), todas en su CV real. Jitter en n como el mapa
    original del script de detectabilidad empírica: (rng(0).random(N) − 0.5) · 0.25 en log, en
    el orden del csv."""
    g = CAMPO["gannet"]
    jit = (np.random.default_rng(0).random(len(votier)) - 0.5) * 0.25
    ax.plot(votier.cv, votier.n * np.exp(jit), ls="none", marker=g["marker"], ms=MS_VOTIER, mfc=g["color"],
            mec=g["borde"], mew=MEW, zorder=5)
    assert votier.cv.max() <= X_MAX
    print(f"Votier: {len(votier)} aves, n {votier.n.min()}–{votier.n.max()}; CV máximo {votier.cv.max():.2f}")
    return True


# %% Ensamblado y guardado
def leyenda(ax, con_votier):
    f, k, g, w = CAMPO["feeder"], CAMPO["hive_entrance"], CAMPO["gannet"], CAMPO["bumblebee"]
    asas = [Line2D([], [], ls="none", marker=f["marker"], ms=MS_FEEDER, mfc=f["color"],
                   mec=f["borde"], mew=MEW_FEEDER, label="honeybees at a feeder"),
            Line2D([], [], ls="none", marker=k["marker"], ms=MS_KLEIN, mfc=k["color"],
                   mec=k["borde"], mew=MEW_KLEIN, label="honeybees at the hive entrance")]
    if con_votier:
        asas.append(Line2D([], [], ls="none", marker=g["marker"], ms=MS_VOTIER, mfc=g["color"],
                           mec=g["borde"], mew=MEW, label="breeding gannets"))
    asas += [Line2D([], [], ls="-", marker=w["marker"], ms=MS_WOOD, color=w["color"],
                    mfc=w["color"], mec="white", mew=MEW, lw=2, label="bumblebee (one forager)"),
             Line2D([], [], color="0.4", lw=LW_FRONTERA, ls="-", label="simulated frontier (power 0.8)"),
             Line2D([], [], color="0.4", lw=LW_FRONTERA, ls="--", label="harmonic predictor")]
    ax.legend(handles=asas, **LEYENDA)


def main():
    fig = plt.figure(figsize=(estilo.ANCHO_2COL, ALTO))
    ax = fig.add_axes([MARGENES["left"], MARGENES["bottom"], MARGENES["right"] - MARGENES["left"],
                       MARGENES["top"] - MARGENES["bottom"]])
    capa_fronteras(ax)
    rotulos_perfiles(ax)
    ax.text(*POS_DETECTABLE, r"$\leftarrow$ detectable region: lower CV or more cycles", ha="left", va="center",
            fontsize=plt.rcParams["xtick.labelsize"], color="0.25")
    capa_abeja_melifera(ax)
    capa_woodgate(ax)
    con_votier = capa_votier(ax)
    ax.set_xlim(0, X_MAX)
    ax.set_xticks(MARCAS_X)
    ax.set_yscale("log")
    ax.set_ylim(*Y_LIM)
    log_entero(ax, [2, 5, 10, 20, 50, 100, 200, 500, 1000])
    ax.set_xlabel(r"CV of the cycle duration (departure to departure)")
    ax.set_ylabel(r"$n$ (consecutive cycles per individual)")
    leyenda(ax, con_votier)

    pdf, png = estilo.guardar(fig, "fig6")
    print(f"escrito: {pdf}\nescrito: {png}")
    return fig


if __name__ == "__main__":
    main()
