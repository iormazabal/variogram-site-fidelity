# %% [markdown]
# # Figura 5 del artículo 1: firmas a través del agotamiento
#
# Solo lee `outputs/prod_v2.1/agregacion/`; no recalcula nada a partir de trayectorias.
#
# - (a) Recursos renovables con reclutamiento (Rk-I2, K = 1000), los dos modos: fracción de abejas
#   sobre el umbral para Φ_i y Ψ_i, un punto por réplica (`metricas_por_replica.csv`: `Phi_frac`,
#   `D_frac`; D′ de las notas = Ψ). Ventanas de W = 2400 (instant) y 3000 (incremental).
#   Comprobación contra `rk_i2_phi_r1.csv` (columna `valores`, ordenados y redondeados a 3 decimales).
# - (b)–(d) Cohorte del parche agotado (Rk-I1, K = 1000, instant; `h4_fidelidad.csv`): fracción de la
#   cohorte sobre el umbral de Ψ_i (b), de Φ_i (c) y medida específica del sitio (d), en ventanas de
#   W = 600 en t_a + offset, offset = −600, 0, 600, 1200, para n_insp = 0, 3, 6 y 12. Barras: IC 95 %
#   de la media entre réplicas (columnas `*_ic95`, semiancho).
#
# Uso desde la terminal (cualquier carpeta): `python figuras/scripts/fig5.py`

# %% Parámetros de ajuste manual
DISPOSICION = "cuadricula"     # "fila": (a)–(d) en una fila (probada: apretada); "cuadricula": 2×2
ALTO = {"fila": 4.8, "cuadricula": 8.6}   # alto al 2×, en pulgadas (ancho: estilo.ANCHO_2COL)
MARGENES = {"fila": dict(left=0.06, right=0.99, bottom=0.17, top=0.80),
            "cuadricula": dict(left=0.075, right=0.985, bottom=0.15, top=0.95)}
Y_ROTULOS_FILA1 = {"fila": None, "cuadricula": None}    # altura de la fila de arriba (None: automática)
ESPACIO = {"fila": dict(wspace=0.42), "cuadricula": dict(wspace=0.30, hspace=0.42)}
PROPORCIONES_FILA = [0.85, 1, 1, 1]

LW_CURVA = 2.2                 # líneas de (b)–(d)
LW_REF = 1.2                   # tasa nominal en (a), agotamiento en (b)–(d)
MS = 10                        # marcadores
MS_TRIANGULO = 1.15            # factor extra para "^" y "v"
MEW = 0.8
CAPSIZE = 3.5
JITTER_A = 0.06                # semiancho del jitter horizontal en (a)
DESPLAZ_B = 22                 # desplazamiento horizontal entre n_insp en (b)–(d), en pasos

LEYENDA_B = dict(y=0.005, ncol=4, columnspacing=1.6, handlelength=2.6)   # de n_insp, abajo (borde inferior)
SEMILLA_JITTER = 20261010

# %% Importación y lectura de datos
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

import estilo
from estilo import ESC, INSPECCION

AGREG = estilo.OUTPUTS / "prod_v2.1" / "agregacion"
W_B = 600                      # ventana de la cohorte (W_A del script de agregación de la cohorte)
OFFSETS = [-600, 0, 600, 1200]
N_INSP = [0, 3, 6, 12]

met = pd.read_csv(AGREG / "metricas_por_replica.csv")
rk = met[(met.esc == "Rk-I2") & (met.N == 1000) & (met.bloque == "base")]
rk_tabla = pd.read_csv(AGREG / "rk_i2_phi_r1.csv")
fid = pd.read_csv(AGREG / "h4_fidelidad.csv")
coh = fid[(fid.esc == "Rk-I1") & (fid.K == 1000)]

# Comprobación: metricas_por_replica.csv frente a rk_i2_phi_r1.csv (valores ordenados, 3 decimales)
for modo in ("instant", "incremental"):
    for col in ("Phi_frac", "D_frac"):
        v = np.sort(rk.loc[rk.modo == modo, col].to_numpy())
        t = np.array(rk_tabla[(rk_tabla.modo == modo) & (rk_tabla.metrica == col)]
                     .valores.iloc[0].split(), float)
        assert v.size == t.size == 20 and np.max(np.abs(v - t)) <= 5e-4 + 1e-12
        print(f"comprobación {modo} {col}: n = {v.size}, máx |dif| = {np.max(np.abs(v - t)):.1e}; "
              f"media {v.mean():.4f}, sd {v.std(ddof=1):.4f}, rango {v.min():.3f}–{v.max():.3f}")

rng = np.random.default_rng(SEMILLA_JITTER)


def tam(marker):
    return MS * (MS_TRIANGULO if marker in ("^", "v") else 1.0)


def log_decimal(ax, marcas):
    ax.yaxis.set_major_locator(FixedLocator(marcas))
    ax.yaxis.set_major_formatter(FixedFormatter([f"{m:g}" for m in marcas]))
    ax.yaxis.set_minor_locator(NullLocator())


# %% Panel (a): recursos renovables con reclutamiento
def panel_a(fig, gs):
    ax = fig.add_subplot(gs)
    e = ESC["Rinf-I2"]                          # recruitment: color y marcador de escenario
    ax.axhline(0.05, color=estilo.GRIS, lw=LW_REF, ls="--", zorder=0)
    pos, etiquetas = [], []
    for k, modo in enumerate(["instant", "incremental"]):
        for s, (col, rot) in enumerate([("Phi_frac", r"$\Phi_i$"), ("D_frac", r"$\Psi_i$")]):
            x0 = k + (s - 0.5) * 0.42
            v = rk.loc[rk.modo == modo, col].to_numpy()
            ax.plot(x0 + rng.uniform(-JITTER_A, JITTER_A, v.size), v, ls="none",
                    marker=e["marker"], ms=tam(e["marker"]), mfc=e["color"], mec="white",
                    mew=MEW, alpha=0.9)
            pos.append(x0)
            etiquetas.append(rot)
    ax.set_xticks(pos)
    ax.set_xticklabels(etiquetas, fontsize=plt.rcParams["axes.labelsize"])
    for k, rotulo in enumerate(["instantaneous", "incremental"]):
        ax.text(k, -0.16, rotulo, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=plt.rcParams["xtick.labelsize"])
    ax.text(0.5, 0.05 + 0.012, "nominal rate", ha="center", va="bottom", color="0.35",
            fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("fraction above threshold")
    return ax


# %% Paneles (b)–(d): cohorte del parche agotado, una medida por panel
MEDIDAS_B = [("D_frac_cohorte", r"$\Psi_i$ above threshold", "b"),
             ("Phi_frac_cohorte", r"$\Phi_i$ above threshold", "c"),
             ("sitio_frac_cohorte", "site-specific measure", "d")]


def panel_b(fig, celdas):
    ejes = []
    for (col, ylab, num), celda in zip(MEDIDAS_B, celdas):
        ax = fig.add_subplot(celda)
        ax.axvline(0, color="0.75", lw=LW_REF, zorder=0)
        for k, n in enumerate(N_INSP):
            e = INSPECCION[n]
            g = coh[coh.n_insp == n].sort_values("offset")
            assert g.offset.tolist() == OFFSETS
            x = g.offset + W_B / 2 + (k - 1.5) * DESPLAZ_B
            ax.errorbar(x, g[col], yerr=g[f"{col}_ic95"], color=e["color"], ls=e["ls"],
                        lw=LW_CURVA, marker=e["marker"], ms=tam(e["marker"]), mec="white",
                        mew=MEW, capsize=CAPSIZE, label=rf"$n_\mathrm{{insp}} = {n}$")
            print(f"({num}) n_insp = {n}: " + " ".join(
                f"{o}: {v:.4f}±{h:.4f}" for o, v, h in zip(g.offset, g[col], g[f"{col}_ic95"])))
        ax.set_xlim(-650, 1850)
        ax.set_xticks([-600, 0, 600, 1200, 1800])
        ax.set_xticklabels(["$-600$", "0", "600", "1200", "1800"])
        ax.set_xlabel("time since depletion (steps)")
        ax.set_ylabel(ylab)
        if col == "sitio_frac_cohorte":
            ax.set_yscale("log")
            ax.set_ylim(5e-4, 1.6)
            log_decimal(ax, [0.001, 0.01, 0.1, 1])
        else:
            ax.set_ylim(0.3, 1.03)
        ejes.append(ax)
    return ejes


def leyenda_b(fig, ejes):
    """Leyenda de n_insp, centrada bajo los paneles."""
    asas, textos = ejes[0].get_legend_handles_labels()
    p = dict(LEYENDA_B)
    y = p.pop("y")
    fig.legend(asas, textos, loc="lower center", bbox_to_anchor=(0.5, y),
               bbox_transform=fig.transFigure, borderaxespad=0.0, **p)


# %% Ensamblado y guardado
def main():
    fig = plt.figure(figsize=(estilo.ANCHO_2COL, ALTO[DISPOSICION]))
    if DISPOSICION == "fila":
        gs = fig.add_gridspec(1, 4, width_ratios=PROPORCIONES_FILA, **MARGENES["fila"],
                              **ESPACIO["fila"])
        celdas_b = [gs[0, 1], gs[0, 2], gs[0, 3]]
        ax_a = panel_a(fig, gs[0, 0])
    else:
        gs = fig.add_gridspec(2, 2, **MARGENES["cuadricula"], **ESPACIO["cuadricula"])
        celdas_b = [gs[0, 1], gs[1, 0], gs[1, 1]]
        ax_a = panel_a(fig, gs[0, 0])
    ejes_b = panel_b(fig, celdas_b)

    # Rótulos alineados por fila, a la altura del eje más alto de cada una
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ejes = [(ax_a, "a")] + list(zip(ejes_b, ["b", "c", "d"]))
    filas = [ejes] if DISPOSICION == "fila" else [ejes[:2], ejes[2:]]
    for f, fila in enumerate(filas):
        y = Y_ROTULOS_FILA1[DISPOSICION] if f == 0 else None
        if y is None:
            y = max(ax.get_tightbbox(rend).transformed(fig.transFigure.inverted()).y1
                    for ax, _ in fila) + 0.005
        for ax, letra in fila:
            estilo.rotulo(ax, letra, y=y)
    leyenda_b(fig, ejes_b)

    pdf, png = estilo.guardar(fig, "fig5")
    print(f"escrito: {pdf}\nescrito: {png}")
    return fig


if __name__ == "__main__":
    main()
