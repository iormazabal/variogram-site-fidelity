# %% [markdown]
# # Figura 3 del artículo 1: firmas en el modelo basado en agentes
#
# Solo lee resultados agregados de `outputs/prod_v2.1/agregacion/`; no recalcula nada a
# partir de trayectorias. Paneles (a)–(d) en el modo de carga MODO; (e) en los dos modos.
# MODO = "instant" da la figura 3 del texto; MODO = "incremental", su versión del suplemento (S8).
#
# - (a) ocupación fuera del nido: colonia y una abeja, memoria privada y random-patch
#   (`fig3/ocupacion_colonia.parquet`, `ocupacion_individual.parquet`, `ocupacion_colonia_meta.csv`)
# - (b) y (c) semivariogramas normalizados, vectorial (b) y radial (c), frente a Δ/T̄
#   (`fig3/variogramas_resumen.parquet`, `fig3/periodos.csv`)
# - (d) fracción de abejas sobre el umbral para Φ_i, R₁,i y Ψ_i, por réplica
#   (`metricas_por_replica.csv`: `Phi_frac`, `R1_frac`, `D_frac`; D′ de las notas = Ψ)
# - (e) mediana de Ψ_i − F_osc por réplica, con la banda de equivalencia
#   (`metricas_por_replica.csv`: `D_mediana`; `contrastes_produccion.csv`: `contraste` = `H1-C4`)
#
# Uso desde la terminal (cualquier carpeta): `python figuras/scripts/fig3.py [instant|incremental]`

# %% Parámetros de ajuste manual
import sys
MODO = "instant"               # modo de carga: "instant" (texto principal) o "incremental" (S8)
if len(sys.argv) > 1 and sys.argv[1] in ("instant", "incremental"):
    MODO = sys.argv[1]
NOMBRE = {"instant": "fig3", "incremental": "figS8_fig3_incremental"}[MODO]
ALTO = 11.0                    # alto de la figura al 2×, en pulgadas (ancho: estilo.ANCHO_2COL)
MARGENES = dict(left=0.07, right=0.985, bottom=0.055, top=0.845)
ESPACIO = dict(wspace=0.41, hspace=0.26)           # entre las dos columnas y las dos filas
PROPORCIONES = dict(width_ratios=[1.0, 1.05], height_ratios=[0.92, 1.0])
ESPACIO_A = dict(wspace=0.08, hspace=0.08)         # entre los mapas de (a)
ESPACIO_B = 0.50                                   # entre (b) y (c)

LW_CURVA = 2.4                 # grosor de las medianas en (b) y (c)
LW_ASINTOTA = 1.0              # línea de la asíntota estimada en (b)
LW_REF = 1.2                   # líneas de referencia (sill, tasa nominal)
LW_PRED = 1.8                  # línea de la predicción en (e)
ALFA_BANDA = 0.22              # banda intercuartílica en (b) y (c)
ESC_CON_BANDA = ["Rinf-I1"]    # escenarios con banda en (b) y (c)

MS = 11                        # tamaño de los marcadores en (d) y (e)
MS_TRIANGULO = 1.15            # factor extra para "^" (el triángulo llena menos que el cuadrado)
MEW = 0.8                      # borde blanco de los marcadores
ALFA_PUNTOS = 0.9
JITTER_C = 0.04                # semiancho del jitter horizontal en (d)
JITTER_D = 0.13                # ídem en (e)

LEYENDA_B = dict(sep=0.012, ncol=2, columnspacing=0.8, handlelength=2.2)   # sobre (b)–(c), alineada a la
                                    # izquierda con el rótulo del eje y de (b); sep: hueco sobre los ejes
SEP_ROTULOS = 0.012            # hueco entre la leyenda de (b)–(c) y la fila de rótulos (a)–(c)
LEYENDA_C = dict(loc="center left", bbox_to_anchor=(0.0, 0.62))
SEMILLA_JITTER = 20261010

# %% Importación y lectura de datos
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

import estilo
from estilo import ESC

AGREG = estilo.OUTPUTS / "prod_v2.1" / "agregacion"
FIG3 = AGREG / "fig3"
VENTANA = 30_000          # pasos en [20 000, 50 000): pasos de una abeja en los mapas
LADO = 13                 # semiancho de los mapas, en celdas
PARCHE = (6, 13)          # celdas de cada parche en cada cuadrante (|x|, |y|)

ESC_A = ["Rinf-I1", "C-a"]
ESC_B = ["Rinf-I0", "Rinf-I1", "C-a", "C-b"]
ESC_C = ["Rinf-I0", "Rinf-I1", "Rinf-I2", "C-a"]

occ_col = pd.read_parquet(FIG3 / "ocupacion_colonia.parquet")
occ_ind = pd.read_parquet(FIG3 / "ocupacion_individual.parquet")
occ_meta = pd.read_csv(FIG3 / "ocupacion_colonia_meta.csv").set_index(["modo", "esc"])
vario = pd.read_parquet(FIG3 / "variogramas_resumen.parquet")
periodos = pd.read_csv(FIG3 / "periodos.csv")
met = pd.read_csv(AGREG / "metricas_por_replica.csv")
met = met[met.N == 1000]
contrastes = pd.read_csv(AGREG / "contrastes_produccion.csv")

rng = np.random.default_rng(SEMILLA_JITTER)


def marcador(esc, **kw):
    """Estilo de marcador por escenario para (d) y (e)."""
    e = ESC[esc]
    ms = MS * (MS_TRIANGULO if e["marker"] == "^" else 1.0)
    return dict(ls="none", marker=e["marker"], ms=ms, mfc=e["color"], mec="white", mew=MEW,
                **kw)


# %% Panel (a): ocupación fuera del nido
def mapa(df):
    """Arreglo (y, x) de -LADO…LADO; celdas sin ocupación en NaN (blanco)."""
    m = np.full((2 * LADO + 1, 2 * LADO + 1), np.nan)
    m[df.y.to_numpy() + LADO, df.x.to_numpy() + LADO] = df["frac"].to_numpy()
    return np.ma.masked_invalid(np.where(m > 0, m, np.nan))


def panel_a(fig, gs):
    mapas = {}
    for esc in ESC_A:
        c = occ_col[(occ_col.modo == MODO) & (occ_col.esc == esc)].copy()
        c["frac"] = c["count"] / occ_meta.loc[(MODO, esc), "abeja_pasos_total"]
        mapas[("colony", esc)] = mapa(c)
        i = occ_ind[(occ_ind.modo == MODO) & (occ_ind.esc == esc)]
        abeja = i.bee.iloc[0]                       # la primera del archivo
        i = i[i.bee == abeja].copy()
        i["frac"] = i["count"] / VENTANA
        mapas[("forager", esc)] = mapa(i)
        print(f"(a) {esc}: abeja {abeja}, {len(i)} celdas; colonia {len(c)} celdas")

    vals = np.concatenate([m.compressed() for m in mapas.values()])
    norma = LogNorm(vmin=vals.min(), vmax=vals.max())
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")

    sub = gs.subgridspec(2, 3, width_ratios=[1, 1, 0.07], **ESPACIO_A)
    ejes = []
    for f, fila in enumerate(["colony", "forager"]):
        for c, esc in enumerate(ESC_A):
            ax = fig.add_subplot(sub[f, c])
            im = ax.imshow(mapas[(fila, esc)], origin="lower", cmap=cmap, norm=norma,
                           extent=(-LADO - .5, LADO + .5, -LADO - .5, LADO + .5),
                           interpolation="nearest")
            for sx in (1, -1):
                for sy in (1, -1):
                    x0 = min(sx * (PARCHE[0] - .5), sx * (PARCHE[1] + .5))
                    y0 = min(sy * (PARCHE[0] - .5), sy * (PARCHE[1] + .5))
                    ax.add_patch(Rectangle((x0, y0), PARCHE[1] - PARCHE[0] + 1,
                                           PARCHE[1] - PARCHE[0] + 1, fill=False,
                                           ec="0.25", lw=1.0, ls="--"))
            ax.plot(0, 0, marker="+", color="k", ms=11, mew=2)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_aspect("equal")
            if f == 0:
                ax.set_title(ESC[esc]["nombre"], fontsize=plt.rcParams["font.size"], pad=6)
            if c == 0:
                ax.set_ylabel(fila, fontsize=plt.rcParams["font.size"])
            ejes.append(ax)
    cax = fig.add_subplot(sub[:, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("fraction of bee-steps per cell")
    return ejes[0]


# %% Paneles (b) y (c): semivariogramas vectorial (b) y radial (c)
def panel_b(fig, gs):
    vg = vario[vario.modo == MODO]
    tbar = periodos[periodos.modo == MODO].groupby("esc").T_medio.mean()

    sub = gs.subgridspec(1, 2, wspace=ESPACIO_B)
    ejes = [fig.add_subplot(sub[0, k]) for k in range(2)]
    for ax, tipo in zip(ejes, ["vectorial", "radial"]):
        for x in (1, 2, 3, 4):
            ax.axvline(x, color="0.85", lw=1.0, zorder=0)
        if tipo == "vectorial":
            ax.axhline(1, color=estilo.GRIS, lw=LW_REF, zorder=0)
        for esc in ESC_B:
            d = (vg[(vg.esc == esc) & (vg.tipo == tipo)]
                 .groupby("lag")[["mediana", "q25", "q75"]].mean())
            x = d.index.to_numpy() / tbar[esc]
            sel = x <= 4.0 + 1e-9
            e = ESC[esc]
            if esc in ESC_CON_BANDA:
                ax.fill_between(x[sel], d.q25[sel], d.q75[sel], color=e["color"],
                                alpha=ALFA_BANDA, lw=0)
            ax.plot(x[sel], d.mediana[sel], color=e["color"], ls=e["ls"], lw=LW_CURVA,
                    label=e["nombre"])
            k = np.argmin(np.abs(x - (1.0 if tipo == "vectorial" else 0.5)))
            print(f"(b) {tipo} {esc}: T̄ = {tbar[esc]:.2f}; en Δ/T̄ = {x[k]:.3f}: mediana "
                  f"{d.mediana.iloc[k]:.3f} [{d.q25.iloc[k]:.3f}, {d.q75.iloc[k]:.3f}]")
            if tipo == "vectorial" and esc == "Rinf-I1":
                # asíntota estimada: media de la curva mediana entre 2T̄ y 4T̄ (no es una constante)
                ventana = (x >= 2.0 - 1e-9) & (x <= 4.0 + 1e-9)
                asintota = d.mediana[ventana].mean()
                ax.axhline(asintota, color=e["color"], ls="--", lw=LW_ASINTOTA, zorder=1)
                print(f"(b) asíntota {esc}, {MODO}: media de la mediana entre 2T̄ y 4T̄ = {asintota:.4f} "
                      f"(lags {d.index[ventana].min()}–{d.index[ventana].max()})")
        ax.set_xlim(0, 4)
        ax.set_ylim(bottom=0)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xlabel(r"$\Delta/\bar T$")
    ejes[0].set_ylabel(r"$\gamma_i(\Delta)/\langle|\mathbf{r}_i|^2\rangle$")
    ejes[1].set_ylabel(r"$\gamma^{\mathrm{rad}}_i(\Delta)/\operatorname{Var}_i(\rho)$")
    return ejes


def leyenda_b(fig, ejes):
    """Leyenda de (b) y (c), sobre los dos paneles, en dos columnas. Devuelve su borde superior."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    cajas = [ax.get_tightbbox(rend).transformed(fig.transFigure.inverted()) for ax in ejes]
    izq, arriba = cajas[0].x0, max(c.y1 for c in cajas)
    asas, textos = ejes[0].get_legend_handles_labels()
    textos = [t.replace("-matched control", "-matched\ncontrol") for t in textos]
    p = dict(LEYENDA_B)
    y = arriba + p.pop("sep")
    ley = fig.legend(asas, textos, loc="lower left", bbox_to_anchor=(izq, y),
                     bbox_transform=fig.transFigure, borderaxespad=0.0, **p)
    fig.canvas.draw()
    return ley.get_window_extent(rend).transformed(fig.transFigure.inverted()).y1


# %% Panel (d): fracción de abejas sobre el umbral
def panel_d(fig, gs):
    ax = fig.add_subplot(gs)
    m = met[met.modo == MODO]
    firmas = [("Phi_frac", r"$\Phi_i$"), ("R1_frac", r"$R_{1,i}$"), ("D_frac", r"$\Psi_i$")]
    desp = np.linspace(-0.27, 0.27, len(ESC_C))
    ax.axhline(0.05, color=estilo.GRIS, lw=LW_REF, ls="--", zorder=0)
    for g, (col, _) in enumerate(firmas):
        for k, esc in enumerate(ESC_C):
            v = m.loc[m.esc == esc, col].to_numpy()
            x = g + desp[k] + rng.uniform(-JITTER_C, JITTER_C, v.size)
            ax.plot(x, v, alpha=ALFA_PUNTOS, label=ESC[esc]["nombre"] if g == 0 else None,
                    **marcador(esc))
            print(f"(d) {esc} {col}: n = {v.size}, {v.min():.4f}–{v.max():.4f}")
    ax.set_yscale("log")
    ax.set_ylim(0.035, 1.5)
    ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.5, 1]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.05", "0.1", "0.5", "1"]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.text(0.5, 0.05 * 1.2, "nominal rate", ha="center", va="bottom", color="0.35",
            fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(range(len(firmas)))
    ax.set_xticklabels([f[1] for f in firmas], fontsize=plt.rcParams["axes.labelsize"])
    ax.set_ylabel("fraction above threshold")
    return ax


def leyenda_d(ax):
    ax.legend(handletextpad=0.2, borderaxespad=0.3, **LEYENDA_C)


# %% Panel (e): mediana de Ψ_i − F_osc por réplica
def panel_e(fig, gs):
    ax = fig.add_subplot(gs)
    modos = [("instant", "instantaneous"), ("incremental", "incremental")]
    margenes = set()
    for k, (modo, _) in enumerate(modos):
        fila = contrastes[(contrastes.contraste == "H1-C4") & (contrastes.modo == modo)].iloc[0]
        f_osc = float(re.search(r"F_osc = ([0-9.]+)", fila.prueba).group(1))
        margenes.add(float(fila.margen))
        v = met.loc[(met.modo == modo) & (met.esc == "Rinf-I1"), "D_mediana"].to_numpy() - f_osc
        x = k + rng.uniform(-JITTER_D, JITTER_D, v.size)
        ax.plot(x, v, zorder=2, **marcador("Rinf-I1"))
        print(f"(e) {modo}: F_osc = {f_osc}, margen ±{fila.margen}; n = {v.size}; "
              f"Ψ − F_osc {v.min():+.4f}…{v.max():+.4f}, media {v.mean():+.4f}")
    (margen,) = margenes
    ax.axhspan(-margen, margen, color="0.88", lw=0, zorder=0)
    ax.axhline(0, color="k", lw=LW_PRED, zorder=1)
    ax.text(1.55, -0.0012, "prediction", ha="right", va="top",
            fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.03, 0.03)
    ax.set_yticks([-0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03])
    ax.set_xticks([0, 1])
    ax.set_xticklabels([m[1] for m in modos])
    ax.set_ylabel("Median $\\Psi_i$ minus\npredicted maximum contrast")
    ax.text(1.55, -margen + 0.0012, rf"equivalence margin ($\pm{margen:g}$)", ha="right",
            va="bottom", color="0.3", fontsize=plt.rcParams["xtick.labelsize"])
    return ax


# %% Ensamblado y guardado
def main():
    fig = plt.figure(figsize=(estilo.ANCHO_2COL, ALTO))
    gs = fig.add_gridspec(2, 2, **MARGENES, **ESPACIO, **PROPORCIONES)
    ax_a = panel_a(fig, gs[0, 0])
    ejes_b = panel_b(fig, gs[0, 1])
    ax_d = panel_d(fig, gs[1, 0])
    ax_e = panel_e(fig, gs[1, 1])

    # (a), (b) y (c) en una fila sobre la leyenda de (b)–(c); (d) y (e) antes de su leyenda interna
    y = leyenda_b(fig, ejes_b) + SEP_ROTULOS
    estilo.rotulo(ax_a, "a", y=y)
    estilo.rotulo(ejes_b[0], "b", y=y)
    estilo.rotulo(ejes_b[1], "c", y=y)
    estilo.rotulo(ax_d, "d")
    estilo.rotulo(ax_e, "e")
    leyenda_d(ax_d)

    pdf, png = estilo.guardar(fig, NOMBRE)
    print(f"escrito: {pdf}\nescrito: {png}")
    return fig


if __name__ == "__main__":
    main()
