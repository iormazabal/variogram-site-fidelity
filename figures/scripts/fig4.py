# %% [markdown]
# # Figura 4 del artículo 1: heterogeneidad entre individuos
#
# Control exploratorio σ_B (R∞-I1, N = 1000, 10 réplicas por intensidad), en el modo de carga MODO
# ("instant": figura 4 del texto; "incremental": su versión del suplemento, S8). Solo lee
# `outputs/prod_v2.1/agregacion/`; no recalcula nada a partir de trayectorias.
#
# - (a) E_n/E_1 medido (media entre réplicas con IC 95 % de t, a partir de `amplitudes_8` de
#   `tanda3_cache/`) y predicción gaussiana exp(−a·Δ − b·Δ²), Δ = nT̄, con a_pred, b_pred y T̄
#   medios (`t3_sigma_B.csv`)
# - (b) cocientes (E_n/E_1) medido / predicho: gaussiana (`An_sobre_A1_obs_pred` de la caché,
#   media con IC 95 % de t; la media es `cociente_gaussiana` de `t3_o47_envolvente.csv`) y forma
#   exacta proyectada (`cociente_proyectada`, `proy_ic95_*`)
# - (c) EB(W) en Δ = T̄: mediana y q25–q75 entre réplicas (`t3_sigma_B_por_replica.csv`, `EB`);
#   pendientes de `t3_sigma_B.csv` (`EB_pendiente`)
# - (d) Ψ_i (media entre abejas) con T_i y con T̄, por réplica (`Di_media`, `Dc_media`)
#
# Uso desde la terminal (cualquier carpeta): `python figuras/scripts/fig4.py [instant|incremental]`

# %% Parámetros de ajuste manual
import sys
MODO = "instant"               # modo de carga: "instant" (texto principal) o "incremental" (S8)
if len(sys.argv) > 1 and sys.argv[1] in ("instant", "incremental"):
    MODO = sys.argv[1]
NOMBRE = {"instant": "fig4", "incremental": "figS8_fig4_incremental"}[MODO]
ALTO = 8.6                     # alto de la figura al 2×, en pulgadas (ancho: estilo.ANCHO_2COL)
MARGENES = dict(left=0.075, right=0.985, bottom=0.15, top=0.95)
ESPACIO = dict(wspace=0.30, hspace=0.40)           # entre los cuatro paneles

LW_CURVA = 2.4                 # predicción gaussiana en (a), medianas en (c)
LW_REF = 1.2                   # líneas de referencia (1 en (b), pendiente −1 en (c))
LW_PAR = 1.0                   # segmentos que unen cada par en (d)
ALFA_BANDA = 0.22              # banda q25–q75 en (c)
ALFA_MARGEN = 1.0              # banda de ±10 % en (b) (gris claro)
MS = 10                        # marcadores
MS_TRIANGULO = 1.15            # factor extra para "^"
MEW = 0.8                      # borde de los marcadores
CAPSIZE = 4                    # barras de error del IC 95 %
DESPLAZ_N = 0.14               # separación horizontal entre intensidades en (a)
DESPLAZ_AII = 0.26             # ídem en (b)
SEP_PRED = 0.085               # separación gaussiana / forma exacta en (b)
Y_AII = (0.88, 1.36)           # eje y lineal de (b); lo que queda fuera va con flecha y valor
JITTER_C = 0.05                # semiancho del jitter horizontal en (d)

LEYENDA = dict(y=0.005, ncol=3, columnspacing=2.0, handlelength=2.6)   # leyenda común abajo (borde inferior)
LEYENDA_AII = {"instant": dict(loc="upper right"),           # en incremental, las flechas de σ_B fuerte
               "incremental": dict(loc="upper left", bbox_to_anchor=(0.0, 0.84))}[MODO]  # ocupan la esquina derecha
Y_D = {"instant": (0.68, 0.785), "incremental": (0.72, 0.795)}[MODO]   # eje y de (d)
SEMILLA_JITTER = 20261010

# %% Importación y lectura de datos
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, LogLocator, NullFormatter
from scipy import stats

import estilo
from estilo import INTENSIDAD

AGREG = estilo.OUTPUTS / "prod_v2.1" / "agregacion"
CACHE = AGREG / "tanda3_cache"
J = [0, 1, 2]
# Rejilla de W de EB(W): constante W_EB del script de agregación de la figura (no está en outputs/)
W_EB = np.array([600, 1200, 2400, 4800, 9600, 15_000, 30_000])
W_EB_PEND = 2400               # ídem, W_EB_PEND: las pendientes se ajustan en W ≥ 2400

sb = pd.read_csv(AGREG / "t3_sigma_B.csv")
sb = sb[sb.modo == MODO].set_index("j")
o47 = pd.read_csv(AGREG / "t3_o47_envolvente.csv")
o47 = o47[o47.modo == MODO]
por_rep = pd.read_csv(AGREG / "t3_sigma_B_por_replica.csv")
por_rep = por_rep[por_rep.modo == MODO]
cache = {j: [json.loads(f.read_text()) for f in
             sorted(CACHE.glob(f"{MODO}_N1000_sigB{j}__Rinf-I1__r*.json"))] for j in J}

rng = np.random.default_rng(SEMILLA_JITTER)


def media_ic95(x):
    """Media por columna y IC 95 % de t entre réplicas (filas)."""
    x = np.asarray(x, float)
    m = x.mean(0)
    h = stats.t.ppf(0.975, x.shape[0] - 1) * x.std(0, ddof=1) / np.sqrt(x.shape[0])
    return m, m - h, m + h


def rotulo_intensidad(j):
    s = sb.loc[j]
    if s.sigma_B == 0:
        return r"$\sigma_B = 0$"
    return rf"$\sigma_B = {s.sigma_B:.1f}$ ($\Delta_B/\tau_\mathrm{{c}} = {s.Delta_B_sobre_tau_c:.2g}$)"


def marcador(j, lleno=True, **kw):
    e = INTENSIDAD[j]
    ms = MS * (MS_TRIANGULO if e["marker"] == "^" else 1.0)
    return dict(ls="none", marker=e["marker"], ms=ms, mec=e["color"] if not lleno else "white",
                mfc=e["color"] if lleno else "white", mew=MEW if lleno else 1.6, **kw)


def log_decimal(ax, marcas, eje="y"):
    """Eje logarítmico con marcas fijas rotuladas como números decimales."""
    a = ax.yaxis if eje == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(marcas))
    a.set_major_formatter(FixedFormatter([f"{m:g}" for m in marcas]))
    a.set_minor_locator(NullLocator())


# %% Panel (a): E_n/E_1 medido y predicción gaussiana
def panel_a(fig, gs):
    ax = fig.add_subplot(gs)
    for k, j in enumerate(J):
        e, s = INTENSIDAD[j], sb.loc[j]
        nmax = int(s.n_max)
        A = np.array([c["amplitudes_8"] for c in cache[j]])[:, :nmax]
        m, lo, hi = media_ic95(A / A[:, :1])
        n = np.arange(1, nmax + 1)
        nc = np.linspace(1, nmax, 200)
        T = s.T_medio
        g = np.exp(-s.a_pred * (nc - 1) * T - s.b_pred * ((nc * T) ** 2 - T ** 2))
        ax.plot(nc, g, color=e["color"], ls=e["ls"], lw=LW_CURVA, zorder=1)
        x = n + (k - 1) * DESPLAZ_N
        ax.errorbar(x, m, yerr=[m - lo, hi - m], color=e["color"], capsize=CAPSIZE, lw=1.4,
                    zorder=2, **marcador(j))
        print(f"(a) j = {j}: n_max = {nmax}; E_n/E_1 medido "
              + " ".join(f"{v:.3f}" for v in m) + "; IC95 semiancho máx "
              f"{np.max(hi - m):.4f}; gaussiana en n_max {g[-1]:.4f}")
    ax.set_yscale("log")
    ax.set_ylim(0.008, 1.3)
    log_decimal(ax, [0.01, 0.03, 0.1, 0.3, 1])
    ax.set_xlim(0.5, 8.5)
    ax.set_xticks(range(1, 9))
    ax.set_xlabel(r"$n$ ($\Delta = n\bar T$)")
    ax.set_ylabel(r"$E_n/E_1$")
    return ax


# %% Panel (b): cocientes medido / predicho, gaussiana y forma exacta
def panel_b(fig, gs):
    ax = fig.add_subplot(gs)
    ax.axhspan(0.9, 1.1, color="0.9", alpha=ALFA_MARGEN, lw=0, zorder=0)
    ax.axhline(1, color=estilo.GRIS, lw=LW_REF, zorder=0)
    tope = Y_AII[1] - 0.025
    for k, j in enumerate(J):
        e = INTENSIDAD[j]
        G = np.array([c["An_sobre_A1_obs_pred"] for c in cache[j]])
        mg, lg, hg = media_ic95(G)
        h = o47[o47.j == j].sort_values("n")
        n = h.n.to_numpy()
        assert np.allclose(mg, h.cociente_gaussiana.to_numpy())
        x = n + (k - 1) * DESPLAZ_AII
        dentro = mg <= tope
        ax.errorbar(x[dentro] - SEP_PRED, mg[dentro],
                    yerr=[(mg - lg)[dentro], (hg - mg)[dentro]], color=e["color"],
                    capsize=CAPSIZE, lw=1.4, zorder=2, **marcador(j, lleno=False))
        for xf, v in zip(x[~dentro] - SEP_PRED, mg[~dentro]):
            ax.annotate("", xy=(xf, Y_AII[1]), xytext=(xf, tope - 0.035), annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>", color=e["color"], lw=1.6,
                                        mutation_scale=16))
            ax.plot(xf, tope - 0.05, zorder=2, **marcador(j, lleno=False))
            ax.text(xf - 0.1, tope - 0.035, f"{v:.2f}", ha="right", va="center", color=e["color"],
                    fontsize=plt.rcParams["xtick.labelsize"])
        mp = h.cociente_proyectada.to_numpy()
        ax.errorbar(x + SEP_PRED, mp, yerr=[mp - h.proy_ic95_inf, h.proy_ic95_sup - mp],
                    color=e["color"], capsize=CAPSIZE, lw=1.4, zorder=3, **marcador(j))
        print(f"(b) j = {j}: gaussiana " + " ".join(f"{v:.3f}" for v in mg)
              + "; exacta " + " ".join(f"{v:.3f}" for v in mp)
              + f"; fuera de escala: {np.round(mg[~dentro], 3).tolist()}")
    ax.set_ylim(*Y_AII)
    ax.set_yticks([0.9, 1.0, 1.1, 1.2, 1.3])
    ax.set_xlim(1.5, 8.5)
    ax.set_xticks(range(2, 9))
    ax.set_xlabel(r"$n$ ($\Delta = n\bar T$)")
    ax.set_ylabel("$E_n/E_1$,\nmeasured / predicted")      # dos líneas: en una, más alto que el eje
    ax.text(1.56, 0.905, r"$\pm10\%$", ha="left", va="bottom", color="0.3",
            fontsize=plt.rcParams["xtick.labelsize"])
    ax.legend(handles=[
        Line2D([], [], ls="none", marker="o", ms=MS, mfc="white", mec="0.2", mew=1.6,
               label="Gaussian"),
        Line2D([], [], ls="none", marker="o", ms=MS, mfc="0.2", mec="white", mew=MEW,
               label="empirical periods"),
    ], handletextpad=0.3, **LEYENDA_AII)
    return ax


# %% Panel (c): parámetro de ruptura de ergodicidad frente a W
def panel_c(fig, gs):
    ax = fig.add_subplot(gs)
    med0 = None
    for j in J:
        e = INTENSIDAD[j]
        EB = np.array([[float(v) for v in s.split()] for s in por_rep[por_rep.j == j].EB])
        q25, med, q75 = np.percentile(EB, [25, 50, 75], axis=0)
        if j == 0:
            med0 = med
        ax.fill_between(W_EB, q25, q75, color=e["color"], alpha=ALFA_BANDA, lw=0)
        ax.plot(W_EB, med, color=e["color"], ls=e["ls"], lw=LW_CURVA, marker=e["marker"],
                ms=MS * 0.8 * (MS_TRIANGULO if e["marker"] == "^" else 1), mec="white",
                mew=MEW)
        p = sb.loc[j].EB_pendiente
        ax.text(W_EB[-1] * 1.12, med[-1], f"${p:.2f}$" if abs(p) >= 0.1 else f"${p:.3f}$",
                ha="left", va="center", color=e["color"], fontsize=plt.rcParams["xtick.labelsize"])
        print(f"(c) j = {j}: EB mediana " + " ".join(f"{v:.4g}" for v in med)
              + f"; pendiente {p:.4f}; IQR rel. máx {np.max((q75 - q25) / med):.3f}")
    k = W_EB == W_EB_PEND
    ref = med0[k][0] * (W_EB / W_EB_PEND) ** -1.0
    ax.plot(W_EB, ref, color="0.4", lw=LW_REF, ls=(0, (6, 3)), zorder=0)
    ax.text(W_EB[1], ref[1] * 0.55, r"slope $-1$", ha="center", va="top", color="0.35",
            fontsize=plt.rcParams["xtick.labelsize"], rotation=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(450, 30_000 * 2.3)
    ax.set_xticks([1000, 3000, 10_000, 30_000])
    ax.set_xticklabels(["1000", "3000", r"$10^4$", r"$3\times10^4$"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"window length $W$ (steps)")
    ax.set_ylabel(r"EB at $\Delta = \bar T$")
    return ax


# %% Panel (d): Ψ_i con T_i y con T̄
def panel_d(fig, gs):
    ax = fig.add_subplot(gs)
    pos, etiquetas = [], []
    for k, j in enumerate(J):
        r = por_rep[por_rep.j == j]
        xi, xc = k - 0.18, k + 0.18
        jit = rng.uniform(-JITTER_C, JITTER_C, len(r))
        for a, b, d in zip(r.Di_media, r.Dc_media, jit):
            ax.plot([xi + d, xc + d], [a, b], color=INTENSIDAD[j]["color"], lw=LW_PAR, alpha=0.6,
                    zorder=1)
        ax.plot(xi + jit, r.Di_media, zorder=2, **marcador(j))
        ax.plot(xc + jit, r.Dc_media, zorder=2, **marcador(j))
        pos += [xi, xc]
        etiquetas += [r"$T_i$", r"$\bar T$"]
        print(f"(d) j = {j}: Ψ con T_i {r.Di_media.min():.4f}–{r.Di_media.max():.4f}; "
              f"con T̄ {r.Dc_media.min():.4f}–{r.Dc_media.max():.4f}; "
              f"dif. media {np.mean(r.Di_media - r.Dc_media):.4f}")
    ax.set_xticks(pos)
    ax.set_xticklabels(etiquetas)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(*Y_D)
    ax.set_xlabel(r"period used for $\Psi_i$")
    ax.set_ylabel(r"$\Psi_i$ (mean over foragers)")
    return ax


# %% Ensamblado y guardado
def leyenda_comun(fig):
    asas = [Line2D([], [], color=INTENSIDAD[j]["color"], ls=INTENSIDAD[j]["ls"], lw=LW_CURVA,
                   label=rotulo_intensidad(j), **{k: v for k, v in marcador(j).items()
                                                  if k != "ls"}) for j in J]
    p = dict(LEYENDA)
    y = p.pop("y")
    fig.legend(handles=asas, loc="lower center", bbox_to_anchor=(0.5, y),
               bbox_transform=fig.transFigure, borderaxespad=0.0, **p)


def main():
    fig = plt.figure(figsize=(estilo.ANCHO_2COL, ALTO))
    gs = fig.add_gridspec(2, 2, **MARGENES, **ESPACIO)
    ax_a = panel_a(fig, gs[0, 0])
    ax_b = panel_b(fig, gs[0, 1])
    ax_c = panel_c(fig, gs[1, 0])
    ax_d = panel_d(fig, gs[1, 1])

    # Rótulos alineados por fila, a la altura del eje más alto de cada una
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for fila in ([(ax_a, "a"), (ax_b, "b")], [(ax_c, "c"), (ax_d, "d")]):
        y = max(ax.get_tightbbox(rend).transformed(fig.transFigure.inverted()).y1 for ax, _ in fila)
        for ax, letra in fila:
            estilo.rotulo(ax, letra, y=y + 0.005)
    leyenda_comun(fig)

    pdf, png = estilo.guardar(fig, NOMBRE)
    print(f"escrito: {pdf}\nescrito: {png}")
    return fig


if __name__ == "__main__":
    main()
