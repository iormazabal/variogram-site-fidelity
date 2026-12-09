# %% [markdown]
# # Figura 2 del artículo 1: teoría
#
# Curvas teóricas de fórmulas cerradas, calculadas aquí (sin datos ni simulación), salvo el panel (b),
# que lee `outputs/teoria/` (predictor armónico calculado por el código del modelo).
#
# - (a) Variogramas normalizados por el sill frente a Δ/T: reseteo poissoniano, 1 − e^{−νΔ} con
#   ν = 1/T; reseteo periódico (ec. periodic-reset, t* = T); ciclo simple (ida, estadía, vuelta, nido)
#   con dirección fija (memoria direccional) y con dirección al azar en cada viaje; y dirección fija
#   con CV = 0.136 (difusión de fase, forma cerrada con los coeficientes de Fourier del perfil).
#   Perfil: el de apis_instant de `outputs/detectability/profiles/perfiles.csv` (d = 11, h = 2, r = 4, T = 28).
# - (b) F_osc frente a CV, objetivo puntual (`outputs/teoria/fosc_cv.csv`, columna F_osc_armonico):
#   apis_instant, apis_incremental y bombus; A = e^{−2π²CV²}; línea tenue en CV = 1/(2π). Puntos de los
#   perfiles del modelo en sus CV exactos (0.136 y 0.0998, `outputs/teoria/log.txt`), con la ordenada
#   de la forma cerrada Σ P_k χ_k / Σ P_k sobre `outputs/teoria/coef_fourier.csv`.
#   F_osc_gamma, F_osc_gamma_re y F_osc_exacto no se muestran (quedan para el ESM).
# - (c) Factores de la envolvente (ec. envelope) frente a Δ/T̄: difusión de fase, CV = 0.136;
#   cambio de parche, |Λ| = 0.9 (ilustrativo); heterogeneidad fija, CV_B = 0.1 (ilustrativo); producto.
#   Los valores de los parámetros van en la leyenda del manuscrito, no en la figura.
#
# Uso desde la terminal (cualquier carpeta): `python figuras/scripts/fig2.py`

# %% Parámetros de ajuste manual
ALTO = 6.4                     # alto de la figura al 2×, en pulgadas (ancho: estilo.ANCHO_2COL); las
                               # leyendas van debajo de cada panel (dentro tapaban curvas con letra de 7.5 pt)
MARGENES = dict(left=0.065, right=0.99, bottom=0.40, top=0.92)
ESPACIO = dict(wspace=0.32)

LW_CURVA = 2.4
LW_TENUE = 1.8                 # dirección fija con CV > 0, en (a)
ALFA_TENUE = 0.55
LW_PRODUCTO = 3.2              # producto de los factores, en (c)
LW_REF = 1.0                   # líneas de referencia (Δ = T, sill)

X_MAX_A = 3.0
Y_LIM_A = (0, 2.1)             # menor techo por encima del máximo de la dirección fija (≈ 1.995)
X_MAX_B = 0.40
Y_LIM_B = (0, 1.02)
X_MAX_C = 8.0
Y_LIM_C = (1e-3, 1.0)
Y_LEYENDA = -0.24              # anclaje vertical de las leyendas, en fracción del eje, bajo el rótulo del eje x
LEYENDA = dict(handlelength=2.0, handletextpad=0.5, labelspacing=0.3, columnspacing=1.0)
# Leyenda de cada panel: columnas y anclaje (loc, x en fracción del eje). Una columna por panel: con
# letra de 9 pt, las de dos columnas de (a) y (c) se superponían entre sí
POS_LEYENDA = dict(a=(1, "upper center", 0.5), b=(1, "upper center", 0.5), c=(1, "upper center", 0.5))
MS_PUNTO = 10                  # puntos de los perfiles del modelo en (b)
POS_CV_VIS = 0.93              # altura (fracción del eje) del rótulo de CV = 1/(2π) en (b)
POS_BOMBUS = (0.02, 0.09)     # rótulo directo de la curva del abejorro en (b) (CV, F_osc)

CV_MODELO = 0.136              # CV del perfil instant (sección 2 del manuscrito)
# CV exactos de los perfiles del modelo (outputs/teoria/log.txt, «con su CV_geom exacto»: 0.1360 y 0.0998)
# y F_osc armónico esperado (manuscrito §3.2: 0.690 y 0.779)
CV_PUNTOS = {"apis_instant": (0.136, 0.690), "apis_incremental": (0.0998, 0.779)}
LAMBDA_ILUS = 0.9              # |Λ| ilustrativo
CV_B_ILUS = 0.1                # CV_B ilustrativo
RES = 200                      # puntos por paso al discretizar la fase del ciclo

# %% Importación y lectura de datos
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

import estilo

RUTA_PERFILES = estilo.OUTPUTS / "detectability" / "profiles" / "perfiles.csv"
RUTA_FOSC = estilo.OUTPUTS / "teoria" / "fosc_cv.csv"
RUTA_COEF = estilo.OUTPUTS / "teoria" / "coef_fourier.csv"
perfiles = pd.read_csv(RUTA_PERFILES)
p = perfiles[(perfiles.tipo == "base E1") & (perfiles.perfil == "apis_instant")].iloc[0]
D_IDA, H_SITIO, R_NIDO, T = int(p.d), float(p.h), float(p.r), int(p["T"])
assert 2 * D_IDA + H_SITIO + R_NIDO == T
fosc = pd.read_csv(RUTA_FOSC)
coef = pd.read_csv(RUTA_COEF)

AZUL = estilo.ESC["Rinf-I1"]["color"]


def log_decimal(ax, marcas, fmt):
    ax.yaxis.set_major_locator(FixedLocator(marcas))
    ax.yaxis.set_major_formatter(FixedFormatter([fmt(m) for m in marcas]))
    ax.yaxis.set_minor_locator(NullLocator())


# %% Perfil radial del ciclo simple
def perfil_radial():
    """ρ(s) en s ∈ [0, T): ida lineal en d pasos, h pasos en el sitio (ρ = d), vuelta lineal en
    d pasos y r pasos en el nido (ρ = 0); velocidad 1 celda por paso."""
    s = np.arange(T * RES) / RES
    rho = np.select([s < D_IDA, s < D_IDA + H_SITIO, s < 2 * D_IDA + H_SITIO],
                    [s, D_IDA, D_IDA - (s - D_IDA - H_SITIO)], 0.0)
    return s, rho


def variogramas_ciclo(lags):
    """γ/sill del ciclo simple, promedio uniforme sobre la fase s (régimen estacionario).
    Dirección fija: γ = ⟨ρ²⟩ − ⟨ρ(s)ρ(s+Δ)⟩ (periódica), normalizada por Var(ρ).
    Dirección al azar en cada viaje (⟨ê_k·ê_k'⟩ = 0 entre viajes): γ = ⟨ρ²⟩ − ⟨ρ(s)ρ(s+Δ)·1{s+Δ < T}⟩,
    normalizada por ⟨ρ²⟩ (posición media 0)."""
    s, rho = perfil_radial()
    n = len(s)
    m2, var = np.mean(rho ** 2), np.var(rho)
    fija, azar = [], []
    for lag in lags:
        k = int(round(lag * RES))
        prod = rho * np.roll(rho, -k)                         # ρ(s)ρ(s+Δ), periódico
        fija.append((m2 - prod.mean()) / var)
        mismo = (np.arange(n) + k) < n                         # s + Δ dentro del mismo viaje
        azar.append((m2 - np.mean(prod * mismo)) / m2 if k < n else 1.0)
    return np.array(fija), np.array(azar)


def potencias_fourier():
    """P_k = |c_k|² del perfil centrado, k ≥ 1 (sumando ±k), para la forma con difusión de fase."""
    _, rho = perfil_radial()
    c = np.fft.rfft(rho - rho.mean()) / len(rho)
    P = 2 * np.abs(c[1:]) ** 2
    return np.arange(1, len(P) + 1), P


# %% Panel (a): variogramas teóricos normalizados por el sill
def panel_a(fig, gs):
    ax = fig.add_subplot(gs)
    x = np.linspace(0, X_MAX_A, 1201)
    for v in (1, 2, 3):
        ax.axvline(v, color="0.88", lw=LW_REF, zorder=0)
    ax.axhline(1, color=estilo.GRIS, lw=LW_REF, zorder=0)
    ax.plot(x, 1 - np.exp(-x), color="0.45", ls=":", lw=LW_CURVA, label="Poissonian reset")
    ax.plot(x, np.where(x < 1, x * (2 - x), 1.0), color="0.45", ls="-.", lw=LW_CURVA,
            label="periodic reset")
    fija, azar = variogramas_ciclo(x * T)
    ax.plot(x, azar, color="k", ls="--", lw=LW_CURVA, label="random direction")
    ax.plot(x, fija, color=AZUL, ls="-", lw=LW_CURVA, label="fixed direction")
    k, P = potencias_fourier()
    chi = np.exp(-2 * np.pi ** 2 * k ** 2 * CV_MODELO ** 2)
    osc = (P[None, :] * chi[None, :] ** x[:, None] * np.cos(2 * np.pi * k[None, :] * x[:, None])).sum(1)
    fija_cv = 1 - osc / P.sum()
    ax.plot(x, fija_cv, color=AZUL, ls="-", lw=LW_TENUE, alpha=ALFA_TENUE,
            label=rf"fixed, $\mathrm{{CV}} = {CV_MODELO}$")
    i1 = np.argmin(np.abs(x - 1))
    f_osc = (P * chi).sum() / P.sum()
    print(f"(a) perfil d = {D_IDA}, h = {H_SITIO:g}, r = {R_NIDO:g}, T = {T}; dirección fija en Δ = T: "
          f"{fija[i1]:.4f}; con CV {CV_MODELO}: {fija_cv[i1]:.4f} (1 − F_osc del perfil continuo, "
          f"F_osc = {f_osc:.3f}); máximo de la dirección fija {fija.max():.3f} en Δ/T = {x[np.argmax(fija)]:.3f}; "
          f"dirección al azar monótona: {bool(np.all(np.diff(azar) >= -1e-12))}")
    ax.set_xlim(0, X_MAX_A)
    ax.set_ylim(*Y_LIM_A)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel(r"$\Delta/T$")
    ax.set_ylabel(r"$\gamma(\Delta)/\operatorname{Var}(\mathbf r)$")
    return ax


# %% Panel (b): F_osc frente a CV (predictor armónico, objetivo puntual)
def fosc_cerrada(perfil, cv):
    """F_osc = Σ P_k χ_k / Σ P_k, χ_k = e^{−2π²k²CV²}, con P_k de outputs/teoria/coef_fourier.csv."""
    g = coef[(coef.perfil == perfil) & (coef.objetivo == "puntual")]
    return float((g.P_k * np.exp(-2 * np.pi ** 2 * g.k ** 2 * cv ** 2)).sum() / g.P_k.sum())


def panel_b(fig, gs):
    ax = fig.add_subplot(gs)
    cv_vis = 1 / (2 * np.pi)
    ax.axvline(cv_vis, color="0.85", lw=LW_REF, zorder=0)
    ax.text(cv_vis + 0.006, POS_CV_VIS, r"$1/(2\pi)$", transform=ax.get_xaxis_transform(),
            ha="left", va="center", color="0.45", fontsize=plt.rcParams["xtick.labelsize"])
    estilos = [("apis_instant", AZUL, "-", "instantaneous loading"),
               ("apis_incremental", AZUL, "--", "incremental loading"),
               ("bombus", estilo.CAMPO["bumblebee"]["color"], "-", "_bumblebee profile")]
    pu = fosc[fosc.objetivo == "puntual"]
    for perfil, col, ls, rot in estilos:
        g = pu[pu.perfil == perfil].sort_values("cv")
        ax.plot(g.cv, g.F_osc_armonico, color=col, ls=ls, lw=LW_CURVA, label=rot)
    g = pu[pu.perfil == "apis_instant"].sort_values("cv")
    ax.plot(g.cv, g.A, color="k", ls=":", lw=LW_CURVA, label=r"first harmonic $A$")
    for perfil, (cv, esperado) in CV_PUNTOS.items():
        f = fosc_cerrada(perfil, cv)
        assert round(f, 3) == esperado, (perfil, f, esperado)
        print(f"(b) {perfil}: CV {cv}, F_osc armónico (forma cerrada sobre coef_fourier.csv) {f:.4f} "
              f"→ {esperado}")
        ax.plot([cv], [f], ls="none", marker="o", ms=MS_PUNTO, mfc=AZUL, mec="white", mew=1.2, zorder=5)
    print(f"(b) bombus, CV 0.24: F_osc armónico (forma cerrada) {fosc_cerrada('bombus', 0.24):.4f}")
    ax.set_xlim(0, X_MAX_B)
    ax.set_ylim(*Y_LIM_B)
    ax.set_xticks(np.arange(0, X_MAX_B + 1e-9, 0.1))
    ax.set_xlabel(r"$\mathrm{CV}$")
    ax.set_ylabel(r"$F_\mathrm{osc}$")
    ax.text(*POS_BOMBUS, "bumblebee", ha="left", va="center",
            color=estilo.CAMPO["bumblebee"]["color"], fontsize=plt.rcParams["legend.fontsize"])
    return ax


# %% Panel (c): factores de la envolvente
def panel_c(fig, gs):
    ax = fig.add_subplot(gs)
    x = np.linspace(0, X_MAX_C, 801)
    fase = np.exp(-2 * np.pi ** 2 * CV_MODELO ** 2 * x)
    parche = LAMBDA_ILUS ** x
    hetero = np.exp(-2 * np.pi ** 2 * CV_B_ILUS ** 2 * x ** 2)
    ax.plot(x, fase, color="0.3", ls="-", lw=LW_CURVA, label="phase diffusion")
    ax.plot(x, parche, color="0.5", ls="-.", lw=LW_CURVA, label="patch switching")
    ax.plot(x, hetero, color="0.5", ls="--", lw=LW_CURVA, label="fixed heterogeneity")
    ax.plot(x, fase * parche * hetero, color="k", ls="-", lw=LW_PRODUCTO, label="product")
    for v in (8,):
        k = np.argmin(np.abs(x - v))
        print(f"(c) en Δ/T̄ = {v}: fase {fase[k]:.4f}, parche {parche[k]:.4f}, heterogeneidad "
              f"{hetero[k]:.2e}, producto {fase[k] * parche[k] * hetero[k]:.2e}")
    ax.set_yscale("log")
    ax.set_ylim(*Y_LIM_C)
    log_decimal(ax, [0.001, 0.01, 0.1, 1], lambda m: f"{m:g}")
    ax.set_xlim(0, X_MAX_C)
    ax.set_xticks(range(0, 9, 2))
    ax.set_xlabel(r"$\Delta/\bar T$")
    ax.set_ylabel(r"envelope factor $E(\Delta)$")
    return ax


# %% Ensamblado y guardado
def main():
    fig = plt.figure(figsize=(estilo.ANCHO_2COL, ALTO))
    gs = fig.add_gridspec(1, 3, **MARGENES, **ESPACIO)
    ax_a = panel_a(fig, gs[0, 0])
    ax_b = panel_b(fig, gs[0, 1])
    ax_c = panel_c(fig, gs[0, 2])
    y = max(a.get_position().y1 for a in (ax_a, ax_b, ax_c)) + 0.02
    for ax, letra in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")]:
        estilo.rotulo(ax, letra, y=y)
    for ax, letra in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")]:      # después de los rótulos (estilo.rotulo)
        ncol, loc, x = POS_LEYENDA[letra]
        ax.legend(loc=loc, bbox_to_anchor=(x, Y_LEYENDA), ncol=ncol, **LEYENDA)

    pdf, png = estilo.guardar(fig, "fig2")
    print(f"escrito: {pdf}\nescrito: {png}")
    return fig


if __name__ == "__main__":
    main()
