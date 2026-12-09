# %% [markdown]
# # Figura 1 del artículo 1: esquema del modelo
#
# Solo lee `outputs/prod_v2.1/agregacion/fig1/` (fragmentos de trayectorias de producción v2.1, ver su
# README); no recalcula nada a partir de las posiciones crudas.
#
# - (a) Espacio y viajes: retícula en ±15 celdas; los cuatro parches (envolvente de sus celdas en
#   `geometria.csv`) y el nido. Fragmento A (R∞-I1, instant, réplica 0, abeja 553): 4 viajes informados
#   por los centros de celda, con sus celdas de destino. Fragmento B (R∞-I0, instant, réplica 0, abeja
#   152): 3 búsquedas fallidas, con sus puntos de giro. Puntas de flecha: ida y vuelta del ciclo 0 de A,
#   y vuelta de cada viaje de B.
# - (b) El ciclo: ρ(t) = √(x² + y²) del fragmento A, t relativo a su inicio. Tramos del ciclo 0
#   rotulados por estado junto a la curva (terminologia.md §2): searching informed → outbound flight;
#   foraging → at patch; returning → return flight; resting + deciding → at nest. Períodos T de
#   `ciclos_A.csv` (start → start_siguiente). El script comprueba que ningún rótulo toque la curva ni
#   otro rótulo.
#
# Uso desde la terminal (cualquier carpeta): `python figuras/scripts/fig1.py`

# %% Parámetros de ajuste manual
ALTO = 7.0                     # alto de la figura al 2×, en pulgadas (ancho: estilo.ANCHO_2COL)
# Ejes en pulgadas al 2× (x0, y0, ancho, alto); (a) cuadrado y (b) a la misma altura
CAJA_A = (0.75, 1.40, 5.2, 5.2)
CAJA_B = (6.95, 1.40, 5.5, 5.2)
Y_ROTULOS = 0.960              # altura (fracción de figura) de los rótulos (a) y (b)

LIM_A = 15.5                   # (a): ±LIM_A celdas
MARCAS_A = [-10, 0, 10]
LW_TRAY = 1.6
ALFA_A = 0.65
ALFA_B = 0.75
MS_DESTINO = 7
MS_GIRO = 8
MS_NIDO = 12
FLECHA_A = dict(arrowstyle="-|>", mutation_scale=17, lw=0)
FLECHA_B = dict(arrowstyle="-|>", mutation_scale=26, lw=0)   # búsquedas: segmentos de un paso
LEYENDA_A = dict(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, handlelength=2.0,
                 columnspacing=1.2, labelspacing=0.3)
POS_NIDO = (4.0, 2.6)          # rótulo "nest" (x, y en celdas; ha="left", va="center"), con guía hacia el
                               # nido; en la zona libre a la derecha (cerca del nido tapaba trayectorias)
POS_PARCHE = (9.5, 14.2)       # rótulo "patch" (centro, celdas): sobre el parche (+, +)

X_LIM_B = (-21, 115)           # (b): margen a la izquierda de t = 0 para el rótulo de la subida
Y_LIM_B = (-4.7, 19.6)
Y_T = -3.3                     # altura de las flechas dobles de los períodos
# Rótulos de los tramos del ciclo 0: (x, y, ha, va), en (t, ρ)
ROTULOS_B = {"outbound\nflight": (6.2, 10.6, "right", "center"),
             "at patch": (12.5, 16.0, "center", "bottom"),
             "return\nflight": (20.2, 10.6, "left", "center"),
             "at nest": (27.5, -0.5, "center", "top")}
TRAMO = {"outbound\nflight": "outbound flight", "at patch": "at patch",
         "return\nflight": "return flight", "at nest": "at nest"}
HOLGURA_B = 0.04               # separación mínima (pulgadas al 2×) entre rótulos, y de rótulo a curva
ALFA_BANDA = 0.13
GRIS_BANDA = {"outbound flight": "#0072B2", "at patch": "#E69F00", "return flight": "#0072B2",
              "at nest": "0.45"}

# %% Importación y lectura de datos
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

import estilo

F1 = estilo.OUTPUTS / "prod_v2.1" / "agregacion" / "fig1"
A = pd.read_csv(F1 / "fragmento_A_I1.csv")
B = pd.read_csv(F1 / "fragmento_B_I0.csv")
cA = pd.read_csv(F1 / "ciclos_A.csv")
cB = pd.read_csv(F1 / "ciclos_B.csv")
geo = pd.read_csv(F1 / "geometria.csv")

AZUL = estilo.ESC["Rinf-I1"]["color"]
NEGRO = estilo.ESC["Rinf-I0"]["color"]
FS_TXT = plt.rcParams["legend.fontsize"]         # 18 pt al 2× → 9 pt efectivos

ESTADO_A_TRAMO = {"searching informed": "outbound flight", "foraging": "at patch",
                  "returning": "return flight", "resting": "at nest", "deciding": "at nest"}
assert set(A.estado) <= set(ESTADO_A_TRAMO), set(A.estado)
assert (cA["T"] == 2 * cA.d + 6).all() and len(cA) == 4 and len(cB) == 3
print(f"A: {len(A)} filas, t {A.t.min()}–{A.t.max()}, T = {cA['T'].tolist()}, d = {cA.d.tolist()}")
print(f"B: {len(B)} filas, t {B.t.min()}–{B.t.max()}, T = {cB['T'].tolist()}, giros "
      f"{list(zip(cB.giro_x, cB.giro_y))}")


def pulgadas(fig, caja):
    x0, y0, w, h = caja
    W, H = fig.get_size_inches()
    return [x0 / W, y0 / H, w / W, h / H]


def punta(ax, x, y, i, color, alpha, estilo_flecha):
    """Punta de flecha sobre el segmento (x[i], y[i]) → (x[i+1], y[i+1]), en su punto medio."""
    x0, y0, x1, y1 = x[i], y[i], x[i + 1], y[i + 1]
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = (x1 - x0) * 0.01, (y1 - y0) * 0.01
    ax.add_patch(FancyArrowPatch((xm - dx, ym - dy), (xm + dx, ym + dy), color=color, alpha=alpha,
                                 zorder=4, **estilo_flecha))


def puntos_del_viaje(df, ciclo):
    """Posiciones del ciclo sin repetir las estadías (polilínea por centros de celda)."""
    g = df[df.ciclo == ciclo]
    xy = g[["x", "y"]].to_numpy()
    keep = np.r_[True, np.any(np.diff(xy, axis=0) != 0, axis=1)]
    return g[keep]


# %% Panel (a): espacio y viajes
def panel_a(fig):
    ax = fig.add_axes(pulgadas(fig, CAJA_A))
    for p, g in geo[geo.tipo == "parche"].groupby("parche"):
        ax.add_patch(Rectangle((g.x.min() - 0.5, g.y.min() - 0.5), g.x.max() - g.x.min() + 1,
                               g.y.max() - g.y.min() + 1, facecolor="0.92", edgecolor="0.6", lw=1.0,
                               zorder=0))
    nido = geo[geo.tipo == "nido"].iloc[0]
    ax.plot([nido.x], [nido.y], ls="none", marker="h", ms=MS_NIDO, mfc="k", mec="white", mew=1.0,
            zorder=6)
    ax.annotate("nest", xy=(0, 0), xytext=POS_NIDO, ha="left", va="center", fontsize=FS_TXT,
                arrowprops=dict(arrowstyle="-", color="0.3", lw=1.0, shrinkA=1, shrinkB=7))
    ax.text(*POS_PARCHE, "patch", ha="center", va="bottom", fontsize=FS_TXT, color="0.35")

    for k in range(4):
        g = puntos_del_viaje(A, k)
        ax.plot(g.x, g.y, color=AZUL, lw=LW_TRAY, alpha=ALFA_A, zorder=2, solid_joinstyle="round")
        if k == 0:
            x, y, est = g.x.to_numpy(), g.y.to_numpy(), g.estado.to_numpy()
            ida = np.where(est == "searching informed")[0]
            vuelta = np.where(est == "returning")[0]
            punta(ax, x, y, ida[len(ida) // 2], AZUL, 1.0, FLECHA_A)
            punta(ax, x, y, vuelta[len(vuelta) // 2], AZUL, 1.0, FLECHA_A)
    ax.plot(cA.destino_x, cA.destino_y, ls="none", marker="o", ms=MS_DESTINO, mfc=AZUL, mec="white",
            mew=0.9, zorder=5)
    for k in range(3):
        g = puntos_del_viaje(B, k)
        ax.plot(g.x, g.y, color=NEGRO, lw=LW_TRAY, alpha=ALFA_B, zorder=3, solid_joinstyle="round")
        x, y, est = g.x.to_numpy(), g.y.to_numpy(), g.estado.to_numpy()
        vuelta = np.where(est == "returning")[0]
        vuelta = vuelta[vuelta < len(x) - 1]
        punta(ax, x, y, vuelta[len(vuelta) // 2], NEGRO, 1.0, FLECHA_B)
    ax.plot(cB.giro_x, cB.giro_y, ls="none", marker="^", ms=MS_GIRO, mfc=NEGRO, mec="white", mew=0.9,
            zorder=5)

    ax.set_xlim(-LIM_A, LIM_A)
    ax.set_ylim(-LIM_A, LIM_A)
    ax.set_aspect("equal")
    ax.set_xticks(MARCAS_A)
    ax.set_yticks(MARCAS_A)
    ax.leyenda = [Line2D([], [], color=AZUL, lw=LW_TRAY, label="private memory (4 cycles)"),
                  Line2D([], [], color=NEGRO, lw=LW_TRAY, label="no memory (3 search trips)"),
                  Line2D([], [], ls="none", marker="o", ms=MS_DESTINO, mfc=AZUL, mec="white", mew=0.9,
                         label="target cell"),
                  Line2D([], [], ls="none", marker="^", ms=MS_GIRO, mfc=NEGRO, mec="white", mew=0.9,
                         label="turning point")]
    return ax


# %% Panel (b): el ciclo
def panel_b(fig):
    ax = fig.add_axes(pulgadas(fig, CAJA_B))
    t = (A.t - A.t.iloc[0]).to_numpy()
    rho = np.hypot(A.x, A.y).to_numpy()
    ax.axhline(0, color=estilo.GRIS, lw=1.0, zorder=0)
    g0 = A[A.ciclo == 0]
    t0 = A.t.iloc[0]
    for tramo in ["outbound flight", "at patch", "return flight", "at nest"]:
        ts = g0.t[g0.estado.map(ESTADO_A_TRAMO) == tramo].to_numpy() - t0
        ax.axvspan(ts.min() - 0.5, ts.max() + 0.5, color=GRIS_BANDA[tramo], alpha=ALFA_BANDA, lw=0,
                   zorder=0)
        print(f"(b) {tramo}: pasos {ts.min()}–{ts.max()} del ciclo 0 ({len(ts)} pasos)")
    rotulos = [ax.text(x, y, txt, ha=ha, va=va, fontsize=FS_TXT, multialignment="center",
                       linespacing=1.1, zorder=4)
               for txt, (x, y, ha, va) in ROTULOS_B.items()]
    ax.plot(t, rho, color=AZUL, lw=2.2, zorder=3)
    for _, c in cA.iterrows():
        a, b = c.start - t0, c.start_siguiente - t0
        ax.annotate("", xy=(a, Y_T), xytext=(b, Y_T),
                    arrowprops=dict(arrowstyle="<|-|>", color="0.25", lw=1.2, mutation_scale=12,
                                    shrinkA=0, shrinkB=0))
        ax.text((a + b) / 2, Y_T, rf"$T={c['T']}$", ha="center", va="center", fontsize=FS_TXT,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=5)
    ax.set_xlim(*X_LIM_B)
    ax.set_ylim(*Y_LIM_B)
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel(r"$t$ (steps)")
    ax.set_ylabel(r"$\rho$ (cells)")
    comprobar_rotulos(fig, ax, rotulos, t, rho)
    print(f"(b) ρ máximo {rho.max():.2f}; ventana de {len(t)} pasos")
    return ax


def comprobar_rotulos(fig, ax, rotulos, t, rho):
    """Ningún rótulo de tramo toca la curva (densificada) ni otro rótulo, con HOLGURA_B de margen."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pad = HOLGURA_B * fig.dpi
    cajas = [x.get_window_extent(r).padded(pad) for x in rotulos]
    td = np.linspace(t.min(), t.max(), 20 * len(t))
    curva = ax.transData.transform(np.c_[td, np.interp(td, t, rho)])
    for x, caja in zip(rotulos, cajas):
        dentro = ((curva[:, 0] >= caja.x0) & (curva[:, 0] <= caja.x1) & (curva[:, 1] >= caja.y0)
                  & (curva[:, 1] <= caja.y1))
        cd = caja.transformed(ax.transData.inverted())
        assert not dentro.any(), (f"(b) el rótulo {x.get_text()!r} toca la curva (caja t "
                                  f"{cd.x0:.1f}–{cd.x1:.1f}, ρ {cd.y0:.1f}–{cd.y1:.1f})")
    for i in range(len(cajas)):
        for j in range(i + 1, len(cajas)):
            assert not cajas[i].overlaps(cajas[j]), \
                f"(b) se superponen {rotulos[i].get_text()!r} y {rotulos[j].get_text()!r}"
    print("(b) rótulos de los tramos: sin contacto con la curva ni entre sí")


# %% Ensamblado y guardado
def main():
    fig = plt.figure(figsize=(estilo.ANCHO_2COL, ALTO))
    ax_a = panel_a(fig)
    ax_b = panel_b(fig)
    estilo.rotulo(ax_a, "a", y=Y_ROTULOS)
    estilo.rotulo(ax_b, "b", y=Y_ROTULOS)
    ax_a.legend(handles=ax_a.leyenda, **LEYENDA_A)      # después de los rótulos (estilo.rotulo)
    pdf, png = estilo.guardar(fig, "fig1")
    print(f"escrito: {pdf}\nescrito: {png}")
    return fig


if __name__ == "__main__":
    main()
