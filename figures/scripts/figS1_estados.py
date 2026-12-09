# %% [markdown]
# # Figuras S1–S3 del suplemento del artículo 1: diagramas del ODD
#
# Diagramas esquemáticos, sin datos: no leen `outputs/`. Terminología del artículo (notas/terminologia.md).
# Tres figuras independientes, en tres archivos:
# - figS1_estados (S1.3): cambios de estado de un ciclo, de izquierda a derecha: «at nest»
#   (`resting` + `deciding`/`recruiting`), tres ramas (de arriba abajo: búsqueda sin información, gris; viaje
#   informado, azul; inspección, discontinua, solo en el diseño de inspección) que convergen en «return flight»
#   y vuelven al nido por abajo. Estados en rectángulos redondeados; condiciones en rombos; clave.
# - figS1_decision (S1.7.6): decisión en el nido, árbol cuyas hojas tienen el color y el trazo de las ramas de
#   la figura de estados; al pie, la definición de q y F.
# - figS1_deuda (S1.7.4): contabilidad de un ciclo informado, una columna por fase: deuda de vuelo y carga al
#   terminar la fase; intercambios con el parche y con el depósito de la colonia.
# Transiciones según la especificación del modelo, con la configuración de producción (destino disperso,
# presupuesto estricto, pizarra vigente). Los controles no se dibujan.
#
# Cada figura es un solo eje en pulgadas (al 2×): las coordenadas de abajo son pulgadas.
# Al guardar se verifica que ningún texto toque una flecha, una caja ajena u otro texto.
#
# Uso desde la terminal (cualquier carpeta): `python figuras/scripts/figS1_estados.py`

# %% Parámetros de ajuste manual
ALTO = {"estados": 5.95, "decision": 3.62, "deuda": 4.02}   # alto de cada figura al 2× (ancho: estilo.ANCHO_2COL)
LW_FLECHA = 2.0
LW_FINA = 1.2
MUTACION = 20                  # tamaño de la punta de flecha
HOLGURA = 0.03                 # separación mínima texto–línea en la verificación (pulgadas)

# %% Importación
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.transforms import Bbox

import estilo

AZUL = "#0072B2"
GRIS_BORDE = "0.3"
ESTILO_CAJA = {
    "azul": dict(fc="#D6E8F4", ec=AZUL, ls="-"),
    "gris": dict(fc="#EDEDED", ec=GRIS_BORDE, ls="-"),
    "disc": dict(fc="white", ec=GRIS_BORDE, ls=(0, (4, 2.5))),
}
COLOR_FLECHA = {"azul": AZUL, "gris": "0.35", "disc": "0.15", "neg": "0.15"}
FS_CAJA = plt.rcParams["font.size"]          # 19 pt al 2×
FS_ROT = plt.rcParams["legend.fontsize"]     # 18 pt al 2×

# %% Figura y utilidades
fig = ax = None
CAJAS, FLECHAS, TEXTOS = [], [], []   # para la verificación: (artista, contenedor o None)


def nueva_figura(nombre):
    """Abre una figura de ancho estilo.ANCHO_2COL y alto ALTO[nombre], con un eje en pulgadas."""
    global fig, ax
    fig = plt.figure(figsize=(estilo.ANCHO_2COL, ALTO[nombre]))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, estilo.ANCHO_2COL)
    ax.set_ylim(0, ALTO[nombre])
    ax.axis("off")
    for lista in (CAJAS, FLECHAS, TEXTOS):
        lista.clear()


def caja(x, y, w, h, texto, tipo="azul", fs=FS_CAJA):
    """Estado: rectángulo redondeado centrado en (x, y). Devuelve sus bordes."""
    st = ESTILO_CAJA[tipo]
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.16",
                       fc=st["fc"], ec=st["ec"], ls=st["ls"], lw=2.0, zorder=2)
    ax.add_patch(p)
    t = ax.text(x, y, texto, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.1)
    CAJAS.append(p)
    TEXTOS.append((t, p))
    return dict(o=x - w / 2, e=x + w / 2, s=y - h / 2, n=y + h / 2, x=x, y=y)


def rombo(x, y, w, h, texto, fs=FS_ROT):
    """Condición: rombo centrado en (x, y). Devuelve sus vértices."""
    p = Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], closed=True,
                fc="white", ec="0.15", lw=1.6, zorder=2)
    ax.add_patch(p)
    t = ax.text(x, y, texto, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.0)
    CAJAS.append(p)
    TEXTOS.append((t, p))
    return dict(o=x - w / 2, e=x + w / 2, s=y - h / 2, n=y + h / 2, x=x, y=y)


def flecha(puntos, tipo="neg", fina=False, punta=True):
    """Flecha poligonal por los puntos dados; tipo da color y trazo (disc = discontinua)."""
    lw = LW_FINA if fina else LW_FLECHA
    f = FancyArrowPatch(path=Path(puntos, [Path.MOVETO] + [Path.LINETO] * (len(puntos) - 1)),
                        arrowstyle="-|>" if punta else "-",
                        mutation_scale=MUTACION * (0.8 if fina else 1.0), lw=lw,
                        color=COLOR_FLECHA[tipo], ls=(0, (5, 3)) if tipo == "disc" else "-",
                        shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt", zorder=1)
    ax.add_patch(f)
    FLECHAS.append(f)
    return f


def rot(x, y, texto, ha="center", va="center", fs=FS_ROT, color="black", **kw):
    """Rótulo de una transición (debe quedar libre de flechas y cajas)."""
    t = ax.text(x, y, texto, ha=ha, va=va, fontsize=fs, color=color, zorder=3, linespacing=1.05, **kw)
    TEXTOS.append((t, None))
    return t


# %% Verificación: ningún texto toca flechas, cajas ajenas ni otros textos
def verificar():
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    problemas = []
    cajas_t = [(t, c, Bbox(inv.transform(t.get_window_extent(r)))) for t, c in TEXTOS]
    for t, c, bb in cajas_t:
        bbp = bb.expanded(1, 1).padded(HOLGURA)
        for f in FLECHAS:
            camino = f.get_path().transformed(f.get_transform()).transformed(inv)
            for pol in camino.to_polygons(closed_only=False):
                if Path(pol).intersects_bbox(bbp, filled=False):
                    problemas.append(f"texto «{t.get_text()}» toca una flecha")
                    break
        for p in CAJAS:
            if p is c:
                ext = Bbox(inv.transform(p.get_window_extent(r)))
                if not (ext.x0 <= bb.x0 and bb.x1 <= ext.x1 and ext.y0 <= bb.y0 and bb.y1 <= ext.y1):
                    problemas.append(f"texto «{t.get_text()}» se sale de su caja")
                continue
            contorno = p.get_path().transformed(p.get_transform()).transformed(inv)
            if contorno.intersects_bbox(bbp, filled=True):
                problemas.append(f"texto «{t.get_text()}» toca la caja de otro elemento")
    for i, (t1, _, b1) in enumerate(cajas_t):
        for t2, _, b2 in cajas_t[i + 1:]:
            if b1.overlaps(b2):
                problemas.append(f"textos «{t1.get_text()}» y «{t2.get_text()}» se tocan")
    fuera = [t.get_text() for t, _, b in cajas_t
             if b.x0 < 0 or b.y0 < 0 or b.x1 > estilo.ANCHO_2COL or b.y1 > ax.get_ylim()[1]]
    problemas += [f"texto «{s}» fuera de la figura" for s in fuera]
    return problemas


def cerrar(nombre):
    """Verifica la figura actual, avisa de cada problema y la guarda como figuras/figS1_<nombre>."""
    for p in verificar():
        print(f"AVISO ({nombre}):", p.replace("\n", " "))
    if __name__ == "__main__":
        for ruta in estilo.guardar(fig, f"figS1_{nombre}"):
            print(ruta)
    plt.close(fig)


# %% Figura de estados (S1.3): cambios de estado de un ciclo
nueva_figura("estados")
y0 = 0.1
YT, YM, YL = y0 + 4.65, y0 + 2.55, y0 + 1.15          # filas: búsqueda, informada, inspección
Y_ARR, Y_ABJ = y0 + 5.32, y0 + 0.46                  # tramos de «no» por arriba y por abajo
Y_VUELTA = y0 + 0.06                                 # flecha de vuelta al nido
BW, BH = 1.62, 0.84                                  # cajas de estado
RW, RH = 2.15, 1.08                                  # rombos
XN, X1, X2, XP, XR = 0.9, 4.1, 6.45, 8.85, 11.75     # columnas: nido, estado, rombo, at patch, return
DX = 0.32                                            # separación de dos flechas en un mismo lado

nido = caja(XN, YM, BW, BH, "at nest")
vuelta = caja(XR, YM, BW, BH, "return\nflight")
busq = caja(X1, YT, BW, BH, "uninformed\nsearch", "gris")
ida = caja(X1, YM, BW, BH, "outbound\nflight", "azul")
insp = caja(X1, YL, BW, BH, "inspection\ntrip", "disc")
r_busq = rombo(X2, YT, RW, RH, "patch\nfound?")
r_ida = rombo(X2, YM, RW, RH, "patch has\nresource?")
r_insp = rombo(X2, YL, RW, RH, "refilled?")
parche = caja(XP, YM, 1.42, BH, "at patch", "azul")

# Salidas del nido: arriba (búsqueda), derecha (informada), abajo (inspección)
flecha([(XN, nido["n"]), (XN, YT), (busq["o"], YT)], "gris")
rot((XN + busq["o"]) / 2, YT + 0.1, "otherwise", va="bottom")
flecha([(nido["e"], YM), (ida["o"], YM)], "azul")
rot((nido["e"] + ida["o"]) / 2, YM + 0.1, "keeps or\nadopts a patch", va="bottom")
flecha([(XN + DX, nido["s"]), (XN + DX, YL), (insp["o"], YL)], "disc")
rot((XN + DX + insp["o"]) / 2, YL + 0.1, "inspection\ndesign only", va="bottom")
# Estado → rombo
flecha([(busq["e"], YT), (r_busq["o"], YT)], "gris")
flecha([(ida["e"], YM), (r_ida["o"], YM)], "azul")
flecha([(insp["e"], YL), (r_insp["o"], YL)], "disc")
# Sí → at patch
xs = XP + 0.38
flecha([(r_busq["e"], YT), (xs, YT), (xs, parche["n"])], "gris")
rot(r_busq["e"] + 0.12, YT + 0.08, "yes", ha="left", va="bottom")
flecha([(r_ida["e"], YM), (parche["o"], YM)], "azul")
rot(r_ida["e"] + 0.06, YM + 0.13, "yes", ha="left", va="bottom")
flecha([(r_insp["e"], YL), (xs, YL), (xs, parche["s"])], "disc")
rot(r_insp["e"] + 0.12, YL + 0.08, "yes", ha="left", va="bottom")
# No → return flight (por arriba y por abajo)
flecha([(X2, r_busq["n"]), (X2, Y_ARR), (XR, Y_ARR), (XR, vuelta["n"])], "gris")
rot(X2 + 0.15, Y_ARR + 0.08, "no (budget spent)", ha="left", va="bottom")
flecha([(X2, r_insp["s"]), (X2, Y_ABJ), (XR - DX, Y_ABJ), (XR - DX, vuelta["s"])], "disc")
rot(X2 + 0.95, Y_ABJ + 0.08, "no (still empty)", ha="left", va="bottom")
# No (informada) y parche vaciado al cargar → búsqueda sin información (sube), con el presupuesto restante
Y_FINA = YM + 1.08
X_FINA = X1 + 0.35
xd = XP - 0.4
flecha([(X2, r_ida["n"]), (X2, Y_FINA), (X_FINA, Y_FINA), (X_FINA, busq["s"])], "gris", fina=True)
flecha([(xd, parche["n"]), (xd, Y_FINA), (X2, Y_FINA)], "gris", fina=True, punta=False)
rot(X2 - 0.1, (r_ida["n"] + Y_FINA) / 2, "no", ha="right")
rot(X_FINA + 0.12, Y_FINA + 0.08, "with the remaining budget", ha="left", va="bottom", fs=FS_ROT)
rot(xd - 0.12, Y_FINA - 0.08, "emptied\nwhile loading", ha="right", va="top", fs=FS_ROT)
# At patch → return flight
flecha([(parche["e"], YM), (vuelta["o"], YM)], "azul")
rot((parche["e"] + vuelta["o"]) / 2, YM + 0.1, r"full load ($F$)", va="bottom")
# Vuelta al nido, por abajo
flecha([(XR + DX, vuelta["s"]), (XR + DX, Y_VUELTA), (XN - DX, Y_VUELTA), (XN - DX, nido["s"])], "neg")
rot(3.4, Y_VUELTA + 0.08, "reaches the nest", va="bottom")
# Clave
xk, yk = 9.0, y0 + 5.6
pk = FancyBboxPatch((xk, yk - 0.13), 0.42, 0.26, boxstyle="round,pad=0,rounding_size=0.07",
                    fc="#EDEDED", ec=GRIS_BORDE, lw=1.4, zorder=2)
ax.add_patch(pk)
CAJAS.append(pk)
rot(xk + 0.52, yk, "state", ha="left")
xk2 = xk + 1.45
pr = Polygon([(xk2, yk), (xk2 + 0.21, yk + 0.15), (xk2 + 0.42, yk), (xk2 + 0.21, yk - 0.15)],
             closed=True, fc="white", ec="0.15", lw=1.3, zorder=2)
ax.add_patch(pr)
CAJAS.append(pr)
rot(xk2 + 0.52, yk, "condition", ha="left")

cerrar("estados")

# %% Figura de la decisión en el nido (S1.7.6): árbol de izquierda a derecha
nueva_figura("decision")
yb = 0.08
Y_INSP = yb + 3.05
d1 = rombo(1.1, yb + 1.8, 1.95, 0.95, "patch in\nmemory?")
d2 = rombo(3.6, yb + 2.55, 1.75, 0.75, "keep it?")
d3 = rombo(3.6, yb + 1.05, 2.75, 1.0, "advertisement\non the board?", fs=FS_ROT)
XH, WH, HH = 11.4, 1.8, 0.7
h_insp = caja(XH, Y_INSP, WH, HH, "inspection\ntrips", "disc", fs=FS_ROT)
h_inf = caja(XH, yb + 1.8, WH, HH, "informed\ntrip", "azul", fs=FS_ROT)
h_bus = caja(XH, yb + 0.6, WH, HH, "uninformed\nsearch", "gris", fs=FS_ROT)
XB = 10.05                                           # codo de las ramas hacia las hojas
# d1 sí → d2; rama de inspección desde el mismo sí
flecha([(d1["x"], d1["n"]), (d1["x"], d2["y"]), (d2["o"], d2["y"])], "neg")
rot(d1["x"] - 0.1, (d1["n"] + d2["y"]) / 2, "yes", ha="right")
flecha([(d1["x"], d2["y"]), (d1["x"], Y_INSP), (h_insp["o"], Y_INSP)], "disc")
rot(4.6, Y_INSP + 0.08, "inspection design only: its patch was depleted", ha="left", va="bottom",
    fs=FS_ROT)
# d1 no → d3
flecha([(d1["x"], d1["s"]), (d1["x"], d3["y"]), (d3["o"], d3["y"])], "neg")
rot(d1["x"] - 0.1, (d1["s"] + d3["y"]) / 2, "no", ha="right")
rot(0.1, d3["y"] - 0.16, "(with recruitment only)", ha="left", va="top", fs=FS_ROT)
# d2 sí → informado (y, con reclutamiento, anuncio); no → d3
flecha([(d2["e"], d2["y"]), (XB, d2["y"]), (XB, h_inf["y"] + 0.15), (h_inf["o"], h_inf["y"] + 0.15)],
       "azul")
rot(d2["e"] + 0.12, d2["y"] + 0.08, r"yes, with probability $q/F$", ha="left", va="bottom",
    fs=FS_ROT)
rot(d2["e"] + 0.12, d2["y"] - 0.08, "with recruitment, also advertises it\nwith probability $q/F$",
    ha="left", va="top", fs=FS_ROT)
flecha([(d2["x"], d2["s"]), (d2["x"], d3["n"])], "neg")
rot(d2["x"] + 0.1, (d2["s"] + d3["n"]) / 2, "no", ha="left")
# d3 sí → informado (adopta); no → búsqueda
flecha([(d3["e"], d3["y"]), (XB, d3["y"]), (XB, h_inf["y"] - 0.15), (h_inf["o"], h_inf["y"] - 0.15)],
       "azul")
rot(d3["e"] + 0.12, d3["y"] + 0.08, "yes: adopts one; each patch in\nproportion to its advertisements",
    ha="left", va="bottom", fs=FS_ROT)
Y_NO3 = yb + 0.45
flecha([(d3["x"], d3["s"]), (d3["x"], Y_NO3), (h_bus["o"], Y_NO3)], "gris")
rot(d3["x"] + 0.9, Y_NO3 + 0.08, "no", ha="left", va="bottom")
rot(0.1, yb + 0.02, r"$q$: load collected on the last visit to the patch; $F$: maximum load",
    ha="left", va="bottom", fs=FS_ROT)

cerrar("decision")

# %% Figura de la deuda de vuelo y la carga (S1.7.4): una columna por fase
nueva_figura("deuda")
yc = 0.08
FASES = ["outbound flight", "at patch", "return flight", "at nest"]
XC = [3.0, 5.55, 8.1, 10.65]                           # centros de las columnas
WF, HF = 2.05, 0.66
YF = yc + 3.1
for x, f in zip(XC, FASES):
    caja(x, YF, WF, HF, f, "azul", fs=FS_ROT)
for i in range(3):
    flecha([(XC[i] + WF / 2, YF), (XC[i + 1] - WF / 2, YF)], "azul")
# Clave, en la línea del título
xk, yk = 8.0, yc + 3.75
for j, (fc, ec, txt) in enumerate([("0.6", "0.3", "flight debt"), (AZUL, AZUL, "load")]):
    xx = xk + 2.0 * j
    r = Rectangle((xx, yk - 0.11), 0.22, 0.22, fc=fc, ec=ec, lw=1.2, zorder=2)
    ax.add_patch(r)
    CAJAS.append(r)
    rot(xx + 0.32, yk, txt, ha="left", fs=FS_ROT)
# Fila 2: deuda y carga al terminar cada fase, siempre en ese orden; vacía = contorno punteado
YB0 = yc + 1.8                     # línea de base de las barras
ALT = {"d": 0.42, "F": 0.58}
WBAR, SEP = 0.36, 0.1
valores = [("d", None), (None, "F"), ("d", "F"), (None, None)]
for x, (deuda, carga) in zip(XC, valores):
    base = Rectangle((x - WBAR - SEP / 2 - 0.1, YB0 - 0.012), 2 * WBAR + SEP + 0.2, 0.024,
                     fc="0.15", ec="none", zorder=2)
    ax.add_patch(base)
    CAJAS.append(base)
    for xx, v, h, fc, ec in [(x - SEP / 2 - WBAR, deuda, ALT["d"], "0.6", "0.3"),
                             (x + SEP / 2, carga, ALT["F"], AZUL, AZUL)]:
        if v is None:
            r = Rectangle((xx, YB0), WBAR, h, fc="none", ec="0.35", lw=1.1, ls=(0, (1.5, 1.5)), zorder=2)
        else:
            r = Rectangle((xx, YB0), WBAR, h, fc=fc, ec=ec, lw=1.2, zorder=2)
            rot(xx + WBAR / 2, YB0 + h + 0.04, rf"${v}$", va="bottom")
        ax.add_patch(r)
        CAJAS.append(r)
# Separadores de columnas (punteados finos), en la fila de las barras
for i in range(3):
    xm = (XC[i] + XC[i + 1]) / 2
    ax.plot([xm, xm], [YB0 - 0.15, YF - HF / 2 - 0.12], color="0.6", lw=0.9, ls=(0, (1.5, 2.5)),
            zorder=0)
# Fila 3: intercambios con el parche (bajo «at patch») y con el depósito (bajo «at nest»)
YR, HR = yc + 0.32, 0.6
Y_TOPE = YB0 - 0.1
res_p = caja(XC[1], YR, 1.5, HR, "patch", "gris", fs=FS_ROT)
xa = XC[1] - 0.4
flecha([(xa, res_p["n"]), (xa, Y_TOPE)], "neg")
rot(xa + 0.12, Y_TOPE - 0.08, r"$F+d$", ha="left", va="top")
rot(xa + 0.12, Y_TOPE - 0.42, r"pays the outbound debt, loads $F$", ha="left", va="top", fs=FS_ROT)
res_n = caja(XC[3], YR, 1.5, HR, "colony store", "gris", fs=FS_ROT)
xa1, xa2 = XC[3] - 0.45, XC[3] + 0.45
flecha([(xa1, Y_TOPE), (xa1, res_n["n"])], "neg")
rot(xa1 - 0.12, Y_TOPE - 0.08, r"$F$", ha="right", va="top")
rot(xa1 - 0.12, Y_TOPE - 0.42, "unloads $F$", ha="right", va="top", fs=FS_ROT)
flecha([(xa2, res_n["n"]), (xa2, Y_TOPE)], "neg")
rot(xa2 + 0.12, Y_TOPE - 0.08, r"$d$", ha="left", va="top")
rot(xa2 + 0.12, Y_TOPE - 0.42, "pays the\nreturn debt", ha="left", va="top", fs=FS_ROT)
# Rótulos de fila, a la izquierda
rot(0.1, YB0 + 0.3, "carried by the\nforager at the end\nof the phase", ha="left", fs=FS_ROT)
rot(0.1, YR, "resources\nexchanged", ha="left", fs=FS_ROT)
cerrar("deuda")
