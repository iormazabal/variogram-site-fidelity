"""Estilo común de las figuras del artículo 1.

Las figuras se dibujan al doble del tamaño final (2×) y se reducen a la mitad
al incrustarlas: etiquetas de 21 pt → 10.5 pt; números de ejes de 18 pt → 9 pt (subidos un ~20 %
el 2026-10-11; antes 18 → 9 y 15 → 7.5).

Convención de los scripts: un script por figura en figuras/scripts/, con celdas # %%
para abrirlo como notebook en VS Code o Jupyter; los parámetros de ajuste manual van al
inicio; los scripts solo leen outputs/. Cada script sigue funcionando desde la terminal
(python figN.py).

Uso:
    import estilo
    fig = plt.figure(figsize=(estilo.ANCHO_2COL, alto))
    ...
    estilo.guardar(fig, "fig3")
"""

import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Rutas: figuras/ junto a este script; outputs/ vía paths.py de la raíz (solo lectura)
SCRIPTS = Path(__file__).resolve().parent
FIGURAS = SCRIPTS.parent


def _detectar_raiz():
    """Raíz del proyecto: el primer directorio, subiendo desde este archivo, que contiene paths.py.

    paths.py existe en el repositorio y en el paquete de reproducción, y es lo que se importa
    a continuación; por eso es el marcador. La variable de entorno BEES_RAIZ fuerza otra raíz.
    """
    forzada = os.environ.get("BEES_RAIZ")
    if forzada:
        return Path(forzada).resolve()
    for d in SCRIPTS.parents:
        if (d / "paths.py").is_file():
            return d
    raise RuntimeError(f"No se encontró paths.py subiendo desde {SCRIPTS}; defina BEES_RAIZ")


RAIZ_REPO = _detectar_raiz()
sys.path.insert(0, str(RAIZ_REPO))
import paths  # noqa: E402

OUTPUTS = paths.OUTPUTS

# rcParams del autor, a escala 2×
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Computer Modern"], "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{bm}",
    "font.size": 19,
    "axes.titlesize": 23, "axes.labelsize": 21, "legend.fontsize": 18,
    "xtick.labelsize": 18, "ytick.labelsize": 18,
    "pdf.fonttype": 42,
    "axes.linewidth": 1.2, "lines.linewidth": 2.4,
    "xtick.major.width": 1.2, "ytick.major.width": 1.2,
    "xtick.minor.width": 0.9, "ytick.minor.width": 0.9,
    "legend.frameon": False,
})

# Anchos al 2×, en pulgadas: 2 × \textwidth del manuscrito (carta, márgenes de 1.1 in:
# \textwidth = 6.3 in = 16 cm). Doble columna 12.6 in (2 × 16 cm); una columna 6.3 in
# (2 × 8 cm). Con \includegraphics[width=\textwidth] la figura entra al 50 % exacto.
# Si producción lleva la figura a 17.5 cm (doble columna de la revista), solo se agranda:
# las letras quedan por encima de 10.5 pt y 9 pt.
ANCHO_1COL = 6.3
ANCHO_2COL = 12.6
ESCALA = 2.0
DPI_FINAL = 300

# Escenarios: nombre en inglés (notas/terminologia.md), color Okabe–Ito, línea y marcador
ESC = {
    "Rinf-I0": dict(nombre="no memory", color="#000000", ls=":", marker="o"),
    "Rinf-I1": dict(nombre="private memory", color="#0072B2", ls="-", marker="s"),
    "Rinf-I2": dict(nombre="recruitment", color="#009E73", ls=(0, (5, 1.5)), marker="^"),
    "C-a": dict(nombre="random-patch control", color="#D55E00", ls="--", marker="D"),
    "C-b": dict(nombre="Chebyshev-matched control", color="#E69F00",
                ls="-.", marker="v"),
    "C-b-E": dict(nombre="Euclidean-matched control", color="#CC79A7",
                  ls=(0, (3, 1, 1, 1, 1, 1)), marker="P"),
}
# Datos de campo (figura 6): color de marcador, de línea (fronteras) y de borde por conjunto. Los dos
# conjuntos de abeja melífera comparten color (mismo perfil de frontera) y se distinguen por el relleno:
# alimentador lleno con borde oscuro fino, entrada de la colmena hueco; Woodgate, wine de Paul Tol
# (los ocho de Okabe–Ito ya están ocupados)
CAMPO = {
    "feeder": dict(color="#56B4E9", linea="#56B4E9", borde="#1A1A1A", marker="o"),
    "hive_entrance": dict(color="none", linea="#56B4E9", borde="#56B4E9", marker="o"),
    "gannet": dict(color="#F0E442", linea="#C9B800", borde="#5A5A00", marker="s"),
    "bumblebee": dict(color="#882255", linea="#882255", borde="white", marker="D"),
}

# Intensidad de la heterogeneidad entre individuos (σ_B = 0, moderada, fuerte): tres tonos del azul
# de private memory (#0072B2 en el medio; mezcla al 50 % con blanco y con negro alrededor)
INTENSIDAD = {
    0: dict(nombre="none", color="#80B9D9", ls=":", marker="o"),
    1: dict(nombre="moderate", color="#0072B2", ls="--", marker="s"),
    2: dict(nombre="strong", color="#003959", ls="-", marker="^"),
}

# Viajes de inspección al parche agotado (n_insp): grises, más oscuros con más inspección, con
# marcador y línea propios (se lee en blanco y negro; no reutiliza colores de escenario)
INSPECCION = {
    0: dict(color="#A6A6A6", ls=":", marker="o"),
    3: dict(color="#8C8C8C", ls="-.", marker="s"),
    6: dict(color="#595959", ls="--", marker="D"),
    12: dict(color="#1A1A1A", ls="-", marker="v"),
}
GRIS = "0.55"


def rotulo(ax, letra, y=None, dx=0.0, dy=0.005):
    """Rótulo de panel "(a)" en cursiva, arriba a la izquierda, fuera del área de datos.

    Se ubica en coordenadas de figura, en el borde izquierdo de la caja del eje con sus
    rótulos (ylabel incluido) y encima de ella, para que no tape los datos. Llamar antes
    de agregar leyendas que sobresalgan del eje. y fija la altura (para alinear una fila).
    """
    fig = ax.figure
    fig.canvas.draw()
    caja = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(caja.x0 + dx, (caja.y1 + dy) if y is None else y, rf"(\textit{{{letra}}})",
             ha="left", va="bottom", fontsize=plt.rcParams["axes.labelsize"])


def subrotulo(ax, num, x=0.0, y=1.02):
    """Rótulo de subpanel "(i)", arriba a la izquierda del eje."""
    ax.text(x, y, f"({num})", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=plt.rcParams["font.size"])


def guardar(fig, nombre, carpeta=None):
    """Escribe <carpeta>/<nombre>.pdf (vectorial) y .png (300 dpi al tamaño final); por omisión, figuras/."""
    carpeta = FIGURAS if carpeta is None else Path(carpeta)
    fig.savefig(carpeta / f"{nombre}.pdf")
    fig.savefig(carpeta / f"{nombre}.png", dpi=DPI_FINAL * ESCALA)
    return carpeta / f"{nombre}.pdf", carpeta / f"{nombre}.png"
