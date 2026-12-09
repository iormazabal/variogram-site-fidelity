"""
headless.py

Todas las funciones `plot_*` de `temporal_func.py` / `spatial_func.py` /
`spa_temp_func.py` terminan llamando a `plt.show()` (están pensadas para uso
interactivo en notebook). Para poder correrlas automáticamente sobre muchas
réplicas y escenarios sin supervisión, necesitamos que en vez de mostrar la
figura, la guarden a un archivo.

En vez de editar las ~35 funciones una por una (mucho riesgo de introducir un
error en código que ya revisamos y confiamos), interceptamos `plt.show()`
temporalmente: mientras se usa `save_instead_of_show`, la llamada a
`plt.show()` que hace la función de turno guarda la figura actualmente activa
en el archivo indicado, y la cierra (para no acumular figuras en memoria).
Ninguna función de `analysis/` necesita saber que esto está pasando.
"""

from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt


@contextmanager
def save_instead_of_show(path, dpi: int = 150):
    """Mientras el bloque `with` está activo, plt.show() guarda a `path` en
    vez de mostrar la figura. Restaura el comportamiento normal al salir."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    original_show = plt.show

    def _fake_show(*args, **kwargs):
        fig = plt.gcf()
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    plt.show = _fake_show
    try:
        yield path
    finally:
        plt.show = original_show


@contextmanager
def no_show():
    """Como save_instead_of_show, pero simplemente descarta la figura (para
    cuando solo interesa el resultado numérico de una función plot_*, no la
    imagen). Útil, por ejemplo, al correr muchas réplicas donde no queremos
    guardar una figura por réplica, solo los números."""
    original_show = plt.show

    def _discard_show(*args, **kwargs):
        plt.close(plt.gcf())

    plt.show = _discard_show
    try:
        yield
    finally:
        plt.show = original_show
