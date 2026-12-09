"""
geometry.py

Utilidades geométricas puras, sin dependencia de Bee/Hive/Map: el algoritmo de
Bresenham (usado para el vuelo en línea recta, tanto al volver al nido como al ir
directo a un parche conocido) y las 8 direcciones del random walk.
"""

import numpy as np

# Las 8 direcciones posibles del random walk (incluye diagonales).
DIRECTIONS_8 = np.array(
    [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]
)


def bresenham(x1: int, y1: int, x2: int, y2: int):
    """
    Algoritmo de Bresenham: devuelve la lista de puntos (enteros) que conectan
    (x1, y1) con (x2, y2) en línea recta discreta. El primer punto de la lista es
    (x1, y1) y el último es siempre (x2, y2).
    """
    points = []
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1

    if dx > dy:
        p = 2 * dy - dx
        x, y = x1, y1
        while True:
            points.append((x, y))
            if x == x2 and y == y2:
                break
            if p >= 0:
                y += sy
                p -= 2 * dx
            x += sx
            p += 2 * dy
    else:
        p = 2 * dx - dy
        x, y = x1, y1
        while True:
            points.append((x, y))
            if x == x2 and y == y2:
                break
            if p >= 0:
                x += sx
                p -= 2 * dy
            y += sy
            p += 2 * dx

    return points
