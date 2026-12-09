"""
exchangeable.py — nulo de individuo intercambiable, construido a partir de
las trayectorias. No toca `model/`.

D′_i, Φ_i y R₁,i miden recurrencia direccional individual; se atribuyen a memoria solo
frente a este nulo: el destino de cada viaje se sortea de la distribución de destinos de la
colonia en la misma ventana.

**Construcción.** En la geometría simétrica (`geometria_parches="simetrica"`, centros
(±c, ±c)), la rotación de k·90° alrededor del nido (en el origen) lleva cada parche a otro,
celda por celda (`rotation_is_exact`). Para cada viaje de cada abeja:

1. destino del viaje = `forage_patch` si ≥ 0; si no, `target_patch` si ≥ 0 (viaje informado
   que no recolectó); si no, sin destino (búsqueda sin información fallida);
2. se sortea un parche j ~ w, con w el reparto de la colonia en la ventana: fracción de los
   viajes con destino que **salen** en la ventana, por parche (`colony_allocation`);
3. se rota el tramo completo del viaje, [salida, salida siguiente) (ida, estadía, vuelta y
   estadía en el nido), por k = cuadrante(j) − cuadrante(destino) cuartos de vuelta;
4. viajes sin destino: rotación uniforme k ∈ {0..3} (`sin_destino="uniforme"`, por defecto:
   conserva la isotropía de la búsqueda) o sin rotar (`"sin_rotar"`). Los pasos anteriores a
   la primera salida registrada de la abeja no se rotan.

Se conservan exactamente las duraciones, las estadías y la forma de cada viaje; solo
cambia la dirección. Con w uniforme coincide en distribución con `C-a` (parche al azar en
cada viaje); con w = (1, 0, 0, 0) y abejas fieles al parche 0, es la trayectoria original.

**Declaración:** con la geometría `legacy` (parches [c − 3, c + 4], asimétricos respecto del
nido) la rotación **no** lleva un parche sobre otro, así que el sustituto solo vale con
geometría simétrica; `exchangeable_null` lo verifica si se le pasan las celdas de los
parches (`patch_cells`) y aborta si la rotación no es exacta.
"""

from typing import Optional, Sequence

import numpy as np
import pandas as pd

# rotaciones de k·90° en sentido antihorario: (x, y) → R_k (x, y)
ROT = np.array([[[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]]])


def quadrant(center) -> int:
    """Cuadrante de un centro fuera de los ejes en orden antihorario: (+,+) 0, (−,+) 1,
    (−,−) 2, (+,−) 3."""
    x, y = center
    if x == 0 or y == 0:
        raise ValueError("el centro debe estar fuera de los ejes")
    return {(True, True): 0, (False, True): 1, (False, False): 2, (True, False): 3}[(x > 0, y > 0)]


def rotate(xy, k) -> np.ndarray:
    """Rota puntos (..., 2) por k cuartos de vuelta (k escalar o por punto) alrededor del origen."""
    xy = np.asarray(xy)
    k = np.broadcast_to(np.asarray(k) % 4, xy.shape[:-1])
    return np.einsum("...ij,...j->...i", ROT[k], xy).astype(xy.dtype)


def rotation_is_exact(patch_cells: Sequence, centers: Sequence) -> bool:
    """True si, para todo parche j y todo k, rotar sus celdas k cuartos da exactamente las
    celdas del parche del cuadrante q_j + k."""
    q = [quadrant(c) for c in centers]
    if sorted(q) != [0, 1, 2, 3]:
        return False
    sets = {q[j]: {tuple(map(int, c)) for c in patch_cells[j]} for j in range(len(centers))}
    for j in range(len(centers)):
        cells = np.asarray(list(patch_cells[j]), np.int64)
        for k in range(1, 4):
            if {tuple(map(int, c)) for c in rotate(cells, k)} != sets[(q[j] + k) % 4]:
                return False
    return True


def trip_destination(trips: pd.DataFrame) -> np.ndarray:
    """Destino de cada viaje (índice de parche o −1), ver el docstring del módulo."""
    fp = trips["forage_patch"].to_numpy() if "forage_patch" in trips else np.full(len(trips), -1)
    tp = trips["target_patch"].to_numpy() if "target_patch" in trips else np.full(len(trips), -1)
    return np.where(fp >= 0, fp, np.where(tp >= 0, tp, -1)).astype(np.int64)


def colony_allocation(trips: pd.DataFrame, t0: int, t1: int, n_patches: int = 4) -> np.ndarray:
    """w: fracción de los viajes con destino que salen en [t0, t1), por parche."""
    t = pd.DataFrame(trips)
    dest = trip_destination(t)
    sel = (t.start.to_numpy() >= t0) & (t.start.to_numpy() < t1) & (dest >= 0)
    cnt = np.bincount(dest[sel], minlength=n_patches).astype(float)
    if cnt.sum() == 0:
        raise ValueError("no hay viajes con destino en la ventana")
    return cnt / cnt.sum()


def exchangeable_null(positions, trips: pd.DataFrame, rng, centers: Sequence, t0: int = 0,
                      window: Optional[int] = None, w: Optional[Sequence[float]] = None,
                      bees: Optional[Sequence[int]] = None, sin_destino: str = "uniforme",
                      patch_cells: Optional[Sequence] = None) -> dict:
    """Nulo de individuo intercambiable sobre la ventana [t0, t0+W) de `positions` (T, N, 2)
    (nido en el origen). `trips`: tabla del registro (bee, start, forage_patch,
    target_patch) con tiempos absolutos (mismo origen que `positions`); `bees` mapea las
    columnas a índices de abeja (submuestra). w: reparto a usar (por defecto, el de la
    colonia en la ventana). Devuelve {X (W, N, 2), w, viajes (bee, start, destino,
    destino_nulo, k)}."""
    if sin_destino not in ("uniforme", "sin_rotar"):
        raise ValueError("sin_destino debe ser 'uniforme' o 'sin_rotar'")
    if patch_cells is not None and not rotation_is_exact(patch_cells, centers):
        raise ValueError("la rotación de 90° no lleva cada parche a otro (geometría no simétrica)")
    x = np.asarray(positions)
    W = x.shape[0] - t0 if window is None else window
    X = np.array(x[t0:t0 + W])
    N = X.shape[1]
    ids = np.arange(N) if bees is None else np.asarray(bees)
    t = pd.DataFrame(trips).sort_values(["bee", "start"])
    t = t[t.bee.isin(ids)]
    w = colony_allocation(t, t0, t0 + W, len(centers)) if w is None else np.asarray(w, float)
    q = np.array([quadrant(c) for c in centers])
    dest = trip_destination(t)
    draw = rng.choice(len(centers), size=len(t), p=w / w.sum())
    k = np.where(dest >= 0, q[draw] - q[np.maximum(dest, 0)], 0) % 4
    if sin_destino == "uniforme":
        free = dest < 0
        k[free] = rng.integers(0, 4, int(free.sum()))
    tab = pd.DataFrame({"bee": t.bee.to_numpy(), "start": t.start.to_numpy(), "destino": dest,
                        "destino_nulo": np.where(dest >= 0, draw, -1), "k": k})
    # tramo de cada viaje: [salida, salida siguiente de la misma abeja) ∩ [0, W); la tabla
    # está ordenada por (abeja, salida), así que los tramos de una abeja no se solapan
    col = pd.Series(np.arange(N), index=ids).reindex(tab.bee.to_numpy()).to_numpy()
    s = tab.start.to_numpy(np.int64) - t0
    last = np.append(tab.bee.to_numpy()[1:] != tab.bee.to_numpy()[:-1], True)
    e = np.where(last, np.iinfo(np.int64).max, np.append(s[1:], 0))
    lo, hi = np.clip(s, 0, W), np.clip(e, 0, W)
    sel = (hi > lo) & (k != 0)
    n = (hi - lo)[sel]
    ks = np.zeros((W, N), np.int64)
    if n.size:
        off = np.repeat(np.cumsum(n) - n, n)
        ks[np.repeat(lo[sel], n) + np.arange(n.sum()) - off, np.repeat(col[sel], n)] = np.repeat(k[sel], n)
    for kk in (1, 2, 3):
        m = ks == kk
        if m.any():
            X[m] = rotate(X[m], kk)
    return {"X": X, "w": w, "viajes": tab}
