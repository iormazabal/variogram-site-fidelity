"""
posiciones.py — codificación sin pérdida de las trayectorias en pasos (formato `pasos-v1`).

En la retícula de 8 vecinos, cada abeja se mueve a lo sumo una celda por paso en cada
coordenada: (dx, dy) ∈ {−1, 0, 1}², nueve movimientos, incluido quedarse. La trayectoria de la
abeja i es entonces su posición inicial más un código de 0 a 8 por paso:

    código = 3·(dx + 1) + (dy + 1)         (4 = quedarse en la celda)

    código:  0        1        2        3        4       5        6        7        8
    (dx,dy): (−1,−1)  (−1, 0)  (−1, 1)  ( 0,−1)  (0, 0)  ( 0, 1)  ( 1,−1)  ( 1, 0)  ( 1, 1)

Reconstrucción exacta: r_i(t) = r_i(0) + Σ_{s=1..t} MOVIMIENTOS[código_i(s)], en el dtype
original (int16 o int32). **Si algún paso supera una celda** (un cambio futuro del modelo o de
un control que teletransporte a una abeja), `codificar` lanza `PasoNoCodificable`: nunca se
codifica en silencio.

Claves en el .npz (versión del formato en `posiciones_formato`):
- `posiciones_formato` = "pasos-v1";
- `posiciones_inicio`: (N, 2), posiciones en t = 0, en el dtype original;
- `posiciones_pasos`: los códigos (T, N) uint8, comprimidos con zstd (nivel `NIVEL_ZSTD`) y
  guardados como un arreglo uint8 de bytes;
- `posiciones_forma`: (T + 1, N, 2); `posiciones_tipo`: "int16" o "int32" (dtype original);
- `posiciones_movimientos`: la tabla (9, 2) de arriba, para que el archivo se lea solo.

Lectura: `analysis.io.leer_npz` (el único lector del análisis), que devuelve `all_positions`
idéntico (valores y dtype) al formato anterior, y sigue leyendo los archivos con
`all_positions` explícito (piloto v2.1 y anteriores).
"""

import numpy as np

FORMATO = "pasos-v1"
CLAVES = ("posiciones_formato", "posiciones_inicio", "posiciones_pasos", "posiciones_forma", "posiciones_tipo",
          "posiciones_movimientos")
NIVEL_ZSTD = 10
MOVIMIENTOS = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=np.int8)   # (9, 2)


class PasoNoCodificable(ValueError):
    """Un paso de alguna abeja supera una celda en alguna coordenada."""


def codigos(X: np.ndarray) -> np.ndarray:
    """(T + 1, N, 2) enteros → (T, N) uint8 con el código de cada paso. Error si |dx| o
    |dy| > 1 en algún paso."""
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[-1] != 2 or not np.issubdtype(X.dtype, np.integer):
        raise ValueError("X debe ser un arreglo entero (T + 1, N, 2)")
    d = np.diff(X.astype(np.int32), axis=0)
    malo = np.abs(d).max(axis=-1) > 1
    if malo.any():
        t, i = np.argwhere(malo)[0]
        raise PasoNoCodificable(f"la abeja {i} se mueve {tuple(d[t, i])} entre t = {t} y t = {t + 1}: "
                                f"{int(malo.sum())} paso(s) de más de una celda; no se codifica")
    return (3 * (d[..., 0] + 1) + (d[..., 1] + 1)).astype(np.uint8)


def decodificar_codigos(inicio: np.ndarray, pasos: np.ndarray, dtype) -> np.ndarray:
    """Inversa de `codigos`: (N, 2) y (T, N) → (T + 1, N, 2) en `dtype`."""
    pasos = np.asarray(pasos)
    if pasos.size and pasos.max() > 8:
        raise ValueError("código de paso fuera de 0..8")
    X = np.empty((pasos.shape[0] + 1,) + np.shape(inicio), dtype=dtype)
    X[0] = inicio
    np.cumsum(MOVIMIENTOS[pasos], axis=0, dtype=dtype, out=X[1:])
    X[1:] += np.asarray(inicio, dtype=dtype)
    return X


def codificar(X: np.ndarray) -> dict:
    """Claves `posiciones_*` del .npz para la trayectoria X (ver el docstring del módulo)."""
    import zstandard
    X = np.asarray(X)
    c = codigos(X)
    comp = zstandard.ZstdCompressor(level=NIVEL_ZSTD).compress(np.ascontiguousarray(c).tobytes())
    return {"posiciones_formato": np.array(FORMATO), "posiciones_inicio": np.array(X[0]),
            "posiciones_pasos": np.frombuffer(comp, dtype=np.uint8),
            "posiciones_forma": np.array(X.shape, dtype=np.int64), "posiciones_tipo": np.array(str(X.dtype)),
            "posiciones_movimientos": MOVIMIENTOS}


def decodificar(d) -> np.ndarray:
    """`all_positions` desde las claves `posiciones_*` (un dict o un NpzFile)."""
    import zstandard
    fmt = str(d["posiciones_formato"])
    if fmt != FORMATO:
        raise ValueError(f"formato de posiciones desconocido: {fmt!r}")
    if not np.array_equal(d["posiciones_movimientos"], MOVIMIENTOS):
        raise ValueError("la tabla de movimientos del archivo no es la de pasos-v1")
    forma = tuple(int(v) for v in d["posiciones_forma"])
    raw = zstandard.ZstdDecompressor().decompress(np.asarray(d["posiciones_pasos"]).tobytes(),
                                                  max_output_size=(forma[0] - 1) * forma[1])
    pasos = np.frombuffer(raw, dtype=np.uint8).reshape(forma[0] - 1, forma[1])
    return decodificar_codigos(d["posiciones_inicio"], pasos, np.dtype(str(d["posiciones_tipo"])))
