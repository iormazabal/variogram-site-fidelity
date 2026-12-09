"""
msd_lag.py — M1 y M2 del encargo: MSD por lag promediado en el tiempo y ⟨r²(t)⟩ de ensemble.

Definición: para la abeja i y una ventana de W pasos que empieza en t0,

    δ²_i(Δ) = 1/(W−Δ) · Σ_{t=t0}^{t0+W−Δ−1} |r_i(t+Δ) − r_i(t)|²,

y MSD(Δ) = promedio de δ²_i(Δ) sobre las abejas. Versión vectorial (posición
completa) y radial (ρ = |r − origen|).

Implementación por FFT, O(W log W) por abeja, usando la descomposición
    Σ|r(t+Δ) − r(t)|² = Σ_{t<W−Δ} |r(t)|² + Σ_{t≥Δ} |r(t)|² − 2 Σ_{t<W−Δ} r(t)·r(t+Δ),
con los dos primeros términos por sumas acumuladas y la autocorrelación por FFT
con relleno de ceros (sin aliasing circular). `tamsd_direct` es la definición
literal, usada como referencia en las pruebas.

Funciones:
- `tamsd` (FFT) y `tamsd_direct` (literal): MSD vectorial o radial, por abeja o medio;
- `tamsd_windows`: el mismo MSD en ventanas de W pasos desplazadas `step`;
- `position_correlation`: Ĉ(Δ) = 1/(W−Δ) Σ r(t)·r(t+Δ), con la misma normalización, de
  modo que δ²(Δ) = a₋(Δ) + a₊(Δ) − 2Ĉ(Δ) exactamente (S1.2); `center=True` resta la
  posición media de cada abeja en la ventana (C → 0 a lags grandes);
- `plateau`: meseta = promedio del MSD en un rango de lags;
- `ensemble_r2` (M2): ⟨|r(t) − origen|²⟩ sobre abejas en cada instante absoluto.

No modifica ni reemplaza `temporal_func.fixed_window_msd`,
que usa otra definición de ventana.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


def _prepare(positions, t0: int, window: Optional[int], radial: bool, origin: Sequence[float]):
    x = np.asarray(positions)
    if x.ndim == 2:                      # (T, N) → una sola coordenada
        x = x[:, :, None]
    if x.ndim != 3:
        raise ValueError("positions debe tener forma (T, N, 2) o (T, N)")
    stop = x.shape[0] if window is None else t0 + window
    if t0 < 0 or stop > x.shape[0]:
        raise ValueError(f"ventana [{t0}, {stop}) fuera de rango (T={x.shape[0]})")
    x = x[t0:stop].astype(np.float64)
    if radial:
        x = np.linalg.norm(x - np.asarray(origin, dtype=np.float64), axis=-1)[:, :, None]
    return x


def tamsd(positions, max_lag: int, t0: int = 0, window: Optional[int] = None,
          radial: bool = False, origin: Sequence[float] = (0.0, 0.0),
          per_bee: bool = False, chunk: int = 128) -> np.ndarray:
    """MSD por lag para Δ = 0..max_lag, por FFT.

    positions: (T, N, 2) (o (T, N) para una serie escalar).
    Devuelve (max_lag+1,) promediado sobre abejas, o (max_lag+1, N) si per_bee.
    """
    x = _prepare(positions, t0, window, radial, origin)
    W, N, _ = x.shape
    if not 0 <= max_lag < W:
        raise ValueError(f"max_lag debe estar en [0, W) con W={W}")
    lags = np.arange(max_lag + 1)
    nfft = next_fast_len(2 * W)
    out = np.empty((max_lag + 1, N))
    for a in range(0, N, chunk):
        xc = x[:, a:a + chunk, :]
        sq = np.sum(xc ** 2, axis=-1)                                   # (W, n)
        csum = np.vstack([np.zeros((1, sq.shape[1])), np.cumsum(sq, axis=0)])
        s_head = csum[W - lags]                                         # Σ_{t<W−Δ} |r(t)|²
        s_tail = csum[W] - csum[lags]                                   # Σ_{t≥Δ} |r(t)|²
        f = rfft(xc, n=nfft, axis=0)
        cross = irfft(f * np.conj(f), n=nfft, axis=0)[: max_lag + 1].sum(axis=-1)
        out[:, a:a + chunk] = (s_head + s_tail - 2.0 * cross) / (W - lags)[:, None]
    out[0] = 0.0
    np.maximum(out, 0.0, out=out)         # elimina residuos de redondeo negativos (~1e-12)
    return out if per_bee else out.mean(axis=1)


def tamsd_direct(positions, max_lag: int, t0: int = 0, window: Optional[int] = None,
                 radial: bool = False, origin: Sequence[float] = (0.0, 0.0),
                 per_bee: bool = False) -> np.ndarray:
    """Definición literal (bucle sobre lags). Referencia para pruebas."""
    x = _prepare(positions, t0, window, radial, origin)
    W, N, _ = x.shape
    out = np.zeros((max_lag + 1, N))
    for lag in range(1, max_lag + 1):
        d = x[lag:] - x[: W - lag]
        out[lag] = np.mean(np.sum(d ** 2, axis=-1), axis=0)
    return out if per_bee else out.mean(axis=1)


def position_correlation(positions, max_lag: int, t0: int = 0, window: Optional[int] = None,
                         center: bool = False, radial: bool = False,
                         origin: Sequence[float] = (0.0, 0.0), per_bee: bool = False,
                         chunk: int = 128) -> np.ndarray:
    """Ĉ(Δ) = 1/(W−Δ) Σ_{t<W−Δ} r(t)·r(t+Δ), Δ = 0..max_lag, por FFT con relleno de ceros.
    Con center=True, r se mide desde la posición media de cada abeja en la ventana."""
    x = _prepare(positions, t0, window, radial, origin)
    W, N, _ = x.shape
    if not 0 <= max_lag < W:
        raise ValueError(f"max_lag debe estar en [0, W) con W={W}")
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    lags = np.arange(max_lag + 1)
    nfft = next_fast_len(2 * W)
    out = np.empty((max_lag + 1, N))
    for a in range(0, N, chunk):
        f = rfft(x[:, a:a + chunk, :], n=nfft, axis=0)
        out[:, a:a + chunk] = irfft(f * np.conj(f), n=nfft, axis=0)[: max_lag + 1].sum(axis=-1)
    out /= (W - lags)[:, None]
    return out if per_bee else out.mean(axis=1)


def window_starts(n_steps: int, window: int, step: int, t_start: int = 0,
                  t_end: Optional[int] = None) -> np.ndarray:
    """Inicios t0 de las ventanas [t0, t0+W) contenidas en [t_start, t_end)."""
    t_end = n_steps if t_end is None else t_end
    if window > t_end - t_start:
        return np.zeros(0, dtype=int)
    return np.arange(t_start, t_end - window + 1, step)


def tamsd_windows(positions, max_lag: int, window: int, step: int, t_start: int = 0,
                  t_end: Optional[int] = None, radial: bool = False,
                  origin: Sequence[float] = (0.0, 0.0), per_bee: bool = False,
                  chunk: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    """MSD por lag en ventanas. Devuelve (starts, msd) con msd de forma
    (n_ventanas, max_lag+1) o (n_ventanas, max_lag+1, N) si per_bee."""
    starts = window_starts(np.asarray(positions).shape[0], window, step, t_start, t_end)
    res = [tamsd(positions, max_lag, t0=int(s), window=window, radial=radial, origin=origin,
                 per_bee=per_bee, chunk=chunk) for s in starts]
    return starts, np.array(res)


def plateau(msd: np.ndarray, lag_lo: int, lag_hi: int) -> np.ndarray:
    """Meseta = promedio del MSD en los lags [lag_lo, lag_hi) (eje 0 = lag)."""
    return np.asarray(msd)[lag_lo:lag_hi].mean(axis=0)


def ensemble_r2(positions, origin: Sequence[float] = (0.0, 0.0)) -> np.ndarray:
    """M2: ⟨|r_i(t) − origen|²⟩_i en cada instante t, positions (T, N, 2) → (T,)."""
    x = np.asarray(positions, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    return np.mean(np.sum(x ** 2, axis=-1), axis=1)
