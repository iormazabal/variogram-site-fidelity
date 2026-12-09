"""
diagnostics.py — ruptura de ergodicidad (EB) y rotación neta.

- `ergodicity_breaking`: EB(Δ) = Var_i[δ²_i(Δ)] / ⟨δ²_i(Δ)⟩_i², desde
  el MSD por abeja de una ventana; `eb_windows` la calcula en ventanas de W pasos. Con
  abejas estadísticamente iguales, EB → 0 como 1/W; si no decae, hay heterogeneidad fija.
- `net_rotation`: parte imaginaria de R(Δ) = ⟨Z*(t) Z(t+Δ)⟩, Z = x + iy:
  rot(Δ) = ⟨x(t) y(t+Δ) − y(t) x(t+Δ)⟩_t, con W − Δ pares, por FFT. Positiva si la
  trayectoria gira en sentido antihorario. Con viajes de ida y vuelta por la misma recta,
  se anula.
"""

from typing import Optional, Sequence

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from analysis.msd_lag import tamsd, window_starts


def ergodicity_breaking(per_bee_msd: np.ndarray) -> np.ndarray:
    """EB por lag desde el MSD por abeja, forma (L+1, N) → (L+1,). EB(0) = NaN."""
    m = np.asarray(per_bee_msd, dtype=float)
    mean = m.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        eb = m.var(axis=1) / mean ** 2
    eb[mean == 0] = np.nan
    return eb


def eb_windows(positions, max_lag: int, window: int, step: int, t_start: int = 0,
               t_end: Optional[int] = None):
    """EB(Δ) en ventanas: (starts, eb) con eb de forma (n_ventanas, max_lag+1)."""
    starts = window_starts(np.asarray(positions).shape[0], window, step, t_start, t_end)
    eb = [ergodicity_breaking(tamsd(positions, max_lag, t0=int(s), window=window, per_bee=True))
          for s in starts]
    return starts, np.array(eb)


def net_rotation(positions, max_lag: int, t0: int = 0, window: Optional[int] = None,
                 origin: Sequence[float] = (0.0, 0.0), per_bee: bool = False) -> np.ndarray:
    """rot(Δ) = 1/(W−Δ) Σ_{t<W−Δ} [x(t) y(t+Δ) − y(t) x(t+Δ)], Δ = 0..max_lag."""
    x = np.asarray(positions)
    stop = x.shape[0] if window is None else t0 + window
    x = x[t0:stop].astype(np.float64) - np.asarray(origin, dtype=np.float64)
    W = x.shape[0]
    if not 0 <= max_lag < W:
        raise ValueError(f"max_lag debe estar en [0, W) con W={W}")
    nfft = next_fast_len(2 * W)
    fx, fy = rfft(x[..., 0], n=nfft, axis=0), rfft(x[..., 1], n=nfft, axis=0)
    # Σ_t a(t) b(t+Δ) = irfft(conj(A)·B)[Δ]
    rot = irfft(np.conj(fx) * fy - np.conj(fy) * fx, n=nfft, axis=0)[: max_lag + 1]
    rot /= (W - np.arange(max_lag + 1))[:, None]
    return rot if per_bee else rot.mean(axis=1)


def msd_at_lag(positions, lag: int, t0: int = 0, window: Optional[int] = None, chunk: int = 256) -> np.ndarray:
    """MSD temporal de cada abeja en un solo lag Δ dentro de la ventana [t0, t0 + W):
    1/(W − Δ) Σ_{t<W−Δ} |r(t + Δ) − r(t)|² (la misma definición que `msd_lag.tamsd`). (N,)."""
    x = np.asarray(positions)
    W = x.shape[0] - t0 if window is None else window
    if not 0 < lag < W:
        raise ValueError(f"lag debe estar en (0, W) con W={W}")
    N = x.shape[1]
    out = np.empty(N)
    for a in range(0, N, chunk):
        xc = x[t0:t0 + W, a:a + chunk].astype(float)
        d = xc[lag:] - xc[:W - lag]
        out[a:a + chunk] = np.sum(d ** 2, axis=-1).mean(axis=0)
    return out


def eb_at_lag(positions, lag: int, t0: int = 0, window: Optional[int] = None) -> float:
    """EB(Δ) en un solo lag y una ventana: varianza entre abejas del MSD
    temporal por abeja sobre el cuadrado de su media (= `ergodicity_breaking` en ese lag)."""
    m = msd_at_lag(positions, lag, t0, window)
    mu = m.mean()
    return float(m.var() / mu ** 2) if mu > 0 else float("nan")
