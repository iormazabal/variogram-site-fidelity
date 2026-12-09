"""
spectrum.py — M5 del encargo: espectro de la posición (S1.13).

**Welch** sobre x, y y la posición compleja Z = x + iy (Bar-David et al. 2009). Para cada
abeja, la serie de la ventana se corta en segmentos de `nperseg` pasos solapados
`nperseg − noverlap`; a cada segmento se le resta su media (`detrend="constant"`, o nada con
`detrend=False`), se multiplica por la ventana w (Hann periódica por defecto) y se calcula

    P(f) = |Σ_t w(t) z(t) e^{−2πift}|² / Σ_t w(t)²,   f = k/nperseg (ciclos por paso),

que es la densidad espectral bilateral con fs = 1 (la misma normalización que
`scipy.signal.welch(..., scaling="density", return_onesided=False)`): Σ_f P(f)·Δf es la
varianza por paso. Los periodogramas de los segmentos se promedian y luego, salvo
`per_bee=True`, se promedian las abejas.

**Sentidos de giro.** Con Z = x + iy, una rotación antihoraria (Z ∝ e^{iωt}, ω > 0) pone
la potencia en frecuencia positiva: CCW(f) = P_Z(+f) y CW(f) = P_Z(−f), f ≥ 0.

**Wiener–Khinchin en muestra finita** (S1.13; exacto, sin esperanza). Con la ventana
rectangular, un solo segmento de K pasos y sin restar la media,

    CCW(f) + CW(f) = (2/K) [c(0) + 2 Σ_{Δ=1}^{K−1} c(Δ) cos 2πfΔ],   c(Δ) = Σ_t r(t)·r(t+Δ),
    CCW(f) − CW(f) = (4/K) Σ_{Δ=1}^{K−1} q(Δ) sin 2πfΔ,              q(Δ) = Σ_t r(t)×r(t+Δ),

con c(Δ) = (K − Δ)·Ĉ(Δ) de M1 (`msd_lag.position_correlation`) y q(Δ) = (K − Δ)·rot(Δ) de
M7 (`diagnostics.net_rotation`). `spectrum_from_correlation` evalúa el lado derecho; con
ventana y segmentos, la identidad vale segmento a segmento con la serie ya multiplicada
por w y la normalización Σw² en lugar de K. Además, S_x + S_y = (CCW + CW)/2 en cada f.

**Rotación neta** (S1.21). La diferencia CCW − CW viene del producto
vectorial medio. Con cambios de parche de sentido preferente, el autovalor direccional
Λ = |Λ|e^{iφ} (`cycles.directional_eigenvalue`) es complejo: con viajes de perfil fijo y
período T, Ĉ(T) + i·rot(T) = Λ·⟨|r|²⟩ y las líneas del espectro complejo se corren a
f = (n + φ/2π)/T, n ∈ ℤ (`line_frequencies`). `rotation_asymmetry` mide
(CCW − CW)/(CCW + CW) en una banda.

**Falsa alarma** (VanderPlas 2018). `peak_statistic` da la altura del pico en una
banda alrededor de 1/T̄ (T̄ = período nido → nido, `cycles.completed_trips(...).period`,
nido → nido), relativa al nivel medio del espectro; `false_alarm_probability` la compara con los
valores del mismo estadístico en réplicas de un **modelo nulo simulado** (`C-b` para las
métricas temporales: misma distribución de distancias de Chebyshev y de duraciones, sin
fidelidad): P_FA = (1 + #{nulo ≥ observado}) / (1 + n_nulo).
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.fft import fft
from scipy.signal import get_window


@dataclass
class Spectrum:
    """Espectro de Welch en f = k/nperseg, k = 0..nperseg//2 (ciclos por paso).
    ccw = P_Z(+f), cw = P_Z(−f), sx y sy = densidades bilaterales de x e y en +f.
    Con per_bee, cada arreglo tiene forma (n_f, N); si no, (n_f,)."""
    freq: np.ndarray
    ccw: np.ndarray
    cw: np.ndarray
    sx: np.ndarray
    sy: np.ndarray
    nperseg: int
    n_segments: int

    @property
    def total(self) -> np.ndarray:
        return self.ccw + self.cw

    @property
    def diff(self) -> np.ndarray:
        return self.ccw - self.cw

    @property
    def df(self) -> float:
        return 1.0 / self.nperseg


def _segments(W: int, nperseg: int, noverlap: int) -> np.ndarray:
    if not 0 < nperseg <= W:
        raise ValueError(f"nperseg debe estar en (0, W] con W={W}")
    if not 0 <= noverlap < nperseg:
        raise ValueError("noverlap debe estar en [0, nperseg)")
    return np.arange(0, W - nperseg + 1, nperseg - noverlap)


def welch(positions, nperseg: int, noverlap: Optional[int] = None, window="hann",
          detrend="constant", t0: int = 0, length: Optional[int] = None,
          origin: Sequence[float] = (0.0, 0.0), per_bee: bool = False,
          chunk: int = 64) -> Spectrum:
    """Welch de x, y y Z = x + iy (ver el docstring del módulo).

    positions: (T, N, 2). Ventana temporal [t0, t0 + length). `window`: nombre o tupla de
    `scipy.signal.get_window` (periódica) o arreglo de largo nperseg. `noverlap` por
    defecto nperseg // 2. `detrend`: "constant" (resta la media del segmento) o False."""
    x = np.asarray(positions)
    if x.ndim != 3 or x.shape[-1] != 2:
        raise ValueError("positions debe tener forma (T, N, 2)")
    stop = x.shape[0] if length is None else t0 + length
    if t0 < 0 or stop > x.shape[0]:
        raise ValueError(f"ventana [{t0}, {stop}) fuera de rango (T={x.shape[0]})")
    if detrend not in ("constant", False, None):
        raise ValueError("detrend debe ser 'constant' o False")
    W, N = stop - t0, x.shape[1]
    noverlap = nperseg // 2 if noverlap is None else noverlap
    starts = _segments(W, nperseg, noverlap)
    w = np.asarray(get_window(window, nperseg) if not np.ndim(window) else window, dtype=np.float64)
    if w.shape != (nperseg,):
        raise ValueError("la ventana debe tener largo nperseg")
    norm = float(np.sum(w ** 2))
    k = np.arange(nperseg // 2 + 1)
    kneg = (-k) % nperseg
    o = np.asarray(origin, dtype=np.float64)
    out = {name: np.zeros((k.size, N)) for name in ("ccw", "cw", "sx", "sy")}
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        acc = {name: np.zeros((k.size, b - a)) for name in out}
        for s in starts:
            seg = x[t0 + s:t0 + s + nperseg, a:b].astype(np.float64) - o
            if detrend == "constant":
                seg = seg - seg.mean(axis=0, keepdims=True)
            z = (seg[..., 0] + 1j * seg[..., 1]) * w[:, None]
            F = fft(z, axis=0)
            Fp, Fm = F[k], F[kneg]
            X = 0.5 * (Fp + np.conj(Fm))                  # TF de w·x en +f
            Y = -0.5j * (Fp - np.conj(Fm))                # TF de w·y en +f
            acc["ccw"] += np.abs(Fp) ** 2
            acc["cw"] += np.abs(Fm) ** 2
            acc["sx"] += np.abs(X) ** 2
            acc["sy"] += np.abs(Y) ** 2
        for name in out:
            out[name][:, a:b] = acc[name] / (norm * len(starts))
    if not per_bee:
        out = {name: v.mean(axis=1) for name, v in out.items()}
    return Spectrum(freq=k / nperseg, nperseg=nperseg, n_segments=len(starts), **out)


def spectrum_from_correlation(C: np.ndarray, rot: np.ndarray, K: int, freq: np.ndarray,
                              norm: Optional[float] = None):
    """Lado derecho de Wiener–Khinchin en muestra finita (S1.13): (total, diff) en `freq`
    a partir de Ĉ(Δ) (M1) y rot(Δ) (M7), Δ = 0..K−1, normalizados por K − Δ como en esas
    funciones. `norm` = Σw² de la ventana (K para la rectangular)."""
    C, rot = np.asarray(C, np.float64), np.asarray(rot, np.float64)
    if C.shape[0] != K or rot.shape[0] != K:
        raise ValueError("C y rot deben tener los lags 0..K−1")
    norm = float(K) if norm is None else float(norm)
    lags = np.arange(K)
    wts = (K - lags).astype(np.float64)
    c, q = C * wts, rot * wts
    ph = 2 * np.pi * np.outer(np.asarray(freq, np.float64), lags[1:])
    total = (2.0 / norm) * (c[0] + 2.0 * np.cos(ph) @ c[1:])
    diff = (4.0 / norm) * (np.sin(ph) @ q[1:])
    return total, diff


def _band(freq: np.ndarray, f_lo: float, f_hi: float) -> np.ndarray:
    sel = (freq >= f_lo) & (freq <= f_hi)
    if not sel.any():
        raise ValueError(f"la banda [{f_lo}, {f_hi}] no contiene frecuencias de la rejilla")
    return sel


def _kind(spec: Spectrum, kind: str) -> np.ndarray:
    if kind == "total":
        return spec.total
    if kind in ("ccw", "cw", "sx", "sy"):
        return getattr(spec, kind)
    raise ValueError("kind debe ser 'total', 'ccw', 'cw', 'sx' o 'sy'")


def band_power(spec: Spectrum, f_lo: float, f_hi: float, kind: str = "total") -> np.ndarray:
    """Σ_{f ∈ [f_lo, f_hi]} P(f)·Δf (potencia integrada en la banda)."""
    sel = _band(spec.freq, f_lo, f_hi)
    return _kind(spec, kind)[sel].sum(axis=0) * spec.df


def rotation_asymmetry(spec: Spectrum, f_lo: float, f_hi: float) -> np.ndarray:
    """(CCW − CW)/(CCW + CW) integrados en la banda: +1 giro antihorario puro, −1 horario."""
    sel = _band(spec.freq, f_lo, f_hi)
    ccw, cw = spec.ccw[sel].sum(axis=0), spec.cw[sel].sum(axis=0)
    return (ccw - cw) / (ccw + cw)


def line_frequencies(T: float, Lambda: complex, n: Sequence[int] = (-2, -1, 0, 1, 2)) -> np.ndarray:
    """Frecuencias (con signo: > 0 CCW, < 0 CW) de las líneas del espectro complejo con
    viajes de período T y autovalor direccional Λ: f_n = (n + arg Λ/2π)/T (S1.21)."""
    return (np.asarray(n, np.float64) + np.angle(Lambda) / (2 * np.pi)) / T


def peak_statistic(spec: Spectrum, T: float, rel_band: float = 0.2, kind: str = "total",
                   normalize: bool = True) -> dict:
    """Altura del pico en la banda [(1 − rel_band)/T, (1 + rel_band)/T] alrededor del
    fundamental 1/T (T = período nido → nido medio). Con `normalize`, la altura se
    divide por la potencia media del mismo espectro en f > 0 (estadístico adimensional,
    comparable entre réplicas). Devuelve {height, f_peak}."""
    p = _kind(spec, kind)
    sel = _band(spec.freq, (1 - rel_band) / T, (1 + rel_band) / T)
    band = p[sel]
    idx = np.argmax(band, axis=0)
    height = band[idx] if band.ndim == 1 else band[idx, np.arange(band.shape[1])]
    if normalize:
        height = height / p[spec.freq > 0].mean(axis=0)
    return {"height": height, "f_peak": spec.freq[sel][idx]}


def false_alarm_probability(observed, null_values) -> np.ndarray:
    """P_FA = (1 + #{nulo ≥ observado}) / (1 + n_nulo) (Monte Carlo, cota inferior
    1/(n_nulo + 1)). `observed` escalar o arreglo; `null_values` 1-D."""
    null = np.sort(np.asarray(null_values, np.float64).ravel())
    obs = np.asarray(observed, np.float64)
    n_ge = null.size - np.searchsorted(null, obs, side="left")
    return (1.0 + n_ge) / (1.0 + null.size)


def null_threshold(null_values, alpha: float = 0.05) -> float:
    """Cuantil 1 − α del estadístico en el nulo."""
    return float(np.quantile(np.asarray(null_values, np.float64), 1 - alpha))
