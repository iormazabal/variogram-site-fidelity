"""
cycles.py — M3 del encargo: estadística de ciclos y envolvente de la oscilación.

**Reconstrucción** (etapa A): viajes desde `all_states` para datos sin registro de
ciclos (datasets v2.0).

Un **viaje** empieza en el paso en que la abeja pasa de un estado de nido
(`resting`, `recruiting`) a un estado de salida (`searching uninformed`,
`searching informed`) y termina justo antes de la salida siguiente. Su duración
es el período del ciclo nido → nido (MODEL_SPEC.md §4). El último viaje de cada
abeja, sin salida posterior, se descarta (censurado).

Para cada viaje se informa: abeja, índice, inicio, duración, si salió informada,
la primera celda de `foraging` (si la hubo), su parche y el número de pasos de
`foraging`.

**Estadística de ciclos** (S1.7–S1.10). Aceptan la tabla de viajes
del registro (`ciclos`, model/recorder.py) o la reconstruida (`reconstruct_trips`):
- `completed_trips`: viajes terminados, con la columna `period` (período nido → nido por defecto):
  con la tabla del registro (tiene `end`), por defecto el período nido → nido (`cycle`,
  `periodo="ciclo"`; se descarta el último viaje de cada abeja, sin salida siguiente) o,
  con `periodo="viaje"`, la duración salida → llegada; con la tabla reconstruida o una
  sintética (sin `end`), `duration` ya es salida → salida. Filtro por ventana (fin del
  período en [t0, t1)) y por origen del destino. **Todo lo que use M3/M4 sobre el registro
  toma `period`**, no `duration` (`cycle_stats`, `anova_components` y
  `tau_c_characteristic` reciben el arreglo que se les pase);
- `nest_to_nest`: en la tabla del registro, `duration` = llegada −
  salida, **sin** la estadía en el nido; `cycle` = salida siguiente − salida es el período
  nido → nido (NaN en el último viaje de cada abeja) y `nest_stay` = cycle − duration;
- `cycle_stats`: T̄, σ, CV;
- `anova_components`: σ_W² (dentro de cada abeja) y σ_B² (entre abejas, de su período
  medio) por ANOVA de un factor con la abeja como factor, estimador de momentos para
  grupos desiguales;
- `patch_persistence`: q como fracción de viajes consecutivos al mismo parche
  y λ = ⟨ê_k·ê_{k+1}⟩, la correlación direccional entre viajes consecutivos, que es el
  factor por viaje que entra en la envolvente (S1.6). ê es el vector
  unitario del nido al **centro** del parche, así que ese λ ya es λ_P = Re Λ (nivel de
  parche);
- `directional_eigenvalue` (S1.21): autovalor direccional complejo
  Λ = ⟨e^{i(φ_{k+1} − φ_k)}⟩ (φ = ángulo del centro del parche del viaje k), λ_n =
  ⟨ê_k·ê_{k+n}⟩ con la celda real de forrajeo, κ ajustado en λ_n = κ·Re(Λⁿ) y κ directo
  = |⟨e^{iδ}⟩|² (δ = ángulo de la celda menos el del centro);
- τ_c: `tau_c_renewal` (T̄³/2π²σ²), `tau_c_characteristic` (exacto por la
  función característica empírica, §15.3), `fit_correlation` (ajuste de la forma completa
  de C(Δ)) y `spectral_halfwidth` (semianchura del pico espectral);
- envolvente: `fundamental_amplitudes` (proyección de C(Δ) sobre ventanas de un período,
  como en S2 V7), `fit_envelope` (A(Δ) = A₀ e^{−aΔ − bΔ²}) y `envelope_prediction`
  (a = 2π²σ_W²/T̄³ − ln|Λ|/T̄, b = 2π²σ_B²/T̄⁴) y `envelope_curve`
  (A(nT̄) = e^{−a_W nT̄ − b (nT̄)²}·Re(Λⁿ): con Λ complejo, el cambio de parche no es una
  exponencial pura, decae con |Λ|ⁿ y rota, S1.21).
"""

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.fft import next_fast_len, rfft
from scipy.optimize import least_squares

from model.simulation import STATE_NAMES

CODE = {name: i for i, name in enumerate(STATE_NAMES)}
NEST_STATES = ("resting", "recruiting")
DEPARTURE_STATES = ("searching uninformed", "searching informed")


def encode_states(all_states) -> np.ndarray:
    """(T, N) de nombres → códigos uint8 según model.simulation.STATE_NAMES.
    Si ya son enteros, los devuelve como uint8. Un nombre desconocido es un error."""
    s = np.asarray(all_states)
    if np.issubdtype(s.dtype, np.integer):
        return s.astype(np.uint8, copy=False)
    codes = np.full(s.shape, 255, dtype=np.uint8)
    for name, k in CODE.items():
        codes[s == name] = k
    if (codes == 255).any():
        bad = np.unique(s[codes == 255])[:5]
        raise ValueError(f"estados desconocidos: {bad}")
    return codes


def patch_lookup(cell_list: np.ndarray, n_patches: int):
    """Función (x, y) → índice de parche (−1 fuera de parche), vectorizada.
    `cell_list` viene ordenada por parche (simulation.run_simulation)."""
    cells = np.asarray(cell_list, dtype=int)
    per = len(cells) // n_patches
    lo = cells.min(axis=0) - 1
    hi = cells.max(axis=0) + 1
    grid = np.full(tuple(hi - lo + 1), -1, dtype=np.int16)
    grid[cells[:, 0] - lo[0], cells[:, 1] - lo[1]] = np.arange(len(cells)) // per

    def lookup(xy):
        xy = np.asarray(xy, dtype=int)
        out = np.full(xy.shape[:-1], -1, dtype=np.int16)
        inside = np.all((xy >= lo) & (xy <= hi), axis=-1)
        sub = xy[inside]
        out[inside] = grid[sub[:, 0] - lo[0], sub[:, 1] - lo[1]]
        return out

    return lookup


def reconstruct_trips(codes: np.ndarray, positions: Optional[np.ndarray] = None,
                      lookup=None, t_min: int = 0) -> pd.DataFrame:
    """Viajes completos (salida → salida siguiente) con inicio ≥ t_min."""
    codes = encode_states(codes)
    nest = np.isin(codes, [CODE[s] for s in NEST_STATES])
    dep = np.zeros_like(nest)
    dep[1:] = np.isin(codes[1:], [CODE[s] for s in DEPARTURE_STATES]) & nest[:-1]
    forage = codes == CODE["foraging"]
    rows = []
    for i in range(codes.shape[1]):
        d = np.flatnonzero(dep[:, i])
        if len(d) < 2:
            continue
        start, end = d[:-1], d[1:]
        keep = start >= t_min
        start, end = start[keep], end[keep]
        if len(start) == 0:
            continue
        f = np.flatnonzero(forage[:, i])
        k = np.searchsorted(f, start)                       # primer foraging ≥ inicio
        has_f = (k < len(f))
        has_f[has_f] = f[k[has_f]] < end[has_f]
        n_f = np.searchsorted(f, end) - np.searchsorted(f, start)
        df = {
            "bee": np.full(len(start), i, dtype=np.int32),
            "trip": np.arange(len(start), dtype=np.int32),
            "start": start.astype(np.int64),
            "duration": (end - start).astype(np.int32),
            "informed": codes[start, i] == CODE["searching informed"],
            "n_foraging": n_f.astype(np.int32),
        }
        if positions is not None:
            cx = np.full(len(start), np.iinfo(np.int32).min, dtype=np.int32)
            cy = cx.copy()
            ft = f[k[has_f]]
            cx[has_f] = positions[ft, i, 0]
            cy[has_f] = positions[ft, i, 1]
            df["forage_x"], df["forage_y"] = cx, cy
            patch = np.full(len(start), -1, dtype=np.int16)
            if lookup is not None and has_f.any():
                patch[has_f] = lookup(np.stack([cx[has_f], cy[has_f]], axis=-1))
            df["patch"] = patch
        rows.append(pd.DataFrame(df))
    if not rows:
        return pd.DataFrame(columns=["bee", "trip", "start", "duration", "informed", "n_foraging"])
    return pd.concat(rows, ignore_index=True)


# ======================================================================= estadística de ciclos

def completed_trips(trips, t0: Optional[int] = None, t1: Optional[int] = None,
                    origen: Optional[Sequence[str]] = None, periodo: str = "ciclo") -> pd.DataFrame:
    """Viajes terminados (duración > 0, no censurados) con la columna `period` (ver el
    docstring del módulo). Ventana por el fin del período, start + period, en [t0, t1)
    (períodos que terminan en la ventana). `origen` filtra por
    `origen_destino` (solo tablas del registro)."""
    if periodo not in ("ciclo", "viaje"):
        raise ValueError("periodo debe ser 'ciclo' o 'viaje'")
    c = pd.DataFrame(trips)
    registro = "end" in c
    if registro:
        c = nest_to_nest(c)                      # antes de filtrar: salida siguiente de cualquier viaje
        c["period"] = c.cycle if periodo == "ciclo" else c.duration
    elif periodo == "viaje":
        raise ValueError("periodo='viaje' requiere la tabla del registro (columna end)")
    else:
        c["period"] = c.duration                 # tabla reconstruida o sintética: salida → salida
    c = c[c.duration > 0]
    if "result" in c:
        c = c[c.result != "censurado"]
    c = c[c.period.notna()]
    end = c.start + c.period
    keep = np.ones(len(c), dtype=bool)
    if t0 is not None:
        keep &= (end >= t0).to_numpy()
    if t1 is not None:
        keep &= (end < t1).to_numpy()
    c = c[keep]
    if origen is not None:
        c = c[c.origen_destino.isin(list(origen))]
    return c


def nest_to_nest(trips) -> pd.DataFrame:
    """Agrega `cycle` (salida del viaje siguiente de la misma abeja − salida) y `nest_stay`
    (cycle − duration) a la tabla del registro; NaN en el último viaje de cada abeja."""
    c = pd.DataFrame(trips).sort_values(["bee", "start"]).copy()
    c["cycle"] = c.groupby("bee").start.shift(-1) - c.start
    c["nest_stay"] = c.cycle - c.duration
    return c


def cycle_stats(durations) -> dict:
    d = np.asarray(durations, dtype=float)
    m, s = d.mean(), d.std()
    return {"n": int(d.size), "T_mean": float(m), "sigma": float(s), "CV": float(s / m)}


def anova_components(durations, groups) -> dict:
    """ANOVA de un factor (abeja): σ_W² = MS_W; σ_B² = (MS_B − MS_W)/n₀ con
    n₀ = (N − Σn_i²/N)/(k − 1), estimador insesgado de momentos con grupos desiguales
    (truncado en 0). También devuelve la varianza total y T̄."""
    df = pd.DataFrame({"d": np.asarray(durations, float), "g": np.asarray(groups)})
    g = df.groupby("g").d
    n_i, m_i = g.size().to_numpy(float), g.mean().to_numpy()
    N, k = n_i.sum(), len(n_i)
    grand = df.d.mean()
    ss_w = float(((df.d - g.transform("mean")) ** 2).sum())
    ss_b = float(np.sum(n_i * (m_i - grand) ** 2))
    ms_w = ss_w / (N - k)
    ms_b = ss_b / (k - 1) if k > 1 else float("nan")
    n0 = (N - np.sum(n_i ** 2) / N) / (k - 1) if k > 1 else float("nan")
    s_b2 = max((ms_b - ms_w) / n0, 0.0) if k > 1 else float("nan")
    return {"T_mean": float(grand), "sigma_W2": ms_w, "sigma_B2": s_b2, "MS_W": ms_w, "MS_B": ms_b,
            "n0": n0, "k": k, "N": int(N), "var_total": float(df.d.var(ddof=0))}


def patch_persistence(trips, patch_col: str = "forage_patch", patch_centers=None,
                      origin: Sequence[float] = (0.0, 0.0)) -> dict:
    """Pares de viajes consecutivos de una misma abeja entre los viajes con parche
    (`patch_col` ≥ 0, y carga > 0 si la tabla tiene `load`), en orden de salida.
    q = fracción de pares al mismo parche. Con `patch_centers`, λ = media de ê_k·ê_{k+1}
    con ê el vector unitario del nido al centro del parche (S1.6: con cambio a un parche
    uniforme entre los 4, λ = q_ret mientras que la fracción al mismo parche vale
    q_ret + (1 − q_ret)/4)."""
    c = pd.DataFrame(trips)
    c = c[c[patch_col] >= 0]
    if "load" in c:
        c = c[c.load > 0]
    c = c.sort_values(["bee", "start"])
    same_bee = c.bee.to_numpy()[1:] == c.bee.to_numpy()[:-1]
    p = c[patch_col].to_numpy()
    a, b = p[:-1][same_bee], p[1:][same_bee]
    out = {"n_pares": int(same_bee.sum()), "q": float(np.mean(a == b)) if same_bee.any() else float("nan")}
    if patch_centers is not None:
        e = np.asarray(patch_centers, float) - np.asarray(origin, float)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        out["lambda"] = float(np.mean(np.sum(e[a] * e[b], axis=1))) if same_bee.any() else float("nan")
    return out


def _consecutive_patch_trips(trips, patch_col: str) -> pd.DataFrame:
    c = pd.DataFrame(trips)
    c = c[c[patch_col] >= 0]
    if "load" in c:
        c = c[c.load > 0]
    return c.sort_values(["bee", "start"])


def directional_eigenvalue(trips, patch_centers, patch_col: str = "forage_patch",
                           cell_cols: Optional[Sequence[str]] = ("forage_x", "forage_y"),
                           n_max: int = 3, origin: Sequence[float] = (0.0, 0.0),
                           T_mean: Optional[float] = None) -> dict:
    """Autovalor direccional complejo Λ (S1.21). Viajes con parche (y carga > 0 si hay `load`) de cada abeja, en orden
    de salida; pares (k, k+n) de la misma abeja.

    - Λ = media de e^{i(φ_{k+1} − φ_k)} sobre pares consecutivos, φ = ángulo del centro del
      parche (nido → centro). λ_P = Re Λ; Im Λ ≠ 0 indica un sentido de giro preferente
      (rotación neta). Con matriz circulante, Λ = (p₀ − p₂) + i(p₁ − p₃).
    - λ_n = media de ê_k·ê_{k+n} (n = 1..n_max) con ê hacia la celda real (`cell_cols`);
      sin `cell_cols`, hacia el centro (entonces λ_n = Re⟨e^{iΔΘ}⟩ y κ = 1).
    - κ por mínimos cuadrados sin ordenada en λ_n = κ·Re(Λⁿ) (con Λ medido; la
      correlación tras n viajes es Re(Λⁿ) = |Λ|ⁿ cos(n·arg Λ), no (Re Λ)ⁿ si Im Λ ≠ 0), y
      κ directo = |⟨e^{iδ}⟩|², δ = ángulo de la celda − ángulo del centro (S1.21:
      κ = ⟨cos δ⟩² con δ simétrica).
    - Con T_mean: τ_λ = −T̄/ln|Λ| (∞ si |Λ| ≥ 1).
    `por_abeja`: λ_1..λ_{n_max} por abeja (NaN si la abeja no tiene pares a ese n)."""
    c = _consecutive_patch_trips(trips, patch_col)
    bee = c.bee.to_numpy()
    p = c[patch_col].to_numpy(int)
    o = np.asarray(origin, float)
    cen = np.asarray(patch_centers, float) - o
    phi_c = np.arctan2(cen[:, 1], cen[:, 0])[p]
    if cell_cols is not None:
        cell = c[list(cell_cols)].to_numpy(float) - o
        phi = np.arctan2(cell[:, 1], cell[:, 0])
    else:
        phi = phi_c
    same1 = bee[1:] == bee[:-1]
    out = {"n_pares": int(same1.sum())}
    if not same1.any():
        return {**out, "Lambda": complex("nan"), "lambda_P": float("nan"), "Im_Lambda": float("nan")}
    Lam = complex(np.mean(np.exp(1j * (phi_c[1:] - phi_c[:-1]))[same1]))
    out.update({"Lambda": Lam, "lambda_P": Lam.real, "Im_Lambda": Lam.imag,
                "abs_Lambda": abs(Lam), "arg_Lambda": float(np.angle(Lam))})
    lam_n, n_pairs, rows = [], [], {}
    for n in range(1, n_max + 1):
        same = bee[n:] == bee[:-n]
        dots = np.cos(phi[n:] - phi[:-n])[same]
        lam_n.append(float(dots.mean()) if dots.size else float("nan"))
        n_pairs.append(int(same.sum()))
        rows[f"lambda_{n}"] = pd.Series(dots).groupby(bee[:-n][same]).mean()
    lam_n = np.array(lam_n)
    re_pow = np.array([(Lam ** n).real for n in range(1, n_max + 1)])
    ok = np.isfinite(lam_n)
    kappa_fit = float(np.sum(lam_n[ok] * re_pow[ok]) / np.sum(re_pow[ok] ** 2)) if ok.any() else float("nan")
    delta = phi - phi_c
    out.update({"lambda_n": lam_n, "n_pares_n": np.array(n_pairs), "Re_Lambda_n": re_pow,
                "kappa": kappa_fit, "kappa_directo": float(abs(np.mean(np.exp(1j * delta))) ** 2),
                "por_abeja": pd.DataFrame(rows)})
    if T_mean is not None:
        out["tau_lambda"] = float(-T_mean / np.log(abs(Lam))) if abs(Lam) < 1 else float("inf")
    return out


def tau_c_renewal(T_mean: float, sigma2: float) -> float:
    """τ_c = T̄³ / (2π² σ²)."""
    return float(T_mean ** 3 / (2 * np.pi ** 2 * sigma2))


def tau_c_characteristic(durations) -> float:
    """τ = −T̄ / ln|χ̂(2π/T̄)| con χ̂ la función característica empírica de las duraciones:
    la amplitud del fundamental tras n ciclos es |χ|^n (exacto para ciclos
    independientes)."""
    d = np.asarray(durations, float)
    T = d.mean()
    chi = np.abs(np.mean(np.exp(2j * np.pi * d / T)))
    return float(-T / np.log(chi))


def fundamental_amplitudes(C: np.ndarray, T_mean: float, n_max: int) -> np.ndarray:
    """|Σ_{Δ∈[(n−½)T̄, (n+½)T̄)} C(Δ) e^{−2πiΔ/T̄}| · 2/len, n = 1..n_max (S2, V7). C debe
    estar centrada (media restada) e indexada por lag desde 0."""
    amps = []
    for n in range(1, n_max + 1):
        d = np.arange(int(round((n - 0.5) * T_mean)), int(round((n + 0.5) * T_mean)))
        amps.append(abs(np.sum(C[d] * np.exp(-2j * np.pi * d / T_mean))) * 2 / len(d))
    return np.array(amps)


def _damped_basis(lags, f, gammas):
    cols = [np.ones_like(lags, dtype=float)]
    for k, g in enumerate(gammas, start=1):
        e = np.exp(-g * lags)
        cols += [e * np.cos(2 * np.pi * k * f * lags), e * np.sin(2 * np.pi * k * f * lags)]
    return np.stack(cols, axis=1)


def fit_correlation(C: np.ndarray, T_guess: float, lag_min: Optional[int] = None,
                    lag_max: Optional[int] = None, n_harm: int = 2,
                    tau_guess: Optional[float] = None) -> dict:
    """Ajuste de la forma completa de C(Δ):
        C(Δ) ≈ c₀ + Σ_{k=1}^{n_harm} e^{−γ_k Δ} [a_k cos(2πkfΔ) + b_k sin(2πkfΔ)],
    con f, γ_1..γ_K no lineales y (c₀, a_k, b_k) lineales (proyección variable, mínimos
    cuadrados). Cada armónico tiene su propia tasa (no se impone γ_k = k²γ_1, que es solo
    la aproximación gaussiana). Devuelve τ_c = 1/γ_1, el período 1/f y las tasas.
    Por defecto ajusta en Δ ∈ [T/2, min(len(C) − 1, 6τ_guess)]."""
    C = np.asarray(C, float)
    tau_guess = 3 * T_guess if tau_guess is None else tau_guess
    lo = int(round(T_guess / 2)) if lag_min is None else lag_min
    hi = min(len(C) - 1, int(6 * tau_guess)) if lag_max is None else lag_max
    lags = np.arange(lo, hi + 1, dtype=float)
    y = C[lo:hi + 1]
    scale = np.abs(y).max()

    def resid(p):
        f, lg = p[0], p[1:]
        A = _damped_basis(lags, f, np.exp(lg))
        coef, *_ = np.linalg.lstsq(A, y / scale, rcond=None)
        return A @ coef - y / scale

    g0 = [1 / tau_guess * k ** 2 for k in range(1, n_harm + 1)]
    sol = least_squares(resid, x0=[1 / T_guess, *np.log(g0)], x_scale=[0.02 / T_guess] + [1.0] * n_harm)
    f, gammas = sol.x[0], np.exp(sol.x[1:])
    return {"tau_c": float(1 / gammas[0]), "period": float(1 / f), "gammas": gammas,
            "lags": (lo, hi), "cost": float(sol.cost), "success": bool(sol.success)}


def _periodogram(positions, t0: int, window: Optional[int], pad: int, chunk: int = 64):
    x = np.asarray(positions)
    stop = x.shape[0] if window is None else t0 + window
    W = stop - t0
    nfft = next_fast_len(pad * W)
    acc = np.zeros(nfft // 2 + 1)
    N = x.shape[1]
    for a in range(0, N, chunk):
        xc = x[t0:stop, a:a + chunk].astype(np.float64)
        xc = xc - xc.mean(axis=0, keepdims=True)
        acc += np.sum(np.abs(rfft(xc, n=nfft, axis=0)) ** 2, axis=(1, 2)) if xc.ndim == 3 else \
            np.sum(np.abs(rfft(xc, n=nfft, axis=0)) ** 2, axis=1)
    return np.fft.rfftfreq(nfft), acc / (N * W), W, nfft


GAMMA_W_NULO = 1e-6        # γ·W bajo el cual el pico espectral no tiene ancho (spectral_halfwidth)


def spectral_halfwidth(positions, T_guess: float, t0: int = 0, window: Optional[int] = None,
                       pad: int = 4, band: float = 6.0, tau_guess: Optional[float] = None) -> dict:
    """Semianchura del pico espectral del fundamental.
    Periodograma de la posición centrada de cada abeja, promediado sobre abejas y
    coordenadas, con relleno de ceros (factor `pad`). Su esperanza es la transformada de
    C(Δ)·(1 − |Δ|/W): una lorentziana convolucionada con el núcleo de Fejér. Se ajusta ese
    modelo exacto, A·F[e^{−γ|Δ|}cos(2πf₀Δ)(1 − |Δ|/W)] + B, en la banda
    |f − f₀| < band·(γ/2π + 1/W), así que la anchura de la ventana no sesga γ.
    Devuelve la semianchura Γ = γ/2π, τ_c = 1/(2πΓ) = 1/γ y f₀.

    Caso degenerado (ciclo determinista, σ_W = 0, p. ej. `legacy`): el pico no
    tiene ancho y el ajuste lleva γ → 0. Si tras una pasada γ no es finito o γ·W < `GAMMA_W_NULO`
    (e^{−γ|Δ|} difiere de 1 en menos de 1e-6 en toda la ventana), se omiten las pasadas
    restantes y se devuelve τ_c = ∞, Γ = 0, `degenerado` = True y `success` = False; f₀ es el de
    la última pasada completa. Los casos no degenerados no cambian (`degenerado` = False)."""
    freqs, P, W, nfft = _periodogram(positions, t0, window, pad)
    tau_guess = 3 * T_guess if tau_guess is None else tau_guess
    lag = np.arange(nfft)
    lag = np.where(lag <= nfft // 2, lag, lag - nfft)          # lags con signo en la malla circular
    tri = np.clip(1 - np.abs(lag) / W, 0, None)

    def shape(f0, g):
        c = np.exp(-g * np.abs(lag)) * np.cos(2 * np.pi * f0 * lag) * tri
        return np.real(np.fft.rfft(c))

    def band_mask(f0, g):
        return np.abs(freqs - f0) < band * (g / (2 * np.pi) + 1 / W)

    f0, g = 1 / T_guess, 1 / tau_guess
    for _ in range(3):                                          # la banda se ajusta a la anchura
        if not (np.isfinite(g) and g * W >= GAMMA_W_NULO):     # ancho nulo: se omite el ajuste
            break
        m = band_mask(f0, g)

        def resid(p, m=m):
            s = shape(p[0], np.exp(p[1]))[m]
            A = np.stack([s, np.ones_like(s)], axis=1)
            coef, *_ = np.linalg.lstsq(A, P[m], rcond=None)
            return (A @ coef - P[m]) / P[m].max()

        sol = least_squares(resid, x0=[f0, np.log(g)], x_scale=[0.1 / W, 1.0])
        f0, g = sol.x[0], float(np.exp(sol.x[1]))
    if not (np.isfinite(g) and g * W >= GAMMA_W_NULO):
        return {"tau_c": np.inf, "halfwidth": 0.0, "f0": float(f0), "period": float(1 / f0), "W": W,
                "n_bins": int(band_mask(f0, 0.0).sum()), "success": False, "degenerado": True}
    return {"tau_c": 1 / g, "halfwidth": g / (2 * np.pi), "f0": float(f0), "period": float(1 / f0),
            "W": W, "n_bins": int(band_mask(f0, g).sum()), "success": bool(sol.success), "degenerado": False}


def fit_envelope(amps: np.ndarray, T_mean: float, quadratic: bool = True) -> dict:
    """ln A(nT̄) = ln A₀ − a·(nT̄) − b·(nT̄)², n = 1..len(amps), por mínimos cuadrados.
    Con quadratic=False, b = 0 (envolvente exponencial)."""
    n = np.arange(1, len(amps) + 1)
    D = n * T_mean
    cols = [np.ones_like(D), -D] + ([-D ** 2] if quadratic else [])
    coef, *_ = np.linalg.lstsq(np.stack(cols, axis=1), np.log(amps), rcond=None)
    return {"A0": float(np.exp(coef[0])), "a": float(coef[1]), "b": float(coef[2]) if quadratic else 0.0}


def envelope_prediction(T_mean: float, sigma_W2: float = 0.0, sigma_B2: float = 0.0,
                        lam: complex = 1.0) -> dict:
    """Envolvente A(Δ) ∝ e^{−aΔ − bΔ²}: a = 2π²σ_W²/T̄³ − ln|Λ|/T̄
    (difusión de fase y cambio de parche, τ_λ = −T̄/ln|Λ|) y b = 2π²σ_B²/T̄⁴
    (heterogeneidad fija). `lam` es λ_P (real) o Λ (complejo); con Im Λ ≠ 0 la
    envolvente además rota (usar `envelope_curve`)."""
    m = abs(lam)
    a = 2 * np.pi ** 2 * sigma_W2 / T_mean ** 3 - (np.log(m) / T_mean if 0 < m < 1 else 0.0)
    return {"a": float(a), "b": float(2 * np.pi ** 2 * sigma_B2 / T_mean ** 4)}


def envelope_curve(n, T_mean: float, sigma_W2: float = 0.0, sigma_B2: float = 0.0,
                   Lambda: complex = 1.0) -> np.ndarray:
    """A(nT̄)/A₀ = e^{−2π²σ_W² Δ/T̄³ − 2π²σ_B² Δ²/T̄⁴}·Re(Λⁿ), Δ = nT̄ (envolvente con el
    factor de cambio de parche de S1.21)."""
    n = np.asarray(n, float)
    D = n * T_mean
    base = np.exp(-2 * np.pi ** 2 * sigma_W2 * D / T_mean ** 3 - 2 * np.pi ** 2 * sigma_B2 * D ** 2 / T_mean ** 4)
    return base * np.real(complex(Lambda) ** n)
