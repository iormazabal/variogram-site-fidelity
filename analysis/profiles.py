"""
profiles.py — estudio de F_osc y de la firma estática: perfil del ciclo,
su autocorrelación, τ_g y los factores F y F_osc de la correlación en Δ = T.

Fuera del modelo basado en agentes. Un individuo fiel a un destino puntual (d, d), en la
retícula de 8 vecinos, recorre en cada ciclo el perfil a(s): ida (Bresenham, d pasos), h
pasos en el destino, vuelta (d pasos, el último en el nido) y r pasos en el nido, donde
a = 0 (misma convención que `analysis.detectability.build_track` y `tests/analysis/
synthetic.trip`). Nido en el origen.

**Correlación de un proceso de renovación con el perfil del viaje fijo** (la variabilidad
del ciclo está solo en el nido, como en la prueba de la identidad de fase): el lag Δ lleva el instante s del
viaje k al instante s + Δ − D_m del viaje k + m, con D_m la suma de m períodos
consecutivos, así que, con h(u) = Σ_s a(s)·a(s+u) (a = 0 fuera del viaje),

    C(Δ) = [h(Δ) + Σ_{m≥1} E h(Δ − D_m)] / T̄,        C(0) = h(0)/T̄,
    C(∞) = |⟨r⟩|² = |S|²/T̄²,  S = Σ_s a(s).

Es exacta (sin aproximación de primer armónico ni de fase) para cualquier distribución de
los períodos independientes; `renewal_correlation` la evalúa con las sumas de períodos
consecutivos de una serie dada (la realizada o una muestra grande). De ahí:

- F(Δ) = C(Δ)/C(0) (incluye la componente constante ⟨ρ⟩², que no decae);
- F_osc(Δ) = [C(Δ) − C(∞)]/[C(0) − C(∞)] (la parte oscilante; en régimen estacionario,
  1 − MSD(Δ)/MSD(∞) = F_osc(Δ), así que D′ es F_osc salvo por el mínimo en T ± 3 y la
  meseta finita en [2T, 4T));
- con g(Δ) de la sesión de literatura: g(0) − g(∞) = h(0) − |S|²/T̄ y E g(T − T_k) − g(∞) =
  T̄·C(T) − |S|²/T̄.

**Perfil determinista periódico** p(s), s = 0..L−1 (ciclo de largo L = 2d + h + r con las
estadías medias): g_osc(Δ) = (1/L) Σ_s (p(s) − p̄)·(p(s+Δ mod L) − p̄) (sin la media).
τ_g, con dos definiciones:

- **semianchura a media altura** (la de la sesión de literatura): primer Δ en que
  g_osc(Δ)/g_osc(0) cruza 1/2, interpolado linealmente; sinusoide: L/6;
- **curvatura** (análogo del factor de Debye–Waller): τ_c² = g_osc(0)/(−g_osc''(0)), con
  −g''(0) ≈ 2[g(0) − g(1)] = ⟨|p(s+1) − p(s)|²⟩; sinusoide: L/2π (a O(L⁻²)). Con un
  desfase gaussiano de sd σ, F_osc ≈ exp(−σ²/2τ_c²) a segundo orden; con σ = CV·T̄ y
  τ_c = T̄/2π se recupera A(T) = e^{−2π²CV²}.

**Predicción armónica** (Debye–Waller, aproximada): F_osc ≈ Σ_k P_k χ_k/Σ_k P_k, con P_k la
potencia del armónico k del perfil sin la media y χ_k = e^{−2π²k²CV²}.
"""

from typing import Optional, Sequence

import numpy as np

from analysis.detectability import Base, build_track


def family_base(T: int, f_vuelo: float, f_parche: float) -> Base:
    """Perfil de la familia del estudio de F_osc y de la firma estática (1): período medio T, vuelo 2d = f_vuelo·T (d entero,
    destino (d, d), velocidad de un paso de Chebyshev), estadía media en el parche
    h̄ = f_parche·T y en el nido r̄ = T − 2d − h̄ (lo que resulta). Se usa con la variante
    "cv_igual" de `analysis.detectability`."""
    d = int(round(f_vuelo * T / 2))
    h = int(round(f_parche * T))
    r = T - 2 * d - h
    if d < 1 or r < 1:
        raise ValueError(f"perfil no realizable: d = {d}, r = {r}")
    return Base(f"v{f_vuelo:g}_p{f_parche:g}", d, float(h), float(r), disperso=False)


def base_profile(base: Base) -> np.ndarray:
    """Perfil determinista (estadías medias redondeadas) de una base de los estudios de detectabilidad y de F_osc."""
    return cycle_profile(base.d, int(round(base.h)), int(round(base.r)))


def trip_profile(d: int, h: int) -> np.ndarray:
    """a(s) del viaje (ida, h pasos en (d, d), vuelta; el último paso en el nido), (2d+h, 2)."""
    cyc = {"tx": np.array([d]), "ty": np.array([d]), "h": np.array([h]), "r": np.array([0])}
    return build_track(cyc, [0]).astype(float)


def cycle_profile(d: int, h: int, r: int, target: Optional[Sequence[int]] = None) -> np.ndarray:
    """p(s) de un ciclo determinista (2c + h + r, 2); destino (d, d) o `target`."""
    tx, ty = (d, d) if target is None else target
    cyc = {"tx": np.array([tx]), "ty": np.array([ty]), "h": np.array([h]), "r": np.array([r])}
    return build_track(cyc, [0]).astype(float)


def overlap(a: np.ndarray, u) -> np.ndarray:
    """h(u) = Σ_s a(s)·a(s+u), con a = 0 fuera de [0, len(a)); u entero o arreglo."""
    a = np.asarray(a, float)
    L = len(a)
    full = np.array([np.sum(a[k:] * a[:L - k]) for k in range(L)])       # h(k), k ≥ 0
    u = np.abs(np.asarray(u, np.int64))                                  # h(−u) = h(u)
    out = np.zeros(u.shape)
    ok = u < L
    out[ok] = full[u[ok]]
    return out


def renewal_correlation(a: np.ndarray, periods: Sequence[float], lags: Sequence[int]) -> dict:
    """C(Δ) exacta (docstring del módulo) para el perfil de viaje `a` y la serie de
    períodos consecutivos `periods` (enteros ≥ len(a)), en los `lags` dados. Devuelve
    {C, C0, Cinf, Tbar, F, F_osc} (arreglos por lag)."""
    a = np.asarray(a, float)
    L = len(a)
    P = np.asarray(periods, np.int64)
    if P.min() < L:
        raise ValueError("cada período debe incluir el viaje completo (período ≥ len(a))")
    lags = np.asarray(lags, np.int64)
    Tbar = float(P.mean())
    csum = np.concatenate([[0], np.cumsum(P)])
    acc = overlap(a, lags)                                   # m = 0: el mismo viaje
    m = 1
    while True:
        D = csum[m:] - csum[:-m]                             # sumas de m períodos consecutivos
        if D.size == 0 or D.min() >= lags.max() + L:
            break
        acc = acc + overlap(a, lags[:, None] - D[None, :]).mean(axis=1)
        m += 1
    C = acc / Tbar
    C0 = float(np.sum(a * a)) / Tbar
    Cinf = float(np.sum(a.sum(axis=0) ** 2)) / Tbar ** 2
    return {"C": C, "C0": C0, "Cinf": Cinf, "Tbar": Tbar, "F": C / C0, "F_osc": (C - Cinf) / (C0 - Cinf)}


def iid_destination_correlation(profiles: Sequence[np.ndarray], periods: Sequence[int],
                                probs: Sequence[float], lags: Sequence[int]) -> dict:
    """C(Δ) exacta de un proceso de renovación en que cada viaje sortea su destino c, i.i.d.,
    con probabilidad π_c; el destino fija el perfil del viaje a_c (ℓ_c pasos, nulo en el
    nido) y el período L_c ≥ ℓ_c (tarea 0(a) previa al piloto v2.1: destino disperso de R1, donde la celda
    fija a la vez la dirección, la distancia y la duración). Con h_cc′(u) = Σ_s a_c(s)·a_c′(s+u):

        C(Δ) = [Σ_c π_c h_cc(Δ) + Σ_{m≥1} E h_{c_k c_{k+m}}(Δ − D_m)] / T̄,

    y como c_{k+m} es independiente de todo lo anterior, D_m = L_{c_k} + S_{m−1} (S_j = suma
    de j períodos i.i.d.), el término m ≥ 1 es (G ⋆ U)(Δ) con G(x) = Σ_c π_c h̄_c(x − L_c),
    h̄_c(u) = Σ_c′ π_c′ h_cc′(u), y U = Σ_{j≥0} P(S_j = ·) la densidad de renovación
    (discreta, exacta por convolución). C(0) = Σ π_c h_cc(0)/T̄, C(∞) = |Σ π_c S_c|²/T̄².
    Devuelve el mismo dict que `renewal_correlation` (C, C0, Cinf, Tbar, F, F_osc)."""
    A = [np.asarray(a, float) for a in profiles]
    L = np.asarray(periods, np.int64)
    pi = np.asarray(probs, float)
    pi = pi / pi.sum()
    if any(L[i] < len(A[i]) for i in range(len(A))):
        raise ValueError("cada período debe incluir el viaje completo")
    lags = np.asarray(lags, np.int64)
    lmax = max(len(a) for a in A)
    n_u = 2 * lmax - 1                                        # u = −(lmax−1) .. lmax−1
    Tbar = float(np.sum(pi * L))

    def cross(a, b):                                          # h_ab(u) = Σ_s a(s)·b(s+u)
        full = sum(np.correlate(b[:, j], a[:, j], mode="full") for j in range(2))   # u = −(la−1)..lb−1
        out = np.zeros(n_u)
        out[lmax - len(a):lmax - len(a) + len(full)] = full
        return out

    def at(hu, u):                                            # h(u) en u arbitrarios (0 fuera)
        u = np.asarray(u, np.int64)
        idx = u + lmax - 1
        ok = (idx >= 0) & (idx < n_u)
        out = np.zeros(u.shape)
        out[ok] = hu[idx[ok]]
        return out

    self_term = sum(p * at(cross(a, a), lags) for p, a in zip(pi, A))
    hbar = [sum(pc2 * cross(a, b) for pc2, b in zip(pi, A)) for a in A]
    # G(x), x = 0 .. X; x − L_c ∈ [−(lmax−1), lmax−1]
    X = int(lags.max()) + 1
    xs = np.arange(X + 1)
    G = sum(p * at(hb, xs - Lc) for p, hb, Lc in zip(pi, hbar, L))
    # densidad de renovación U(s), s = 0..X (S_0 = 0; el período mínimo es ≥ 1)
    pmf = np.zeros(X + 1)
    for p, Lc in zip(pi, L):
        if Lc <= X:
            pmf[Lc] += p
    U = np.zeros(X + 1)
    Pj = np.zeros(X + 1)
    Pj[0] = 1.0
    while Pj.sum() > 0:
        U += Pj
        Pj = np.convolve(Pj, pmf)[:X + 1]
    GU = np.convolve(G, U)[:X + 1]
    C = (self_term + GU[lags]) / Tbar
    C0 = float(sum(p * np.sum(a * a) for p, a in zip(pi, A))) / Tbar
    Sm = sum(p * a.sum(axis=0) for p, a in zip(pi, A))
    Cinf = float(np.sum(Sm ** 2)) / Tbar ** 2
    return {"C": C, "C0": C0, "Cinf": Cinf, "Tbar": Tbar, "F": C / C0, "F_osc": (C - Cinf) / (C0 - Cinf)}


def stays_renewal_correlation(d: int, h_vals: Sequence[int], h_probs: Sequence[float],
                              r_vals: Sequence[int], r_probs: Sequence[float], lags: Sequence[int]) -> dict:
    """C(Δ) exacta de la renovación con destino puntual (d, d) y estadías independientes en el
    destino (h ~ h_probs) y en el nido (r ~ r_probs), enteras ≥ 0 (variante "cv_igual" del estudio de F_osc y de la firma estática
    con las estadías discretizadas). Es `iid_destination_correlation` con los tipos c = (h, r),
    π_c = π_h·π_r, a_c = trip_profile(d, h) y L_c = 2d + h + r, reordenada para no pagar
    O(N_h²·N_r²): h̄_c = Σ_c′ π_c′ h_cc′ = h_{a_c, ā} con ā = Σ_h π_h a_h (h_ab es lineal en b),
    que depende solo de h, y la suma sobre r de G(x) es una convolución con la pmf de r.
    Mismo dict de salida (C, C0, Cinf, Tbar, F, F_osc)."""
    hv, ph = np.asarray(h_vals, np.int64), np.asarray(h_probs, float)
    rv, prr = np.asarray(r_vals, np.int64), np.asarray(r_probs, float)
    ph, prr = ph / ph.sum(), prr / prr.sum()
    if hv.min() < 0 or rv.min() < 0:
        raise ValueError("estadías enteras ≥ 0")
    lags = np.asarray(lags, np.int64)
    A = [trip_profile(d, int(h)) for h in hv]
    ell = np.array([len(a) for a in A], np.int64)
    lmax = int(ell.max())
    n_u = 2 * lmax - 1
    Tbar = float(np.sum(ph * ell) + np.sum(prr * rv))

    def cross(a, b):                                          # igual que en iid_destination_correlation
        full = sum(np.correlate(b[:, j], a[:, j], mode="full") for j in range(2))
        out = np.zeros(n_u)
        out[lmax - len(a):lmax - len(a) + len(full)] = full
        return out

    def at(hu, u):
        u = np.asarray(u, np.int64)
        idx = u + lmax - 1
        ok = (idx >= 0) & (idx < n_u)
        out = np.zeros(u.shape)
        out[ok] = hu[idx[ok]]
        return out

    abar = np.zeros((lmax, 2))
    for p, a in zip(ph, A):
        abar[:len(a)] += p * a
    self_term = sum(p * at(cross(a, a), lags) for p, a in zip(ph, A))
    X = int(lags.max()) + 1
    xs = np.arange(X + 1)
    pr_grid = np.zeros(X + 1)                                 # pmf de r sobre 0..X
    ok = rv <= X
    np.add.at(pr_grid, rv[ok], prr[ok])
    G = np.zeros(X + 1)
    pmf = np.zeros(X + 1)                                     # pmf del período L = ℓ_h + r
    for p, a, l in zip(ph, A, ell):
        f = at(cross(a, abar), xs - l)                        # h̄_h(y − ℓ_h), y = 0..X (0 en y ≤ 0)
        G += p * np.convolve(f, pr_grid)[:X + 1]
        if l <= X:
            pmf[l:] += p * pr_grid[:X + 1 - l]
    U = np.zeros(X + 1)
    Pj = np.zeros(X + 1)
    Pj[0] = 1.0
    while Pj.sum() > 0:
        U += Pj
        Pj = np.convolve(Pj, pmf)[:X + 1]
    GU = np.convolve(G, U)[:X + 1]
    C = (self_term + GU[lags]) / Tbar
    C0 = float(sum(p * np.sum(a * a) for p, a in zip(ph, A))) / Tbar
    Sm = sum(p * a.sum(axis=0) for p, a in zip(ph, A))
    Cinf = float(np.sum(Sm ** 2)) / Tbar ** 2
    return {"C": C, "C0": C0, "Cinf": Cinf, "Tbar": Tbar, "F": C / C0, "F_osc": (C - Cinf) / (C0 - Cinf)}


def dispersed_cells(base: Base, diagonal: bool = False) -> tuple:
    """Destinos de R1 (celda uniforme del parche {6..13}², geometría simétrica) con la regla
    de estadías de la base (h = h₀ + a·c, r = r₀ + b·c; `analysis.detectability`).
    Devuelve (perfiles de viaje, períodos, probabilidades, c). Con `diagonal=True`, cada
    celda se reemplaza por (c, c) con su misma distancia de Chebyshev c: la misma
    distribución de distancias y de duraciones, sin la dispersión angular."""
    from analysis.detectability import PATCH0, _cell_rule
    prof, per, cc = [], [], []
    for x, y in PATCH0:
        c = int(max(x, y))
        h, r = (int(round(v)) for v in _cell_rule(base, c))
        tx, ty = (c, c) if diagonal else (int(x), int(y))
        a = cycle_profile(c, h, 0, target=(tx, ty))
        prof.append(a)
        per.append(len(a) + r)
        cc.append(c)
    return prof, np.array(per), np.full(len(prof), 1 / len(prof)), np.array(cc)


def dprime_from_correlation(C: np.ndarray, C0: float, T: int, half: int = 3) -> float:
    """D′ (M4) esperado desde C(Δ), Δ = 0..≥4T: MSD(Δ) = 2C(0) − 2C(Δ); mínimo en T ± half
    y meseta = media de [2T, 4T)."""
    msd = 2 * C0 - 2 * np.asarray(C, float)
    return float(1 - msd[T - half:T + half + 1].min() / msd[2 * T:4 * T].mean())


def g_osc(p: np.ndarray) -> np.ndarray:
    """Autocorrelación periódica del perfil sin su media, Δ = 0..L−1 (por FFT)."""
    q = np.asarray(p, float) - np.mean(p, axis=0)
    f = np.fft.fft(q, axis=0)
    return np.real(np.fft.ifft(np.abs(f) ** 2, axis=0)).sum(axis=1) / len(q)


def tau_g(p: np.ndarray) -> dict:
    """τ_g del perfil periódico p: semianchura a media altura (`hwhm`) y de curvatura
    (`curv`), en pasos y relativas al período L (`*_rel`)."""
    g = g_osc(p)
    L = len(g)
    r = g / g[0]
    k = int(np.argmax(r[1:L // 2 + 1] < 0.5)) + 1 if np.any(r[1:L // 2 + 1] < 0.5) else None
    hw = float("nan") if k is None else (k - 1) + (r[k - 1] - 0.5) / (r[k - 1] - r[k])
    curv = float(np.sqrt(g[0] / (2 * (g[0] - g[1]))))
    return {"L": L, "hwhm": hw, "curv": curv, "hwhm_rel": hw / L, "curv_rel": curv / L}


def harmonic_fosc(p: np.ndarray, cv: float, kmax: Optional[int] = None) -> float:
    """Predicción armónica (Debye–Waller) de F_osc: Σ_k P_k e^{−2π²k²CV²} / Σ_k P_k."""
    q = np.asarray(p, float) - np.mean(p, axis=0)
    L = len(q)
    P = (np.abs(np.fft.fft(q, axis=0)) ** 2).sum(axis=1)
    k = np.fft.fftfreq(L, 1 / L)                       # armónicos con signo (−L/2..L/2)
    if kmax is not None:
        P = np.where(np.abs(k) <= kmax, P, 0.0)
    return float(np.sum(P * np.exp(-2 * np.pi ** 2 * k ** 2 * cv ** 2)) / np.sum(P))


def measured_factors(X: np.ndarray, T: int, max_lag: Optional[int] = None) -> dict:
    """F y F_osc medidos en posiciones (W, R, 2) de individuos fieles al mismo destino:
    Ĉ(Δ) de M1 (sin centrar), C(∞) = |media de r|² (sobre abejas y pasos)."""
    from analysis.msd_lag import position_correlation
    X = np.asarray(X, float)
    ml = T if max_lag is None else max_lag
    C = position_correlation(X, ml)
    Cinf = float(np.sum(X.reshape(-1, 2).mean(axis=0) ** 2))
    return {"C": C, "C0": float(C[0]), "Cinf": Cinf, "F": C / C[0], "F_osc": (C - Cinf) / (C[0] - Cinf)}


def frontier_cv(cvs: Sequence[float], power: Sequence[float], level: float = 0.8) -> tuple:
    """CV* donde la potencia cruza `level` por primera vez (interpolación lineal en CV).
    Devuelve (CV*, censura): 'izq' si ya está bajo el nivel en el primer CV (CV* ≤ cvs[0]),
    'der' si no baja en la rejilla (CV* ≥ cvs[-1]), '' si no hay censura."""
    cvs, pw = np.asarray(cvs, float), np.asarray(power, float)
    if pw[0] < level:
        return float(cvs[0]), "izq"
    below = np.nonzero(pw < level)[0]
    if below.size == 0:
        return float(cvs[-1]), "der"
    k = below[0]
    x0, x1, y0, y1 = cvs[k - 1], cvs[k], pw[k - 1], pw[k]
    return float(x0 + (y0 - level) * (x1 - x0) / (y0 - y1)), ""


def collapse_fit(tau_rel: Sequence[float], cv_star: Sequence[float]) -> dict:
    """Prueba de colapso CV* = c·τ_g/T̄: c_i = CV*_i/τ_i (media, sd, CV, rango), c por
    mínimos cuadrados por el origen (`c_mc`, con su R²) y ajuste log–log
    log CV* = log c + β·log τ (β = 1 si colapsa; `beta_se`, `rms_log`)."""
    x, y = np.asarray(tau_rel, float), np.asarray(cv_star, float)
    c = y / x
    A = np.vstack([np.ones_like(x), np.log(x)]).T
    coef, *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    s2 = float(np.sum((np.log(y) - A @ coef) ** 2)) / max(len(x) - 2, 1)
    cov = s2 * np.linalg.inv(A.T @ A)
    c_mc = float(np.sum(x * y) / np.sum(x * x))
    ss = np.sum((y - y.mean()) ** 2)
    return {"n_perfiles": len(x), "c_media": float(c.mean()),
            "c_sd": float(c.std(ddof=1)) if len(c) > 1 else float("nan"),
            "c_cv": float(c.std(ddof=1) / c.mean()) if len(c) > 1 else float("nan"),
            "c_min": float(c.min()), "c_max": float(c.max()), "c_mc": c_mc,
            "R2_origen": float(1 - np.sum((y - c_mc * x) ** 2) / ss) if ss > 0 else float("nan"),
            "beta": float(coef[1]), "beta_se": float(np.sqrt(cov[1, 1])),
            "c_loglog": float(np.exp(coef[0])), "rms_log": float(np.sqrt(s2))}
