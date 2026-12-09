"""
detectability.py — estudio de detectabilidad: frontera de detectabilidad del primer mínimo (D'_i) en el
plano (CV, n ciclos) (S1.23).

Fuera del modelo basado en agentes. Proceso de renovación de un individuo con fidelidad
perfecta a un parche, en la retícula de 8 vecinos:

- **Ciclo** (salida del nido → salida siguiente): ida en línea recta (Bresenham) de
  c pasos (c = Chebyshev del destino), h pasos en el destino, vuelta por la misma recta
  (c pasos, el último en el nido) y r pasos más en el nido. Duración 2c + h + r (igual que
  `tests/analysis/synthetic.trip`).
- **Bases** (`Base`; `BASES`): distancia del destino puntual d, estadías medias h̄ y r̄ y,
  para la variante disperso, la regla del modelo h = h₀ + a·c y r = r₀ + b·c:
  - `GENERICA` (referencia): d = 10, h̄ = r̄ = 10, T̄ = 40 (mitad del ciclo en vuelo);
  - `APIS_INSTANT` (medido en el modelo, `Rinf-I1`, reglas nuevas): h = 2 y r = 4 fijos,
    período 2c + 6 con c = Chebyshev de la celda (T̄ = 27.6, CV = 0.136, todo geométrico);
    variantes puntuales con d = 11 (2·10.8 ≈ 22);
  - `APIS_INCREMENTAL` (ídem): h = c + 15 y r = c + 17, período 4c + 32 (T̄ = 75.2,
    CV = 0.100, todo geométrico); puntuales con d = 11, h̄ = 26, r̄ = 28;
  - `BOMBUS`: vuelo = 5 % del tiempo fuera del nido (sesión de literatura; en la abeja 1 de
    Woodgate, tiempo en vuelo / tiempo fuera = 0.064 de media y 0.060 de mediana), d = 3
    (vuelo de 6 pasos), h̄ = 114 (viaje de 120 pasos), r̄ = 6 (tiempo en el nido / tiempo
    fuera = 54/1107 en la abeja 1), T̄ = 126; sin variante disperso (no hay geometría del
    parche).
  La base genérica conserva los resultados de la primera corrida del estudio de detectabilidad.
- **Reparto de la variabilidad** (`VARIANTS`), todas con el mismo CV del período:
  - "a": toda en la estadía en el parche, h ~ Gamma(media h̄, sd CV·T̄), redondeada;
  - "b": toda en la estadía en el nido (r, igual);
  - "c": 50/50, h y r independientes con sd CV·T̄/√2 cada una;
  - "d": toda en la distancia de vuelo: destino en la diagonal del parche, (c, c) con
    c = máx(1, round(Gamma(media 10, sd CV·T̄/2))), estadías fijas. Es una prueba de
    sensibilidad del reparto, no una geometría realista (con CV alto, los destinos salen
    del parche); acopla la duración con la posición del destino (S1.23);
  - "disperso": como en el modelo, celda uniforme del parche 8×8 {6..13}² en cada viaje,
    con las estadías de la regla de la base (la duración varía con la celda: CV_geom =
    0.090 en la genérica, 0.136 y 0.100 en Apis), más ruido gamma 50/50 en las estadías
    que completa la varianza hasta el CV pedido. Celdas con CV < CV_geom: NaN. **Con
    CV = CV_geom es exactamente el ciclo del modelo** (el punto de Apis);
  - "empirico": ciclos remuestreados (con reemplazo) de un conjunto observado de pares
    (h, r) en pasos, con destino puntual a distancia d (`Base.pool`); el CV es el de los
    datos (el argumento cv se ignora).
  - "cv_igual" (estudio de F_osc y de la firma estática; fuera de `VARIANTS`): variabilidad gamma en las dos
    estadías con el **mismo CV** en cada una, CV_s = CV·T̄/√(h̄² + r̄²) (la varianza se
    reparte en proporción a h̄² y r̄²; la forma de las dos gamma es la misma, k = 1/CV_s²,
    y no aparecen las formas k ≪ 1 de (a)–(c) con estadías medias cortas).
  Las gamma se redondean al entero; el CV realizado se reporta aparte (`cv_realizado`).
- **Nulo** (equivalente de `C-a`): la misma serie de ciclos (distancias,
  estadías y celda relativa al parche), con un parche al azar entre los cuatro en cada
  viaje. Barajar direcciones no sirve con fidelidad perfecta.
- **Ventana:** W = round(n·T̄) pasos, empezando en una fase uniforme del primer ciclo.
  n = W/T̄, así que la meseta de D'_i (lags 2T–4T) supera W/4 si n < 16 (se marca).
- **Estadístico:** D'_i de M4 (`analysis.fidelity.fidelity_index`), con T̄_i = media de
  los períodos del individuo que terminan en la ventana (`bee_periods`).
- **Fase:** además de A(T) = e^{−2π²CV²} (primer orden), se reporta el factor
  exacto de un ciclo, |χ(2π/T̄)| de los períodos realizados, que depende de la
  forma de la distribución y no solo del CV: con el vuelo fijo, el período es 2c + una
  gamma desplazada, y la forma de esa gamma cambia con el reparto.
- **Potencia** de una celda: fracción de réplicas fieles con D'_i > cuantil 95 % de D'_i
  en las réplicas nulas (pareadas: el mismo ciclo en las dos).
"""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd

from analysis.fidelity import bee_periods, fidelity_index, required_max_lag
from analysis.msd_lag import tamsd

VARIANTS = ("a", "b", "c", "d", "disperso")
EXTRA_VARIANTS = ("empirico", "cv_igual")          # fuera de la rejilla del estudio de detectabilidad
SIGNS = np.array([(1, 1), (1, -1), (-1, 1), (-1, -1)])     # parches (±10, ±10)
PATCH0 = np.array([(x, y) for x in range(6, 14) for y in range(6, 14)])   # {6..13}², simétrica


@dataclass(frozen=True)
class Base:
    """Parámetros de una base del estudio de detectabilidad (ver el docstring del módulo)."""
    name: str
    d: int                      # Chebyshev del destino puntual (variantes a–d y empírico)
    h: float                    # estadía media en el parche (variantes puntuales)
    r: float                    # estadía media en el nido
    h0: float = 0.0             # disperso: h = h0 + a·c
    a: float = 0.0
    r0: float = 0.0             # disperso: r = r0 + b·c
    b: float = 0.0
    disperso: bool = True       # hay geometría de parche
    pool: Optional[tuple] = field(default=None, compare=False, hash=False)   # (h, r) en pasos


GENERICA = Base("generica", 10, 10, 10, h0=10, r0=10)
APIS_INSTANT = Base("apis_instant", 11, 2, 4, h0=2, r0=4)
APIS_INCREMENTAL = Base("apis_incremental", 11, 26, 28, h0=15, a=1, r0=17, b=1)
BOMBUS = Base("bombus", 3, 114, 6, disperso=False)
BASES = {b.name: b for b in (GENERICA, APIS_INSTANT, APIS_INCREMENTAL, BOMBUS)}

# compatibilidad con la base genérica
D_BASE, H_BASE, R_BASE = GENERICA.d, GENERICA.h, GENERICA.r
T_BASE = 2 * D_BASE + H_BASE + R_BASE                      # 40


def empirical_base(name: str, h, r, d: int) -> Base:
    """Base con ciclos remuestreados de pares observados (h, r) en pasos (variante empirico)."""
    h = np.asarray(h, np.int64)
    r = np.asarray(r, np.int64)
    return Base(name, d, float(h.mean()), float(r.mean()), disperso=False, pool=(h, r))


def bresenham(x1: int, y1: int) -> np.ndarray:
    """Celdas de (0, 0) a (x1, y1), sin el origen (c puntos, el último es el destino)."""
    pts = []
    dx, dy = abs(x1), -abs(y1)
    sx, sy = (1 if x1 > 0 else -1), (1 if y1 > 0 else -1)
    err, x, y = dx + dy, 0, 0
    while not (x == x1 and y == y1):
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
        pts.append((x, y))
    return np.array(pts, dtype=np.int64).reshape(-1, 2)


@lru_cache(maxsize=None)
def _path(x: int, y: int) -> np.ndarray:
    return bresenham(x, y)


def _gamma(rng, mean: float, sd: float, size: int) -> np.ndarray:
    if sd <= 0:
        return np.full(size, mean)
    k = (mean / sd) ** 2
    return rng.gamma(k, sd ** 2 / mean, size)


def _cell_rule(base: Base, c):
    return base.h0 + base.a * c, base.r0 + base.b * c


def geometric_cv(base: Base = GENERICA) -> tuple:
    """(T̄, sd del período sin ruido de estadías) con destino uniforme en el parche {6..13}²
    y las estadías de la regla de la base (variante disperso)."""
    c = PATCH0.max(axis=1).astype(float)
    h, r = _cell_rule(base, c)
    L = 2 * c + h + r
    return float(L.mean()), float(L.std())


def mean_period(variant: str, base: Base = GENERICA) -> float:
    if variant == "disperso":
        return geometric_cv(base)[0]
    if variant == "empirico":
        return float(2 * base.d + base.pool[0].mean() + base.pool[1].mean())
    return float(2 * base.d + base.h + base.r)


def draw_cycles(rng, variant: str, cv: float, n_trips: int, base: Base = GENERICA) -> Optional[dict]:
    """Ciclos de un individuo: destino relativo al parche 0 (tx, ty), estadías h y r
    (enteros ≥ 0). None si el CV no es alcanzable (disperso con CV < CV_geom, o sin
    geometría de parche)."""
    if variant not in VARIANTS + EXTRA_VARIANTS:
        raise ValueError(f"variante desconocida: {variant}")
    T = mean_period(variant, base) if variant != "disperso" or base.disperso else 0.0
    s = cv * T
    h = np.full(n_trips, float(base.h))
    r = np.full(n_trips, float(base.r))
    tx = np.full(n_trips, base.d)
    ty = np.full(n_trips, base.d)
    if variant == "a":
        h = _gamma(rng, base.h, s, n_trips)
    elif variant == "b":
        r = _gamma(rng, base.r, s, n_trips)
    elif variant == "c":
        h = _gamma(rng, base.h, s / np.sqrt(2), n_trips)
        r = _gamma(rng, base.r, s / np.sqrt(2), n_trips)
    elif variant == "d":
        c = np.maximum(1, np.round(_gamma(rng, base.d, s / 2, n_trips))).astype(np.int64)
        tx, ty = c, c
    elif variant == "cv_igual":
        cs = s / np.hypot(base.h, base.r)
        h = _gamma(rng, base.h, cs * base.h, n_trips)
        r = _gamma(rng, base.r, cs * base.r, n_trips)
    elif variant == "empirico":
        k = rng.integers(0, len(base.pool[0]), n_trips)
        h, r = base.pool[0][k].astype(float), base.pool[1][k].astype(float)
    else:
        if not base.disperso:
            return None
        sd_geom = geometric_cv(base)[1]
        if s < sd_geom * (1 - 1e-9):
            return None
        cell = PATCH0[rng.integers(0, len(PATCH0), n_trips)]
        tx, ty = cell[:, 0], cell[:, 1]
        h, r = _cell_rule(base, cell.max(axis=1).astype(float))
        extra = np.sqrt(max(s ** 2 - sd_geom ** 2, 0.0)) / np.sqrt(2)
        if extra > 0:     # ruido gamma de media nula: regla − media + Gamma(media de la estadía, extra)
            c_mean = PATCH0.max(axis=1).mean()
            mh, mr = _cell_rule(base, c_mean)
            h = np.maximum(h - mh + _gamma(rng, mh, extra, n_trips), 0)
            r = np.maximum(r - mr + _gamma(rng, mr, extra, n_trips), 0)
    return {"tx": np.asarray(tx, np.int64), "ty": np.asarray(ty, np.int64),
            "h": np.round(h).astype(np.int64), "r": np.round(r).astype(np.int64)}


def cycle_lengths(cyc: dict) -> np.ndarray:
    return 2 * np.maximum(np.abs(cyc["tx"]), np.abs(cyc["ty"])) + cyc["h"] + cyc["r"]


def build_track(cyc: dict, patches: np.ndarray) -> np.ndarray:
    """Posiciones (Σ L_k, 2) de los ciclos, con el parche de cada viaje (0..3; el destino
    es el del parche 0 con los signos de `SIGNS[p]`, la geometría es simétrica)."""
    tx, ty, h, r = cyc["tx"], cyc["ty"], cyc["h"], cyc["r"]
    c = np.maximum(np.abs(tx), np.abs(ty))
    L = 2 * c + h + r
    start = np.concatenate([[0], np.cumsum(L)[:-1]])
    S = int(L.sum())
    k = np.repeat(np.arange(len(L)), L)
    v = np.arange(S) - start[k]
    ck, hk = c[k], h[k]
    # índice en el camino de ida (0..c−1) o −1 para el nido
    idx = np.full(S, -1, np.int64)
    out = v < ck
    idx[out] = v[out]
    stay = (v >= ck) & (v < ck + hk)
    idx[stay] = ck[stay] - 1
    back = (v >= ck + hk) & (v < 2 * ck + hk)
    idx[back] = ck[back] - 2 - (v[back] - ck[back] - hk[back])     # −1 en el último paso: nido
    uniq, tid = np.unique(np.stack([tx, ty], 1), axis=0, return_inverse=True)
    tid = tid.ravel()
    cmax = int(c.max())
    P = np.zeros((len(uniq), cmax, 2), np.int64)
    for j, (x, y) in enumerate(uniq):
        p = _path(int(x), int(y))
        P[j, :len(p)] = p
    pos = np.zeros((S, 2), np.int64)
    ok = idx >= 0
    pos[ok] = P[tid[k[ok]], idx[ok]]
    return pos * SIGNS[np.asarray(patches)[k]]


def simulate_cell(rng, variant: str, cv: float, n: float, R: int, faithful_patch: int = 0,
                  base: Base = GENERICA) -> Optional[dict]:
    """R réplicas pareadas (fiel y nulo) de una celda (variante, CV, n). Devuelve
    {X_fiel, X_nulo (W, R, 2), trips (bee, start, duration), W, periods (todas)} o None."""
    T = mean_period(variant, base)
    W = int(round(n * T))
    Xf = np.zeros((W, R, 2), np.int16)
    Xn = np.zeros((W, R, 2), np.int16)
    rows, allp = [], []
    for i in range(R):
        m = int(np.ceil(1.3 * n)) + 10
        while True:
            cyc = draw_cycles(rng, variant, cv, m, base)
            if cyc is None:
                return None
            L = cycle_lengths(cyc)
            off = int(rng.integers(0, L[0]))
            if L.sum() - off >= W:
                break
            m *= 2
        keep = np.cumsum(L) - L - off < W                 # ciclos que empiezan antes de W
        cyc = {k_: v_[keep] for k_, v_ in cyc.items()}
        L = L[keep]
        pf = np.full(len(L), faithful_patch)
        pn = rng.integers(0, 4, len(L))
        Xf[:, i] = build_track(cyc, pf)[off:off + W]
        Xn[:, i] = build_track(cyc, pn)[off:off + W]
        st = np.cumsum(L) - L - off
        rows.append(pd.DataFrame({"bee": i, "start": st, "duration": L}))
        allp.append(L)
    return {"X_fiel": Xf, "X_nulo": Xn, "trips": pd.concat(rows, ignore_index=True), "W": W,
            "periods": np.concatenate(allp)}


def d_prime(X: np.ndarray, trips: pd.DataFrame) -> tuple:
    """D'_i (M4) con T̄_i de los períodos que terminan en la ventana. Devuelve (D, T_i)."""
    W, R = X.shape[:2]
    Ti = bee_periods(trips, R, 0, W)
    max_lag = min(W - 1, required_max_lag(Ti))
    per = tamsd(X, max_lag, per_bee=True)
    return fidelity_index(per, Ti), Ti


def power(D_fiel, D_nulo, q: float = 0.95) -> dict:
    """Potencia = fracción de D_fiel > cuantil q de D_nulo (NaN excluidos)."""
    f = np.asarray(D_fiel, float)
    z = np.asarray(D_nulo, float)
    f, z = f[np.isfinite(f)], z[np.isfinite(z)]
    thr = float(np.quantile(z, q))
    return {"umbral": thr, "potencia": float(np.mean(f > thr)), "n_fiel": int(f.size), "n_nulo": int(z.size)}


def run_cell(rng, variant: str, cv: float, n: float, R: int, base: Base = GENERICA) -> dict:
    """Una celda del estudio: potencia, medianas de D'_i y CV realizado."""
    row = {"base": base.name, "variante": variant, "cv": cv, "n": n, "R": R, "n_menor_16": bool(n < 16)}
    sim = simulate_cell(rng, variant, cv, n, R, base=base)
    if sim is None:
        return {**row, "alcanzable": False}
    Df, Ti = d_prime(sim["X_fiel"], sim["trips"])
    Dn, _ = d_prime(sim["X_nulo"], sim["trips"])
    p = power(Df, Dn)
    per = sim["periods"]
    return {**row, "alcanzable": True, "T_medio": float(per.mean()),
            "cv_realizado": float(per.std() / per.mean()), "W": sim["W"],
            "A_T": float(np.exp(-2 * np.pi ** 2 * cv ** 2)),
            "chi_exacto": float(np.abs(np.mean(np.exp(2j * np.pi * per / per.mean())))),
            "D_fiel_mediana": float(np.nanmedian(Df)), "D_fiel_media": float(np.nanmean(Df)),
            "D_fiel_sd": float(np.nanstd(Df)), "D_nulo_mediana": float(np.nanmedian(Dn)),
            "D_nulo_sd": float(np.nanstd(Dn)), **p}
