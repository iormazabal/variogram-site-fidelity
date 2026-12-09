"""
spatial_v2.py — M6 del encargo: métricas espaciales (S1.14–S1.17, S1.19).

No reemplaza ni modifica `spatial_func.py`.

- **Ocupación** (`occupancy_map`): número de abeja·pasos en cada celda, con la misma
  convención que el acumulador en línea del modelo (`results["occupancy"]`, índice
  [x − o, y − o] con o = `occupancy_origin`); `occupancy_from_results` lo lee.
- **Momentos angulares** (`angular_moments`): para las visitas con ρ = |r| >
  ρ_min (euclidiana, ρ_min = 2 por defecto), R_k = |⟨e^{ikθ}⟩|, k = 1..8, y el estadístico
  con signo S₄ = −⟨cos 4θ⟩ (1 con cuatro corredores diagonales exactos). Acepta puntos con
  pesos o un mapa de ocupación (`angular_moments_map`). **Nulo: `C-b`** (misma distancia de
  Chebyshev, ángulo uniforme; R₄ < 0.01), no el anillo uniforme (R₄ = π − 3, S1.19).
- **Por viaje** (`trip_metrics`): cada viaje es el tramo de posiciones [start, end] de su
  abeja (salida → llegada al nido; con la tabla del registro, `end`; sin `end`,
  start + duration). Para cada viaje: número de pasos, tensor de giro G (covarianza
  poblacional de las posiciones), λ₁ ≥ λ₂ y asfericidad 𝒜 = (λ₁ − λ₂)²/(λ₁ + λ₂)²
  (Rudnick y Gaspari 1986; NaN si el viaje es un solo punto). `asphericity_summary` da la
  media de 𝒜 y el cociente de promedios ⟨(λ₁ − λ₂)²⟩/⟨(λ₁ + λ₂)²⟩ (el que vale 4/7 para una
  caminata aleatoria larga).
- **Celdas nuevas** (`new_cells`): ΔS∪(M) = celdas que el M-ésimo viaje visita
  por primera vez. `scope="abeja"`: el territorio de cada abeja, M = índice de su viaje,
  promedio sobre abejas (NaN donde ninguna abeja tiene M viajes); `scope="colonia"`: el
  territorio común, viajes ordenados por salida. La predicción con viajes independientes
  es ⟨ΔS_M⟩ = Σ_c p_c (1 − p_c)^{M−1} (`new_cells_prediction`). La señal de la concentración frente al control de dirección al azar es la
  diferencia con el nulo, no la caída.
- **Hull y φ** (`hull_metrics`, S1.17): área A y perímetro L de la envolvente
  convexa de las celdas visitadas; B = Σ_aristas mcd(|Δx|, |Δy|) (puntos de la retícula en
  el borde); celdas dentro o sobre el borde = A + B/2 + 1 (Pick); φ = S/(A + B/2 + 1) ≤ 1,
  con S el número de celdas visitadas. Casos degenerados: un punto (A = 0, B = 0) o
  celdas colineales (A = 0, B = 2·mcd: el polígono ida y vuelta, L = 2·largo).
- **Nulo del hull por Monte Carlo** (`hull_null`, `null_comparison`): métricas del hull en
  réplicas de un modelo nulo simulado. **El área del hull y φ son descriptores de soporte:
  su referencia es `C-b`** (mismo soporte que R1), y no son pruebas de
  la concentración frente al control de dirección al azar. `lattice_walk_hull` da la referencia de caminatas libres en la retícula (perímetro
  medio √(6πn) y área πn·3/8 al orden dominante, D = 3/8).
- **Concentración de la ocupación** (`occupancy_concentration`):
  p_c = fracción de las posiciones **fuera del nido** (ρ > ρ_min, la misma regla que R_k)
  en la celda c. A₉₅ = el menor número de celdas cuya ocupación suma al menos el 95 %
  (celdas por p_c decreciente); e^H con H = −Σ p_c ln p_c (número efectivo de celdas). Con
  ocupación uniforme en n celdas, A₉₅ = ⌈0.95 n⌉ y e^H = n. Son estimadores de conteo
  (plug-in) que crecen con el número de posiciones, así que **se comparan siempre con igual
  esfuerzo de muestreo** (`concentration_equal_effort`: cada escenario se submuestrea sin
  reemplazo al mismo número de posiciones fuera del nido, n_rep veces; media y desviación
  típica). **Nulo: `C-b-E`**, junto con ΔS∪ y los mapas de ocupación.
"""

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial import QhullError


# ----------------------------------------------------------------------------- ocupación

def occupancy_map(positions, t0: int = 0, t1: Optional[int] = None, half: Optional[int] = None,
                  mask=None) -> dict:
    """Mapa de ocupación de posiciones (T, N, 2) en [t0, t1). `mask` (T, N) booleano
    opcional (por ejemplo, estados == foraging). Devuelve {counts, origin} con counts
    cuadrado de lado 2·half + 1 e índice [x − origin, y − origin]; `half` por defecto el
    máximo |coordenada| observado. Las celdas fuera del cuadrado se descartan."""
    x = np.asarray(positions)[t0:t1]
    if mask is not None:
        m = np.asarray(mask)[t0:t1]
        pts = x[m]
    else:
        pts = x.reshape(-1, 2)
    pts = pts.astype(np.int64)
    if half is None:
        half = int(np.abs(pts).max()) if pts.size else 0
    side = 2 * half + 1
    ij = pts + half
    inside = np.all((ij >= 0) & (ij < side), axis=1)
    lin = ij[inside, 0] * side + ij[inside, 1]
    counts = np.bincount(lin, minlength=side * side).reshape(side, side)
    return {"counts": counts, "origin": -half}


def occupancy_from_results(results, forage: bool = False) -> dict:
    """Acumulador en línea del modelo (config.acumular_ocupacion)."""
    key = "occupancy_foraging" if forage else "occupancy"
    return {"counts": np.asarray(results[key]), "origin": int(np.asarray(results["occupancy_origin"])[0])}


def map_points(occ: dict):
    """Celdas con cuenta > 0 y sus cuentas: (points (n, 2), weights (n,))."""
    counts = np.asarray(occ["counts"])
    ij = np.argwhere(counts > 0)
    return ij + occ["origin"], counts[ij[:, 0], ij[:, 1]].astype(np.float64)


# ------------------------------------------------------------------- momentos angulares

def angular_moments(points, weights=None, k_max: int = 8, rho_min: float = 2.0,
                    origin: Sequence[float] = (0.0, 0.0)) -> dict:
    """R_k (k = 1..k_max) y S₄ = −⟨cos 4θ⟩ de los puntos con ρ > rho_min.
    Devuelve {R (k_max,), S4, n (peso total usado), phase (k_max,)}."""
    p = np.asarray(points, np.float64).reshape(-1, 2) - np.asarray(origin, np.float64)
    w = np.ones(len(p)) if weights is None else np.asarray(weights, np.float64).ravel()
    keep = np.hypot(p[:, 0], p[:, 1]) > rho_min
    p, w = p[keep], w[keep]
    if w.sum() == 0:
        nan = np.full(k_max, np.nan)
        return {"R": nan, "S4": float("nan"), "n": 0.0, "phase": nan}
    th = np.arctan2(p[:, 1], p[:, 0])
    k = np.arange(1, k_max + 1)
    m = (w[None, :] * np.exp(1j * np.outer(k, th))).sum(axis=1) / w.sum()
    S4 = -float(np.sum(w * np.cos(4 * th)) / w.sum())
    return {"R": np.abs(m), "S4": S4, "n": float(w.sum()), "phase": np.angle(m)}


def angular_moments_map(occ: dict, **kw) -> dict:
    """`angular_moments` sobre un mapa de ocupación (visitas = abeja·pasos)."""
    pts, w = map_points(occ)
    return angular_moments(pts, w, **kw)


# --------------------------------------------------------------------------- por viaje

def _trip_bounds(trips, n_steps: int):
    c = pd.DataFrame(trips).reset_index(drop=True)
    start = c.start.to_numpy(np.int64)
    end = c.end.to_numpy(np.int64) if "end" in c else start + c.duration.to_numpy(np.int64)
    ok = (end >= start) & (start >= 0) & (end < n_steps)
    if "result" in c:
        ok &= (c.result != "censurado").to_numpy()
    return c, start, end, ok


def _trip_samples(positions, trips, bee_ids=None):
    """Para cada viaje válido (ver `_trip_bounds`), las posiciones de su tramo
    [start, end]. Devuelve (tabla, ok, trip_id (M,), xy (M, 2)) concatenados."""
    X = np.asarray(positions)
    T, N = X.shape[:2]
    c, start, end, ok = _trip_bounds(trips, T)
    col = c.bee.to_numpy(np.int64)
    if bee_ids is not None:                            # submuestra: bee → columna
        lut = {int(b): j for j, b in enumerate(np.asarray(bee_ids))}
        col = np.array([lut.get(int(b), -1) for b in col], dtype=np.int64)
    ok &= (col >= 0) & (col < N)
    idx = np.flatnonzero(ok)
    lens = end[idx] - start[idx] + 1
    tid = np.repeat(idx, lens)
    t = np.repeat(start[idx] - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens) + np.arange(lens.sum())
    xy = X[t, col[tid]].astype(np.float64)
    return c, ok, tid, xy


def trip_metrics(positions, trips, bee_ids=None) -> pd.DataFrame:
    """Tabla de viajes con n_pasos, lambda1, lambda2 y asfericidad (NaN en los viajes sin
    tramo válido o de un solo punto). `bee_ids`: abeja de cada columna de `positions`
    (submuestra, `results["tracked_bees"]`)."""
    c, ok, tid, xy = _trip_samples(positions, trips, bee_ids)
    n = len(c)
    cnt = np.bincount(tid, minlength=n).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = np.bincount(tid, xy[:, 0], n) / cnt
        my = np.bincount(tid, xy[:, 1], n) / cnt
        dx, dy = xy[:, 0] - mx[tid], xy[:, 1] - my[tid]
        gxx = np.bincount(tid, dx * dx, n) / cnt
        gyy = np.bincount(tid, dy * dy, n) / cnt
        gxy = np.bincount(tid, dx * dy, n) / cnt
        tr, disc = gxx + gyy, np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2)
        l1, l2 = (tr + disc) / 2, (tr - disc) / 2
        A = np.where(tr > 0, (l1 - l2) ** 2 / tr ** 2, np.nan)
    out = c.copy()
    out["n_pasos"] = np.where(ok, cnt, np.nan)
    out["lambda1"] = np.where(ok, l1, np.nan)
    out["lambda2"] = np.where(ok, l2, np.nan)
    out["asfericidad"] = np.where(ok, A, np.nan)
    return out


def asphericity_summary(metrics: pd.DataFrame) -> dict:
    """Media de 𝒜 por viaje y cociente de promedios ⟨(λ₁−λ₂)²⟩/⟨(λ₁+λ₂)²⟩ (viajes con
    λ₁ + λ₂ > 0)."""
    m = metrics[np.isfinite(metrics.asfericidad)]
    l1, l2 = m.lambda1.to_numpy(), m.lambda2.to_numpy()
    return {"n_viajes": int(len(m)), "media": float(m.asfericidad.mean()),
            "cociente_promedios": float(np.sum((l1 - l2) ** 2) / np.sum((l1 + l2) ** 2))}


# ----------------------------------------------------------------------- celdas nuevas

def new_cells(positions, trips, scope: str = "abeja", bee_ids=None) -> np.ndarray:
    """ΔS∪(M), M = 1, 2, … (índice 0 ↔ M = 1). Ver el docstring del módulo."""
    if scope not in ("abeja", "colonia"):
        raise ValueError("scope debe ser 'abeja' o 'colonia'")
    c, ok, tid, xy = _trip_samples(positions, trips, bee_ids)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return np.zeros(0)
    cell = xy.astype(np.int64)
    off = cell.min(axis=0)
    span = cell.max(axis=0) - off + 1
    lin = (cell[:, 0] - off[0]) * span[1] + (cell[:, 1] - off[1])
    sub = c.loc[idx]
    if scope == "colonia":
        order = np.lexsort((sub.bee.to_numpy(), sub.start.to_numpy()))
        rank = np.empty(len(c), np.int64)
        rank[idx[order]] = np.arange(idx.size)
        r = rank[tid]
        first = np.full(span[0] * span[1], np.iinfo(np.int64).max)
        np.minimum.at(first, lin, r)
        firsts = first[first != np.iinfo(np.int64).max]
        return np.bincount(firsts, minlength=idx.size).astype(np.float64)
    # por abeja: índice del viaje dentro de su abeja (orden de salida)
    bees = sub.bee.to_numpy()
    order = np.lexsort((sub.start.to_numpy(), bees))
    k = np.empty(len(c), np.int64)
    sb = bees[order]
    newgrp = np.r_[True, sb[1:] != sb[:-1]]
    grp_start = np.maximum.accumulate(np.where(newgrp, np.arange(sb.size), 0))
    k[idx[order]] = np.arange(sb.size) - grp_start
    ub, binv = np.unique(bees, return_inverse=True)
    bee_of = np.empty(len(c), np.int64)
    bee_of[idx] = binv
    key = bee_of[tid] * (span[0] * span[1]) + lin           # (abeja, celda)
    kk = k[tid]
    o = np.lexsort((kk, key))
    key_s, k_s = key[o], kk[o]
    first_mask = np.r_[True, key_s[1:] != key_s[:-1]]
    k_first = k_s[first_mask]
    n_trips = np.bincount(binv, minlength=ub.size)
    M = int(n_trips.max())
    tot = np.zeros(M)
    np.add.at(tot, k_first, 1.0)
    n_bees_at = (n_trips[:, None] > np.arange(M)[None, :]).sum(axis=0)
    return tot / n_bees_at


def new_cells_prediction(p_c, M_max: int) -> np.ndarray:
    """⟨ΔS_M⟩ = Σ_c p_c (1 − p_c)^{M−1}, M = 1..M_max (viajes independientes, S1.16)."""
    p = np.asarray(p_c, np.float64)
    M = np.arange(1, M_max + 1)
    return np.array([np.sum(p * (1 - p) ** (m - 1)) for m in M])


# -------------------------------------------------------------------------- hull y φ

def hull_metrics(cells) -> dict:
    """Área, perímetro, B (Pick), celdas en el hull (A + B/2 + 1), S y φ de un conjunto de
    celdas enteras (se eliminan duplicados). Ver el docstring del módulo."""
    pts = np.unique(np.asarray(cells, np.int64).reshape(-1, 2), axis=0)
    S = len(pts)
    if S == 0:
        return {"S": 0, "area": 0.0, "perimetro": 0.0, "B": 0, "celdas_hull": 0, "phi": float("nan")}
    try:
        h = ConvexHull(pts)
        V = pts[h.vertices]
        area, perim = float(h.volume), float(h.area)
    except (QhullError, ValueError):                   # un punto o celdas colineales
        a = pts[np.argmax(np.hypot(*(pts - pts[0]).T))]  # extremos del segmento
        b = pts[np.argmax(np.hypot(*(pts - a).T))]
        V = np.array([a, b]) if S > 1 else pts[:1]
        area = 0.0
        perim = 2.0 * float(np.hypot(*(b - a))) if S > 1 else 0.0
    E = np.roll(V, -1, axis=0) - V
    B = int(np.sum(np.gcd(np.abs(E[:, 0]), np.abs(E[:, 1])))) if len(V) > 1 else 0
    n_hull = area + B / 2 + 1
    return {"S": S, "area": area, "perimetro": perim, "B": B, "celdas_hull": n_hull,
            "phi": S / n_hull}


def hull_positions(positions, t0: int = 0, t1: Optional[int] = None, per_bee: bool = False):
    """`hull_metrics` de las celdas visitadas en [t0, t1): de la colonia (unión) o, con
    per_bee, un DataFrame con una fila por abeja."""
    X = np.asarray(positions)[t0:t1]
    if not per_bee:
        return hull_metrics(X.reshape(-1, 2))
    return pd.DataFrame([hull_metrics(X[:, i]) for i in range(X.shape[1])])


def hull_null(simulate: Callable, n_sim: int, rng, per_bee: bool = False) -> pd.DataFrame:
    """Nulo del hull por Monte Carlo: `simulate(rng)` devuelve posiciones (T, N, 2) de una
    réplica del modelo nulo (`C-b`: el hull es un descriptor de soporte). Una fila por réplica
    (métricas de la colonia) o, con per_bee, las medias sobre abejas de cada réplica."""
    rows = []
    for _ in range(n_sim):
        r = hull_positions(simulate(rng), per_bee=per_bee)
        rows.append(r.mean(numeric_only=True).to_dict() if per_bee else r)
    return pd.DataFrame(rows)


def null_comparison(observed: float, null_values) -> dict:
    """Posición de un valor observado en la distribución nula: z, cuantiles 5 % y 95 %, y
    p-valores de Monte Carlo a una cola, (1 + #{nulo ≤ obs})/(1 + n) y (1 + #{nulo ≥ obs})/(1 + n).
    z es NaN si el nulo tiene menos de dos valores o dispersión nula (p. ej., el área del hull
    de la colonia en `C-b`, fija por el soporte: 676)."""
    v = np.asarray(null_values, np.float64).ravel()
    n = v.size
    sd = v.std(ddof=1) if n > 1 else 0.0
    return {"z": float((observed - v.mean()) / sd) if sd > 0 else float("nan"),
            "q05": float(np.quantile(v, 0.05)), "q95": float(np.quantile(v, 0.95)),
            "p_menor": float((1 + np.sum(v <= observed)) / (1 + n)),
            "p_mayor": float((1 + np.sum(v >= observed)) / (1 + n))}


def lattice_walk_hull(n_steps: int, n_walkers: int, n_sim: int, rng) -> pd.DataFrame:
    """Referencia: hull de n_walkers caminatas libres de 8 vecinos de n_steps pasos que
    parten del origen (sin retorno al nido). Al orden dominante, con un caminante:
    ⟨L⟩ = √(6πn) y ⟨A⟩ = 3πn/8 (la retícula agrega 2–4 % al área)."""
    steps = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)])
    rows = []
    for _ in range(n_sim):
        X = np.cumsum(steps[rng.integers(0, 8, size=(n_steps, n_walkers))], axis=0)
        X = np.concatenate([np.zeros((1, n_walkers, 2), np.int64), X])
        rows.append(hull_metrics(X.reshape(-1, 2)))
    return pd.DataFrame(rows)


# ------------------------------------------------- concentración de la ocupación

def off_nest_points(positions, rho_min: float = 2.0, origin: Sequence[float] = (0.0, 0.0),
                    t0: int = 0, t1: Optional[int] = None, mask=None) -> np.ndarray:
    """Posiciones (M, 2) enteras con ρ > rho_min (euclidiana desde `origin`) de posiciones
    (T, N, 2) en [t0, t1) o de un arreglo (M, 2); `mask` (T, N) opcional."""
    x = np.asarray(positions)
    if x.ndim == 3:
        x = x[t0:t1]
        x = x[np.asarray(mask)[t0:t1]] if mask is not None else x.reshape(-1, 2)
    x = x.reshape(-1, 2).astype(np.int64)
    d = x - np.asarray(origin, np.float64)
    return x[np.hypot(d[:, 0], d[:, 1]) > rho_min]


def occupancy_concentration(points, weights=None, rho_min: float = 2.0,
                            origin: Sequence[float] = (0.0, 0.0), frac: float = 0.95) -> dict:
    """A₉₅ (con `frac`) y e^H de la ocupación de los puntos con ρ > rho_min (celdas
    enteras; `weights` = abeja·pasos por punto, por ejemplo las cuentas de un mapa). Devuelve
    {A95, eH, H, n (peso total fuera del nido), n_celdas}; NaN si no hay peso."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    w = np.ones(len(p)) if weights is None else np.asarray(weights, np.float64).ravel()
    d = p - np.asarray(origin, np.float64)
    keep = (np.hypot(d[:, 0], d[:, 1]) > rho_min) & (w > 0)
    cells, w = p[keep].astype(np.int64), w[keep]
    tot = w.sum()
    if tot == 0:
        return {"A95": float("nan"), "eH": float("nan"), "H": float("nan"), "n": 0.0, "n_celdas": 0}
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    occ = np.bincount(inv.ravel(), weights=w)
    q = np.sort(occ)[::-1]
    cum = np.cumsum(q)
    A = int(np.searchsorted(cum, frac * tot * (1 - 1e-12)) + 1)   # tolerancia de redondeo
    pc = occ / tot
    H = float(-np.sum(pc * np.log(pc)))
    return {"A95": A, "eH": float(np.exp(H)), "H": H, "n": float(tot), "n_celdas": int(occ.size)}


def occupancy_concentration_map(occ: dict, **kw) -> dict:
    """`occupancy_concentration` sobre un mapa de ocupación (sin igualar el esfuerzo)."""
    pts, w = map_points(occ)
    return occupancy_concentration(pts, w, **kw)


def concentration_equal_effort(samples: dict, rng, n: Optional[int] = None, n_rep: int = 20,
                               rho_min: float = 2.0, origin: Sequence[float] = (0.0, 0.0),
                               frac: float = 0.95) -> pd.DataFrame:
    """Igual esfuerzo de muestreo: `samples` = {escenario: posiciones (T, N, 2) o
    (M, 2)}. Se toman las posiciones fuera del nido de cada escenario, se submuestrean sin
    reemplazo n de ellas (por defecto, el mínimo entre escenarios) y se calculan A₉₅ y e^H;
    se repite n_rep veces. Una fila por escenario: n, n_fuera (disponibles), A95_media,
    A95_sd, eH_media, eH_sd (sd entre submuestras, ddof = 1; 0 si n = n_fuera)."""
    pts = {k: off_nest_points(v, rho_min, origin) for k, v in samples.items()}
    n_av = {k: len(v) for k, v in pts.items()}
    n = min(n_av.values()) if n is None else int(n)
    if n > min(n_av.values()):
        raise ValueError(f"n = {n} supera las posiciones fuera del nido disponibles ({n_av})")
    rows = []
    for k, v in pts.items():
        vals = []
        for _ in range(n_rep):
            sub = v[rng.choice(len(v), size=n, replace=False)] if n < len(v) else v
            c = occupancy_concentration(sub, rho_min=-np.inf, frac=frac)
            vals.append((c["A95"], c["eH"]))
        a = np.array(vals, np.float64)
        sd = a.std(axis=0, ddof=1) if n_rep > 1 else np.full(2, np.nan)
        rows.append({"escenario": k, "n": n, "n_fuera": n_av[k], "A95_media": a[:, 0].mean(),
                     "A95_sd": sd[0], "eH_media": a[:, 1].mean(), "eH_sd": sd[1]})
    return pd.DataFrame(rows)
