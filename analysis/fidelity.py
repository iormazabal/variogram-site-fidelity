"""
fidelity.py — M4 del encargo: índice de fidelidad por abeja D'_i.

    D'_i = 1 − δ²_i(T) / δ²_i(∞),

- δ²_i(T): **mínimo** del MSD por lag de la abeja en los lags T ± 3;
- δ²_i(∞): la meseta, **promedio** del MSD de la abeja en los lags [2T, 4T) (como en
  S2, `v9bc.py`);
- dos variantes de T: el T̄ de la colonia (un solo T para todas) y el T̄_i de cada abeja
  (de su registro de ciclos). **La variante por abeja es la principal** cuando hay
  heterogeneidad de períodos;
- la colonia se resume con la fracción de abejas con D'_i > umbral (0.35 provisional; se
  calibra en el piloto v2.1, en el valle del histograma) y con la mediana. El índice de la colonia,
  D = 1 − MSD(T)/MSD(T/2), se conserva solo como descriptor (no estima la fracción de
  fieles; S2, V9).

En ventanas, T sale del registro de ciclos: períodos nido → nido (`period` de
`completed_trips`) que **terminan** en la ventana; `periodo="viaje"` usa la duración
salida → llegada. El estadístico (media o mediana) es un parámetro; por defecto,
la media (T̄), como en el plan y en S2.

**Firma estática**: con las posiciones fuera
del nido (ρ > 2) de cada abeja, Φ_i = |⟨r_i⟩|²/⟨|r_i|²⟩ y R₁,i = |⟨ê_i⟩| (`static_signature`),
y la descomposición de la varianza direccional dentro y entre abejas
(`directional_decomposition`). D′_i, Φ_i y R₁,i miden recurrencia direccional individual;
se atribuyen a memoria solo frente al nulo de individuo intercambiable
(`analysis/exchangeable.py`).
"""

from typing import Optional

import numpy as np
import pandas as pd

from analysis.cycles import completed_trips
from analysis.msd_lag import tamsd

HALF = 3            # T ± 3 lags
THRESHOLD = 0.35    # provisional


def _as_int_periods(T, n_bees: int) -> np.ndarray:
    T = np.broadcast_to(np.asarray(T, dtype=float), (n_bees,))
    out = np.full(n_bees, -1, dtype=int)
    ok = np.isfinite(T) & (T > HALF)
    out[ok] = np.round(T[ok]).astype(int)
    return out


def required_max_lag(T) -> int:
    """Lag máximo que necesita `fidelity_index` para los períodos T."""
    T = np.asarray(T, dtype=float)
    return int(np.ceil(4 * np.nanmax(T))) + HALF + 1


def fidelity_index(per_bee_msd: np.ndarray, T, half: int = HALF) -> np.ndarray:
    """D'_i desde el MSD por abeja, forma (max_lag+1, N). T es un escalar (variante de la
    colonia) o un arreglo por abeja (variante por abeja); se redondea al entero más
    cercano. Abejas sin T válido o con max_lag insuficiente: NaN."""
    m = np.asarray(per_bee_msd, dtype=float)
    L, N = m.shape
    Ti = _as_int_periods(T, N)
    D = np.full(N, np.nan)
    for T_ in np.unique(Ti[Ti > 0]):
        if 4 * T_ > L:
            continue
        sel = Ti == T_
        low = m[T_ - half:T_ + half + 1, sel].min(axis=0)
        plat = m[2 * T_:4 * T_, sel].mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            D[sel] = 1 - low / plat
    return D


def colony_descriptor(msd: np.ndarray, T: float) -> float:
    """Índice de la colonia (solo descriptor): D = 1 − MSD(T)/MSD(T/2)."""
    T_ = int(round(T))
    return float(1 - msd[T_] / msd[int(round(T / 2))])


def summarize(D: np.ndarray, threshold: float = THRESHOLD) -> dict:
    d = np.asarray(D, dtype=float)
    ok = np.isfinite(d)
    return {"fraccion_fieles": float(np.mean(d[ok] > threshold)) if ok.any() else float("nan"),
            "mediana": float(np.median(d[ok])) if ok.any() else float("nan"),
            "media": float(np.mean(d[ok])) if ok.any() else float("nan"),
            "n_validas": int(ok.sum()), "n_total": int(d.size), "umbral": threshold}


def bee_periods(trips, n_bees: int, t0: Optional[int] = None, t1: Optional[int] = None,
                stat: str = "mean", bees: Optional[np.ndarray] = None, periodo: str = "ciclo") -> np.ndarray:
    """T̄_i: media (o mediana) de los períodos de la abeja i (nido → nido por defecto)
    que terminan en [t0, t1). `bees` mapea columnas de posiciones a índices de abeja
    (submuestra); NaN si la abeja no tiene viajes terminados en la ventana."""
    c = completed_trips(trips, t0, t1, periodo=periodo)
    g = c.groupby("bee").period.agg(stat)
    ids = np.arange(n_bees) if bees is None else np.asarray(bees)
    return g.reindex(ids).to_numpy(dtype=float)


def colony_period(trips, t0: Optional[int] = None, t1: Optional[int] = None, stat: str = "mean",
                  periodo: str = "ciclo") -> float:
    """T̄ de la colonia: media (o mediana) de los períodos (nido → nido por defecto)
    que terminan en [t0, t1)."""
    return float(completed_trips(trips, t0, t1, periodo=periodo).period.agg(stat))


def fidelity_from_positions(positions, trips=None, t0: int = 0, window: Optional[int] = None,
                            T_colony: Optional[float] = None, T_bees: Optional[np.ndarray] = None,
                            bees: Optional[np.ndarray] = None, stat: str = "mean",
                            threshold: float = THRESHOLD, periodo: str = "ciclo",
                            rho_min: float = 2.0) -> dict:
    """D'_i con las dos variantes de T en la ventana [t0, t0+W). Si no se dan T_colony o
    T_bees, se toman de `trips` (viajes que terminan en la ventana). Devuelve D'_i por
    abeja (las dos variantes), los resúmenes y el índice de la colonia (descriptor), y la
    firma estática de la misma ventana (estudio de F_osc y de la firma estática): Φ_i, R₁,i y el número de posiciones fuera del
    nido (ρ > rho_min), con sus resúmenes (`resumen_Phi`, `resumen_R1`; sus umbrales se
    calibran en el piloto v2.1, así que la fracción usa `threshold` solo como referencia) y la
    descomposición de la varianza direccional (`direccional`)."""
    x = np.asarray(positions)
    W = x.shape[0] - t0 if window is None else window
    N = x.shape[1]
    if T_colony is None:
        T_colony = colony_period(trips, t0, t0 + W, stat, periodo)
    if T_bees is None:
        T_bees = bee_periods(trips, N, t0, t0 + W, stat, bees, periodo)
    max_lag = min(W - 1, required_max_lag(np.concatenate([[T_colony], np.asarray(T_bees, float)])))
    per = tamsd(x, max_lag, t0=t0, window=W, per_bee=True)
    D_col = fidelity_index(per, T_colony)
    D_bee = fidelity_index(per, T_bees)
    sig = static_signature(x, rho_min=rho_min, t0=t0, window=W)
    return {"t0": t0, "W": W, "T_colonia": float(T_colony), "T_abeja": np.asarray(T_bees, float),
            "D_colonia_T": D_col, "D_abeja_T": D_bee,
            "resumen_T_colonia": summarize(D_col, threshold), "resumen_T_abeja": summarize(D_bee, threshold),
            "D_descriptor_colonia": colony_descriptor(per.mean(axis=1), T_colony),
            "Phi": sig["Phi"], "R1": sig["R1"], "n_fuera": sig["n_fuera"],
            "resumen_Phi": summarize(sig["Phi"], threshold), "resumen_R1": summarize(sig["R1"], threshold),
            "direccional": directional_decomposition(sig) if np.any(sig["n_fuera"] > 0) else {}}


def fidelity_windows(positions, trips, window: int, step: int, t_start: int = 0,
                     t_end: Optional[int] = None, bees: Optional[np.ndarray] = None,
                     stat: str = "mean", threshold: float = THRESHOLD, periodo: str = "ciclo") -> pd.DataFrame:
    """Serie temporal de D': una fila por ventana con T̄ de la colonia, los
    resúmenes de las dos variantes, las medianas de Φ_i y R₁,i y la descomposición
    direccional (dentro / entre abejas). Ventanas sin viajes terminados: NaN."""
    from analysis.msd_lag import window_starts
    x = np.asarray(positions)
    rows = []
    for s in window_starts(x.shape[0], window, step, t_start, t_end):
        c = completed_trips(trips, int(s), int(s) + window, periodo=periodo)
        if len(c) == 0:
            rows.append({"t0": int(s)})
            continue
        r = fidelity_from_positions(x, trips, t0=int(s), window=window, bees=bees, stat=stat,
                                    threshold=threshold, periodo=periodo)
        rows.append({"t0": int(s), "T_colonia": r["T_colonia"],
                     **{f"colonia_{k}": v for k, v in r["resumen_T_colonia"].items()},
                     **{f"abeja_{k}": v for k, v in r["resumen_T_abeja"].items()},
                     "D_descriptor_colonia": r["D_descriptor_colonia"],
                     "Phi_mediana": r["resumen_Phi"]["mediana"], "R1_mediana": r["resumen_R1"]["mediana"],
                     "direccional_dentro": r["direccional"].get("dentro", np.nan),
                     "direccional_entre": r["direccional"].get("entre", np.nan)})
    return pd.DataFrame(rows)


# --- firma estática ---------------------------

RHO_MIN = 2.0       # posiciones fuera del nido: ρ > 2 (euclidiana), como M6 (spatial_v2)


def static_signature(positions, rho_min: float = RHO_MIN, t0: int = 0, window: Optional[int] = None,
                     origin=(0.0, 0.0)) -> dict:
    """Firma estática por abeja con las posiciones fuera del nido (ρ > rho_min) de la ventana
    [t0, t0+W) de `positions` (T, N, 2):

    - Φ_i = |⟨r_i⟩|²/⟨|r_i|²⟩ (sobre esas posiciones se cumple la identidad
      ⟨|r_a − r_b|²⟩_{a,b} = 2⟨r²⟩(1 − Φ_i): la meseta del MSD de posiciones
      descorrelacionadas);
    - R₁,i = |⟨ê_i⟩|, con los vectores unitarios ê = r/|r|.

    Devuelve {Phi, R1, n_fuera, r_media (N, 2), e_media (N, 2), r2_media}; NaN en las
    abejas sin posiciones fuera del nido."""
    x = np.asarray(positions)
    W = x.shape[0] - t0 if window is None else window
    x = x[t0:t0 + W].astype(float) - np.asarray(origin, float)
    rho = np.hypot(x[..., 0], x[..., 1])
    m = rho > rho_min
    n = m.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_mean = (x * m[..., None]).sum(axis=0) / n[:, None]
        r2 = np.where(m, rho ** 2, 0).sum(axis=0) / n
        e_mean = (np.where(m[..., None], x / np.where(m, rho, 1)[..., None], 0)).sum(axis=0) / n[:, None]
        phi = np.sum(r_mean ** 2, axis=1) / r2
    return {"Phi": phi, "R1": np.hypot(e_mean[:, 0], e_mean[:, 1]), "n_fuera": n,
            "r_media": r_mean, "e_media": e_mean, "r2_media": r2}


def directional_decomposition(signature: dict) -> dict:
    """Descomposición de la varianza direccional dentro y entre abejas (vectores unitarios
    fuera del nido, pesos w_i = n_i/Σn):

        1 − |ē|² = [1 − Σ w_i R₁,i²] + [Σ w_i R₁,i² − |ē|²]
          total         dentro              entre

    con ē = Σ w_i ⟨ê_i⟩ la dirección media de la colonia (identidad exacta de la varianza
    total de vectores). Además, R_entre = |media de ⟨ê_i⟩/|⟨ê_i⟩|| (longitud resultante de
    las direcciones medias de las abejas, sin pesos): ≈ 1 si todas apuntan igual, ≈ 0 si se
    reparten entre los parches."""
    n = np.asarray(signature["n_fuera"], float)
    e = np.asarray(signature["e_media"], float)
    ok = n > 0
    w = n[ok] / n[ok].sum()
    e, R1 = e[ok], np.hypot(e[ok, 0], e[ok, 1])
    ebar = (w[:, None] * e).sum(axis=0)
    within = float(1 - np.sum(w * R1 ** 2))
    between = float(np.sum(w * R1 ** 2) - np.sum(ebar ** 2))
    u = e[R1 > 0] / R1[R1 > 0, None]
    return {"total": float(1 - np.sum(ebar ** 2)), "dentro": within, "entre": between,
            "R_colonia": float(np.hypot(*ebar)), "R_entre": float(np.hypot(*u.mean(axis=0))),
            "n_abejas": int(ok.sum())}
