"""
aggregate.py

Combina resultados calculados réplica por réplica en un resumen a nivel de
escenario (media ± desviación estándar entre réplicas). Construido a partir
de las funciones ya existentes de `temporal_func.py` / `spatial_func.py` /
`spa_temp_func.py` — este módulo NO recalcula nada por su cuenta, solo llama
a esas funciones una vez por réplica y combina los resultados.

Patrones de agregación (acordados con el usuario, ver discusión previa):

- Categoría A — series temporales colectivas (una curva por réplica, todas
  en la MISMA malla de tiempo): se promedian punto a punto en el tiempo.
  Ver `aggregate_time_series`.

- Categoría B — un ajuste/escalar por réplica (ej. gamma1, gamma2 del MSD):
  se ajusta CADA réplica por separado y se promedian los resultados. Esto
  sigue el principio de evitar "pseudoreplicación sacrificial" (promediar los
  datos crudos de todas las réplicas antes de ajustar mezclaría la
  variabilidad entre réplicas y no permitiría reportar una desviación
  estándar honesta entre ellas). Ver `aggregate_scalars`.

- Categoría C — datos agrupados de todas las abejas dentro de una réplica
  (ej. tiempos entre descubrimientos): se calcula un resumen (mediana, media,
  cuantiles) por réplica primero, y esos resúmenes son los que se promedian
  entre réplicas. Ver `discovery_intervals_ensemble`.

- Categoría D — normalización por un dominio de referencia: se usa un
  dominio COMPARTIDO entre las réplicas de un mismo escenario (el mayor
  alcance observado entre todas ellas), en vez de que cada réplica se
  normalice por su propio alcance. Ver `normalized_coverage_ensemble`.
"""

from typing import Callable, List, Optional
from contextlib import contextmanager
import warnings

import numpy as np
import pandas as pd

from .io import Replica
from .temporal_func import (
    fixed_window_msd,
    fit_segmented_msd,
    fit_two_regimes_before_oscillations,
    compute_discovery_intervals,
    compute_multiscale_fpt,
    compute_local_exponent,
)
from .spatial_func import (
    compute_normalized_coverage,
    compute_state_dynamics,
    compute_explored_area,
    compute_hull_filling,
    compute_anisotropy_hull_perimeter,
    compute_spatial_redundancy,
    compute_new_territory_rate,
    compute_collective_efficiency,
    compute_explored_area_auc,
    compute_perimeter_comparison,
)
from .spa_temp_func import (
    compute_window_exploration_metrics,
    compute_state_composition_by_window,
)


# ============================================================
# == UTILIDADES GENÉRICAS ====================================
# ============================================================

def aggregate_time_series(per_replica_series: List[np.ndarray]) -> dict:
    """
    Combina una serie temporal calculada en cada réplica (todas de igual
    longitud, en la misma malla de tiempo) en media y desviación estándar
    punto por punto.

    Nota: si TODAS las réplicas tienen NaN en el mismo punto (por ejemplo,
    una métrica indefinida en t=0, como la anisotropía con menos de 2 sitios
    visitados), el resultado en ese punto es NaN — es el comportamiento
    correcto, no un error; se silencia la advertencia de numpy asociada
    porque es un caso esperado, no señal de un problema real.
    """
    stacked = np.vstack(per_replica_series).astype(float)
    n = stacked.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(stacked, axis=0)
        std = np.nanstd(stacked, axis=0, ddof=1) if n > 1 else np.zeros(stacked.shape[1])
    return {
        "mean": mean,
        "std": std,
        "n_replicas": n,
        "stacked": stacked,
    }


def aggregate_scalars(values: List[float]) -> dict:
    """
    Combina un escalar ya calculado (ajustado) en cada réplica, en media y
    desviación estándar entre réplicas.
    """
    arr = np.asarray(values, dtype=float)
    valid = arr[np.isfinite(arr)]
    n = len(valid)
    return {
        "mean": float(np.nanmean(valid)) if n > 0 else np.nan,
        "std": float(np.nanstd(valid, ddof=1)) if n > 1 else 0.0,
        "n_replicas": n,
        "n_total": len(arr),
        "values": arr,
    }


def aggregate_tables(tables: List[pd.DataFrame], index_cols: List[str]) -> dict:
    """
    Generaliza `aggregate_time_series` a cualquier tabla indexada por algo que
    sea IGUAL entre réplicas del mismo escenario (tiempo, número de ventana,
    radio de FPT...). Cada tabla debe tener las mismas columnas y las mismas
    filas (mismo eje); se promedian columna por columna, fila por fila, entre
    réplicas. `index_cols` son las columnas que identifican la fila (no se
    promedian, se copian tal cual de la primera tabla).
    """
    value_cols = [c for c in tables[0].columns if c not in index_cols]
    n = len(tables)

    mean_df = tables[0][index_cols].copy().reset_index(drop=True)
    std_df = tables[0][index_cols].copy().reset_index(drop=True)

    for col in value_cols:
        stacked = np.vstack([t[col].to_numpy(dtype=float) for t in tables])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean_df[col] = np.nanmean(stacked, axis=0)
            std_df[col] = np.nanstd(stacked, axis=0, ddof=1) if n > 1 else 0.0

    return {"mean": mean_df, "std": std_df, "n_replicas": n}


# ============================================================
# == CATEGORÍA B: AJUSTE DE DOS REGÍMENES DEL MSD ============
# ============================================================

def fit_msd_regimes_with_fallback(msd: np.ndarray, **kwargs) -> dict:
    """
    Intenta el ajuste de dos regímenes CON detección de oscilación
    (`fit_two_regimes_before_oscillations`). Si esa réplica no muestra una
    oscilación clara (algo esperable, por ejemplo, en escenarios sin
    reclutamiento — no hay nada que dispare un ciclo ida-vuelta regular), cae
    de vuelta al ajuste simple de dos regímenes sin buscar oscilación
    (`fit_segmented_msd`), en vez de fallar. Esto reemplaza el rol que tenía
    `Plots.MSD_linear` en el pipeline anterior.
    """
    try:
        fit = fit_two_regimes_before_oscillations(msd, verbose=False, **kwargs)
        fit["used_oscillation_detection"] = True
    except ValueError:
        min_points = kwargs.get("min_points", 5)
        fit = fit_segmented_msd(msd, min_points=min_points, verbose=False)
        fit["used_oscillation_detection"] = False
        fit["t_peak"] = np.nan
    return fit


def msd_ensemble_analysis(
    replicas: List[Replica],
    window: int,
    max_steps: int,
    **fit_kwargs,
) -> dict:
    """
    Análisis de MSD sobre un conjunto de réplicas del mismo escenario.

    Devuelve, por separado:
    - "msd_curve": la curva de MSD promedio ± std entre réplicas, punto por
      punto en el lag (Categoría A) — útil para ver "cómo se ve" el MSD típico.
    - "gamma1"/"gamma2"/"t_break"/"t_peak": el ajuste de dos regímenes hecho
      en CADA réplica por separado, promediado después (Categoría B) — es el
      que hay que reportar como resultado inferencial (con su propia std).
    """
    per_replica_msd = []
    per_replica_fits = []

    for rep in replicas:
        msd = fixed_window_msd(
            rep.all_positions, window=window, max_steps=max_steps, bee=None
        )
        per_replica_msd.append(msd[1:])  # descartamos lag=0 (siempre 0, no aporta)

        fit = fit_msd_regimes_with_fallback(msd[1:], **fit_kwargs)
        fit["replica_id"] = rep.replica_id
        per_replica_fits.append(fit)

    msd_curve = aggregate_time_series(per_replica_msd)

    n_with_oscillation = sum(f["used_oscillation_detection"] for f in per_replica_fits)

    return {
        "msd_curve": msd_curve,
        "gamma1": aggregate_scalars([f["gamma1"] for f in per_replica_fits]),
        "gamma2": aggregate_scalars([f["gamma2"] for f in per_replica_fits]),
        "t_break": aggregate_scalars([f["t_break"] for f in per_replica_fits]),
        "t_peak": aggregate_scalars([f["t_peak"] for f in per_replica_fits]),
        "n_replicas": len(per_replica_fits),
        "n_with_oscillation_detected": n_with_oscillation,
        "per_replica_fits": per_replica_fits,
    }


# ============================================================
# == CATEGORÍA C: DATOS AGRUPADOS POR ABEJA DENTRO DE C/REPLICA
# ============================================================

def discovery_intervals_ensemble(replicas: List[Replica]) -> dict:
    """
    `compute_discovery_intervals` junta los intervalos de TODAS las abejas de
    una réplica en una sola bolsa. Acá calculamos un resumen por réplica
    (mediana, media, cuantiles 90/95) primero, y esos resúmenes son los que
    se promedian entre réplicas — no juntamos las 50 réplicas en una bolsa
    aún más grande, para no perder la noción de "esto es una observación
    independiente".
    """
    rows = []
    for rep in replicas:
        d_result = compute_discovery_intervals(rep.all_positions)
        tau = np.asarray(d_result["tau"], dtype=float)
        rows.append({
            "replica_id": rep.replica_id,
            "n_intervals": len(tau),
            "mean_tau": float(np.mean(tau)) if len(tau) else np.nan,
            "median_tau": float(np.median(tau)) if len(tau) else np.nan,
            "q90_tau": float(np.quantile(tau, 0.90)) if len(tau) else np.nan,
            "q95_tau": float(np.quantile(tau, 0.95)) if len(tau) else np.nan,
        })

    per_replica = pd.DataFrame(rows)

    aggregated = {
        col: aggregate_scalars(per_replica[col].to_numpy())
        for col in ["mean_tau", "median_tau", "q90_tau", "q95_tau"]
    }

    return {"per_replica": per_replica, "aggregated": aggregated}


# ============================================================
# == CATEGORÍA D: COBERTURA NORMALIZADA CON DOMINIO COMPARTIDO
# ============================================================

def normalized_coverage_ensemble(replicas: List[Replica], margin: int = 0) -> dict:
    """
    `compute_normalized_coverage` define un radio de referencia (Euclidiano y
    Chebyshev) a partir del alcance máximo observado DENTRO de esa réplica.
    Acá, en cambio, usamos un dominio de referencia COMPARTIDO entre todas
    las réplicas del escenario: el mayor alcance observado entre TODAS ellas.
    La razón (acordada con el usuario): como el modelo no impone condiciones
    de borde a los agentes, no hay un tamaño de dominio fijado a priori; el
    dominio de referencia común permite comparar la cobertura entre réplicas
    bajo un mismo marco, en vez de que cada una tenga su propia escala.
    """
    raw_results = [
        compute_normalized_coverage(rep.all_positions, margin=margin)
        for rep in replicas
    ]

    max_radius_euclidean = max(r["radius_euclidean"] for r in raw_results)
    max_radius_chebyshev = max(r["radius_chebyshev"] for r in raw_results)

    shared_half_width_euclidean = int(np.ceil(max_radius_euclidean)) + int(margin)
    shared_n_ref_euclidean = (2 * shared_half_width_euclidean + 1) ** 2

    shared_half_width_chebyshev = int(np.ceil(max_radius_chebyshev)) + int(margin)
    shared_n_ref_chebyshev = (2 * shared_half_width_chebyshev + 1) ** 2

    per_replica_coverage_euclidean = [
        r["union_sites"] / shared_n_ref_euclidean for r in raw_results
    ]
    per_replica_coverage_chebyshev = [
        r["union_sites"] / shared_n_ref_chebyshev for r in raw_results
    ]

    return {
        "shared_half_width_euclidean": shared_half_width_euclidean,
        "shared_n_ref_euclidean": shared_n_ref_euclidean,
        "shared_half_width_chebyshev": shared_half_width_chebyshev,
        "shared_n_ref_chebyshev": shared_n_ref_chebyshev,
        "coverage_euclidean": aggregate_time_series(per_replica_coverage_euclidean),
        "coverage_chebyshev": aggregate_time_series(per_replica_coverage_chebyshev),
        "per_replica_raw": raw_results,
    }


# ============================================================
# == CATEGORÍA A: EJEMPLO ADICIONAL — DINÁMICA DE ESTADOS ====
# ============================================================

def state_dynamics_ensemble(replicas: List[Replica]) -> dict:
    """N_s(t) y f_s(t), promediados punto a punto en el tiempo entre réplicas."""
    per_replica_fractions = []
    states_ref = None

    for rep in replicas:
        if rep.all_states is None:
            raise ValueError(f"La réplica {rep.replica_id} no tiene all_states guardado.")
        result = compute_state_dynamics(rep.all_states)
        if states_ref is None:
            states_ref = result["states"]
        elif not np.array_equal(states_ref, result["states"]):
            raise ValueError(
                "Las réplicas tienen conjuntos de estados distintos entre sí; "
                "no se pueden promediar directamente."
            )
        per_replica_fractions.append(result["fractions"])  # (n_times, n_states)

    stacked = np.stack(per_replica_fractions, axis=0)  # (n_replicas, n_times, n_states)
    return {
        "states": states_ref,
        "mean": np.nanmean(stacked, axis=0),
        "std": np.nanstd(stacked, axis=0, ddof=1) if stacked.shape[0] > 1 else np.zeros(stacked.shape[1:]),
        "n_replicas": stacked.shape[0],
    }


# ============================================================
# == MÁS CATEGORÍA A: geometría del territorio explorado =====
# ============================================================
# Todas comparten la misma receta: calcular compute_X en cada réplica, y
# promediar sus arreglos/tablas punto por punto (mismos snapshots/tiempos en
# todas las réplicas del mismo escenario, porque dependen solo de max_steps y
# n_snapshots, iguales para todas).

def explored_area_ensemble(replicas: List[Replica], cell_area: float = 1.0) -> dict:
    results = [compute_explored_area(r.all_positions, cell_area=cell_area) for r in replicas]
    return {
        "union_sites": aggregate_time_series([r["union_sites"] for r in results]),
        "explored_area": aggregate_time_series([r["explored_area"] for r in results]),
        "n_replicas": len(results),
    }


def hull_filling_ensemble(replicas: List[Replica], cell_area: float = 1.0, n_snapshots: int = 60) -> dict:
    results = [
        compute_hull_filling(r.all_positions, cell_area=cell_area, n_snapshots=n_snapshots)
        for r in replicas
    ]
    agg = aggregate_tables([r["table"] for r in results], index_cols=["time"])
    agg["n_replicas"] = len(results)
    return agg


def anisotropy_ensemble(replicas: List[Replica], cell_size: float = 1.0, n_snapshots: int = 60) -> dict:
    results = [
        compute_anisotropy_hull_perimeter(r.all_positions, cell_size=cell_size, n_snapshots=n_snapshots)
        for r in replicas
    ]
    agg = aggregate_tables([r["table"] for r in results], index_cols=["time"])
    agg["n_replicas"] = len(results)
    return agg


def spatial_redundancy_ensemble(replicas: List[Replica]) -> dict:
    results = [compute_spatial_redundancy(r.all_positions) for r in replicas]

    time_keys = [
        "union_sites", "sum_individual_sites", "overlap",
        "union_sites_exploration", "sum_individual_sites_exploration",
        "overlap_exploration",
    ]
    out = {k: aggregate_time_series([r[k] for r in results]) for k in time_keys}

    # final_individual_sites es por-abeja (largo n_bees, no n_times): primero
    # se resume DENTRO de cada réplica (media entre sus abejas, Categoría C),
    # y esos 1 valor-por-réplica es lo que se promedia entre réplicas.
    mean_final_per_replica = [float(np.mean(r["final_individual_sites"])) for r in results]
    out["mean_final_individual_sites"] = aggregate_scalars(mean_final_per_replica)
    out["n_replicas"] = len(results)
    return out


def new_territory_rate_ensemble(replicas: List[Replica]) -> dict:
    results = [compute_new_territory_rate(r.all_positions) for r in replicas]
    return {
        "distinct_sites": aggregate_time_series([r["distinct_sites"] for r in results]),
        "new_sites": aggregate_time_series([r["new_sites"] for r in results]),
        "initial_sites": aggregate_scalars([r["initial_sites"] for r in results]),
        "total_new_sites": aggregate_scalars([r["total_new_sites"] for r in results]),
        "n_replicas": len(results),
    }


def collective_efficiency_ensemble(replicas: List[Replica]) -> dict:
    results = [compute_collective_efficiency(r.all_positions) for r in replicas]
    return {
        "distinct_sites": aggregate_time_series([r["distinct_sites"] for r in results]),
        "cumulative_moves": aggregate_time_series([r["cumulative_moves"] for r in results]),
        "efficiency": aggregate_time_series([r["efficiency"] for r in results]),
        "final_efficiency": aggregate_scalars([r["final_efficiency"] for r in results]),
        "n_replicas": len(results),
    }


def perimeter_comparison_ensemble(replicas: List[Replica], cell_area: float = 1.0, n_snapshots: int = 60) -> dict:
    results = [
        compute_perimeter_comparison(r.all_positions, cell_area=cell_area, n_snapshots=n_snapshots)
        for r in replicas
    ]
    agg = aggregate_tables([r["table"] for r in results], index_cols=["time"])
    agg["n_replicas"] = len(results)
    return agg


def explored_area_auc_ensemble(replicas: List[Replica], cell_area: float = 1.0) -> dict:
    results = [compute_explored_area_auc(r.all_positions, cell_area=cell_area) for r in replicas]
    return {
        "explored_area": aggregate_time_series([r["explored_area"] for r in results]),
        "cumulative_mean_area": aggregate_time_series([r["cumulative_mean_area"] for r in results]),
        "auc_area": aggregate_scalars([r["auc_area"] for r in results]),
        "final_area": aggregate_scalars([r["final_area"] for r in results]),
        "n_replicas": len(results),
    }


# ============================================================
# == MÁS CATEGORÍA C: First-Passage Time (estratificado por radio)
# ============================================================

def local_exponent_ensemble(
    replicas: List[Replica],
    window: int,
    max_steps: int,
    half_window: int = 5,
) -> dict:
    """
    Exponente local del MSD (alpha_loc(lag) = d log MSD / d log lag), calculado
    réplica por réplica sobre su propio MSD, y promediado punto a punto entre
    réplicas (Categoría A, igual que el MSD del que se deriva).
    """
    per_replica_alpha = []
    lag_ref = None
    for rep in replicas:
        msd = fixed_window_msd(rep.all_positions, window=window, max_steps=max_steps, bee=None)
        local = compute_local_exponent(msd, half_window=half_window)
        per_replica_alpha.append(local["alpha_local"])
        if lag_ref is None:
            lag_ref = local["lag"]

    agg = aggregate_time_series(per_replica_alpha)
    agg["lag"] = lag_ref
    return agg



def multiscale_fpt_ensemble(
    replicas: List[Replica],
    radii,
    center_stride: int = 100,
    max_bees: int = 40,
) -> dict:
    """
    Igual que `discovery_intervals_ensemble` en espíritu: `compute_multiscale_fpt`
    ya junta las abejas de una réplica en una bolsa (por radio). Acá se
    calcula el resumen (media, mediana, fracción completada) por réplica y
    por radio primero, y se promedian esos resúmenes entre réplicas —
    radio por radio, no se vuelven a juntar las réplicas en una bolsa más
    grande.
    """
    per_replica_summaries = []
    for rep in replicas:
        fpt_result = compute_multiscale_fpt(
            rep.all_positions, radii=radii, center_stride=center_stride, max_bees=max_bees
        )
        summary = fpt_result["summary"].copy()
        summary["replica_id"] = rep.replica_id
        per_replica_summaries.append(summary)

    combined = pd.concat(per_replica_summaries, ignore_index=True)

    aggregated = combined.groupby("radius").agg(
        mean_fpt_avg=("mean_fpt", "mean"),
        mean_fpt_std=("mean_fpt", "std"),
        median_fpt_avg=("median_fpt", "mean"),
        median_fpt_std=("median_fpt", "std"),
        completion_fraction_avg=("completion_fraction", "mean"),
        completion_fraction_std=("completion_fraction", "std"),
        n_replicas=("replica_id", "count"),
    ).reset_index()

    return {"per_replica": combined, "aggregated": aggregated}


# ============================================================
# == MÉTRICAS POR VENTANA (mismo patrón, indexado por ventana)
# ============================================================

def window_exploration_ensemble(replicas: List[Replica], window_size: int = 2500) -> dict:
    results = [
        compute_window_exploration_metrics(r.all_positions, window_size=window_size)
        for r in replicas
    ]
    agg = aggregate_tables(
        [r["table"] for r in results],
        index_cols=["window", "start", "end", "label"],
    )
    agg["n_replicas"] = len(results)
    return agg


def state_composition_by_window_ensemble(replicas: List[Replica], window_size: int = 2500) -> dict:
    per_replica_state_tables = []
    for rep in replicas:
        if rep.all_states is None:
            raise ValueError(f"La réplica {rep.replica_id} no tiene all_states guardado.")
        window_result = compute_window_exploration_metrics(rep.all_positions, window_size=window_size)
        state_result = compute_state_composition_by_window(rep.all_states, window_result["table"])
        per_replica_state_tables.append(state_result["table"])

    agg = aggregate_tables(
        per_replica_state_tables,
        index_cols=["window", "label", "start", "end"],
    )
    agg["n_replicas"] = len(per_replica_state_tables)
    return agg


# ============================================================
# == SÍNTESIS: tabla resumen del ensemble completo ===========
# ============================================================

def build_ensemble_summary(
    msd_result: dict,
    discovery_result: dict,
    area_result: dict,
    hull_result: dict,
    anisotropy_result: dict,
    perimeter_result: dict,
    redundancy_result: dict,
    coverage_result: dict,
    efficiency_result: dict,
    auc_result: dict,
) -> pd.DataFrame:
    """Análogo de `build_global_summary` (spa_temp_func.py), pero con media ±
    desviación estándar entre réplicas en vez del valor de una sola corrida."""

    def last(agg_table_mean_std, col):
        return float(agg_table_mean_std["mean"][col].iloc[-1]), float(agg_table_mean_std["std"][col].iloc[-1])

    def last_series(agg_time_series):
        return float(agg_time_series["mean"][-1]), float(agg_time_series["std"][-1])

    hull_area_m, hull_area_s = last(hull_result, "hull_area")
    filling_m, filling_s = last(hull_result, "filling_ratio")
    anis_m, anis_s = last(anisotropy_result, "anisotropy")
    p_occ_m, p_occ_s = last(perimeter_result, "occupied_perimeter")
    p_hull_m, p_hull_s = last(perimeter_result, "hull_perimeter")
    s_union_m, s_union_s = last_series(area_result["union_sites"])
    a_exp_m, a_exp_s = last_series(area_result["explored_area"])
    overlap_m, overlap_s = last_series(redundancy_result["overlap_exploration"])
    cov_m, cov_s = last_series(coverage_result["coverage_euclidean"])
    eta_m, eta_s = last_series(efficiency_result["efficiency"])

    rows = [
        ("Temporal", "gamma_1", msd_result["gamma1"]["mean"], msd_result["gamma1"]["std"]),
        ("Temporal", "gamma_2", msd_result["gamma2"]["mean"], msd_result["gamma2"]["std"]),
        ("Temporal", "Delta t_break", msd_result["t_break"]["mean"], msd_result["t_break"]["std"]),
        ("Temporal", "Delta t_peak", msd_result["t_peak"]["mean"], msd_result["t_peak"]["std"]),
        ("Descubrimiento", "mediana(tau)",
         discovery_result["aggregated"]["median_tau"]["mean"],
         discovery_result["aggregated"]["median_tau"]["std"]),
        ("Espacial", "S_union(T)", s_union_m, s_union_s),
        ("Espacial", "A_exp(T)", a_exp_m, a_exp_s),
        ("Espacial", "A_hull(T)", hull_area_m, hull_area_s),
        ("Espacial", "filling_ratio(T)", filling_m, filling_s),
        ("Espacial", "anisotropy(T)", anis_m, anis_s),
        ("Espacial", "P_occ(T)", p_occ_m, p_occ_s),
        ("Espacial", "P_hull(T)", p_hull_m, p_hull_s),
        ("Redundancia", "O_exp(T)", overlap_m, overlap_s),
        ("Cobertura", "C_ref_euclidean(T)", cov_m, cov_s),
        ("Espacio-tiempo", "eta(T)", eta_m, eta_s),
        ("Espacio-tiempo", "AUC_A", auc_result["auc_area"]["mean"], auc_result["auc_area"]["std"]),
    ]

    return pd.DataFrame(rows, columns=["dimension", "metric", "mean", "std"])
