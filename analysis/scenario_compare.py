"""
scenario_compare.py

Funciones genéricas para comparar resultados YA AGREGADOS (media ± std entre
réplicas, ver aggregate.py) de varios escenarios en un mismo gráfico o tabla.

Como las 19 métricas caen en unos pocos "tipos" de resultado (serie temporal,
tabla indexada por tiempo/ventana/radio, o escalar), bastan 3 funciones de
comparación genéricas para cubrir casi todo el catálogo, en vez de escribir
una función de comparación distinta por métrica.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _finish(fig, save_path: Optional[Path]):
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_series_comparison(
    series_by_scenario: Dict[str, dict],
    xlabel: str = "Tiempo",
    ylabel: str = "",
    title: str = "",
    logx: bool = False,
    logy: bool = False,
    x_offset: int = 0,
    save_path: Optional[Path] = None,
):
    """
    Superpone la curva de ensemble (media ± std) de varios escenarios.
    series_by_scenario: {nombre_escenario: resultado de aggregate_time_series}
    (es decir, un dict con "mean" y "std", ambos arreglos 1D del mismo largo
    dentro de cada escenario -- el eje x se genera como rango(largo)+x_offset).
    """
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for label, agg in series_by_scenario.items():
        mean, std = np.asarray(agg["mean"]), np.asarray(agg["std"])
        x = np.arange(x_offset, x_offset + len(mean))
        ax.plot(x, mean, lw=1.8, label=label)
        ax.fill_between(x, mean - std, mean + std, alpha=0.18)

    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_table_comparison(
    tables_by_scenario: Dict[str, dict],
    value_col: str,
    x_col: str = "time",
    xlabel: str = "Tiempo",
    ylabel: str = "",
    title: str = "",
    save_path: Optional[Path] = None,
):
    """
    Igual que plot_series_comparison, pero para resultados de tipo
    aggregate_tables (hull_filling, anisotropy, perimeter_comparison,
    window_exploration, fpt agregado por radio...).
    tables_by_scenario: {nombre_escenario: resultado de aggregate_tables}
    (dict con "mean" y "std", ambos DataFrames con las mismas columnas).
    """
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for label, agg in tables_by_scenario.items():
        x = agg["mean"][x_col].to_numpy(dtype=float)
        mean = agg["mean"][value_col].to_numpy(dtype=float)
        std = agg["std"][value_col].to_numpy(dtype=float)
        ax.plot(x, mean, "-o", markersize=3, lw=1.5, label=label)
        ax.fill_between(x, mean - std, mean + std, alpha=0.18)

    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_scalar_comparison(
    scalars_by_scenario: Dict[str, dict],
    ylabel: str = "",
    title: str = "",
    save_path: Optional[Path] = None,
):
    """
    Compara un escalar (con su std entre réplicas) entre escenarios, como
    barras con barra de error.
    scalars_by_scenario: {nombre_escenario: resultado de aggregate_scalars}
    """
    labels = list(scalars_by_scenario.keys())
    means = [scalars_by_scenario[l]["mean"] for l in labels]
    stds = [scalars_by_scenario[l]["std"] for l in labels]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=5, color=[f"C{i}" for i in range(len(labels))])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set(ylabel=ylabel, title=title)
    ax.grid(True, alpha=0.3, axis="y")
    _finish(fig, save_path)


def plot_state_dynamics_grid(
    state_results_by_scenario: Dict[str, dict],
    save_path: Optional[Path] = None,
    ncols: int = 2,
):
    """
    Pequeños múltiplos: un panel por escenario, cada uno con su propia
    composición de estados completa (no se superponen 6 estados x N
    escenarios en un solo gráfico -- queda ilegible; esto es más claro).
    """
    labels = list(state_results_by_scenario.keys())
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.5 * nrows), squeeze=False)
    axs_flat = axs.flatten()

    for ax, label in zip(axs_flat, labels):
        result = state_results_by_scenario[label]
        states = result["states"]
        mean, std = result["mean"], result["std"]
        time = np.arange(mean.shape[0])
        for j, state in enumerate(states):
            ax.plot(time, mean[:, j], label=str(state), lw=1.2)
            ax.fill_between(time, mean[:, j] - std[:, j], mean[:, j] + std[:, j], alpha=0.12)
        ax.set_title(label, fontsize=13)
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3)

    for ax in axs_flat[len(labels):]:
        ax.axis("off")

    # Leyenda: unión de todos los estados vistos en CUALQUIER panel (no solo
    # el primero, que puede no tener "recruiting"/"searching informed" si ese
    # escenario no tiene reclutamiento activado).
    all_states_seen = []
    state_to_handle = {}
    for ax, label in zip(axs_flat, labels):
        result = state_results_by_scenario[label]
        for line, state in zip(ax.get_lines(), result["states"]):
            if state not in state_to_handle:
                state_to_handle[state] = line
                all_states_seen.append(state)

    fig.legend(
        [state_to_handle[s] for s in all_states_seen], [str(s) for s in all_states_seen],
        loc="upper center", ncol=min(len(all_states_seen), 6), fontsize=9,
        bbox_to_anchor=(0.5, 1.08),
    )
    fig.supxlabel("Tiempo")
    fig.supylabel(r"Fracción media de abejas $f_s(t)$")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def build_comparison_table(rows: list) -> pd.DataFrame:
    """
    rows: lista de tuplas (dimensión, métrica, {escenario: (mean, std)}).
    Devuelve una tabla ancha: una fila por métrica, una columna por escenario
    (con "mean ± std" como texto), lista para incluir en el notebook o
    exportar a .csv/.tex.
    """
    all_scenarios = []
    for _, _, values in rows:
        for scenario in values:
            if scenario not in all_scenarios:
                all_scenarios.append(scenario)

    table_rows = []
    for dimension, metric, values in rows:
        row = {"dimension": dimension, "metric": metric}
        for scenario in all_scenarios:
            if scenario in values:
                mean, std = values[scenario]
                row[scenario] = f"{mean:.4g} ± {std:.4g}"
            else:
                row[scenario] = "—"
        table_rows.append(row)

    return pd.DataFrame(table_rows)
