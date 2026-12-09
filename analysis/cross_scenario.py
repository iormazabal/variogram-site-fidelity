"""
cross_scenario.py

Compara resultados ENTRE escenarios (no entre réplicas de un mismo escenario)
que difieren en algún parámetro barrido — típicamente la distancia al parche,
o el modo de recolección (instant/incremental), como en
`amplitud_vs_distance_plots.py`.

Complementa a `aggregate.py`: ese módulo combina réplicas DENTRO de un
escenario; este módulo combina esos resúmenes YA HECHOS, uno por escenario,
en una curva/tabla comparativa (ej. periodo de oscilación vs. distancia).

Nota importante sobre organización de datos, IMPRESCINDIBLE antes de usar
este módulo: `SimulationConfig.scenario_name()` (Fase 1) no codifica la
distancia al parche en el nombre de carpeta — solo food_mode/recruitment/
reactivation. Para un barrido de distancias, cada distancia necesita su
PROPIA carpeta de salida (ej. run.py con OUTPUT_ROOT distinto por corrida,
o una subcarpeta manual por distancia); de lo contrario, réplicas de
distancias distintas con el mismo food_mode/recruitment terminarían
mezcladas en la misma carpeta `scenario_name()` y no hay forma de separarlas
después. Este módulo asume que esa organización ya está resuelta afuera —
recibe explícitamente qué carpeta corresponde a qué distancia.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd

from .io import iter_replicas
from .aggregate import msd_ensemble_analysis
from .oscillations import oscillation_metrics_ensemble


def compute_scenario_oscillation_point(
    scenario_dir: Path,
    msd_window_fraction: float = 0.1,
) -> dict:
    """
    Para UN escenario (una carpeta con réplicas), calcula el resumen de
    oscilación del MSD: ajuste por réplica + promedio entre réplicas
    (Categoría B), igual que en analyze_scenario.py — pero acá solo se
    necesita el resultado final (un punto con su barra de error), no todos
    los gráficos intermedios.
    """
    replicas = list(iter_replicas(scenario_dir))
    max_steps = int(replicas[0].config["max_steps"])
    window = max(10, int(max_steps * msd_window_fraction))

    msd_result = msd_ensemble_analysis(replicas, window=window, max_steps=max_steps)
    osc_result = oscillation_metrics_ensemble(replicas, msd_result, window=window, max_steps=max_steps)

    row = {
        "scenario_dir": str(scenario_dir),
        "n_replicas": len(replicas),
        "n_replicas_with_oscillation": osc_result["n_replicas_used"],
    }
    if osc_result["aggregated"] is not None:
        for metric in ["T_prom", "f_dom", "amp_ini", "amp_fin", "decaimiento"]:
            row[f"{metric}_mean"] = osc_result["aggregated"][metric]["mean"]
            row[f"{metric}_std"] = osc_result["aggregated"][metric]["std"]
    return row


def period_vs_distance_table(scenario_specs: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    scenario_specs: lista de dicts, cada uno con al menos:
        {"distance": <valor numérico>, "scenario_dir": <Path>}
    y opcionalmente:
        {"group": <str>}   -- para comparar curvas distintas en el mismo
                               gráfico (ej. "instant" vs "incremental").

    Devuelve una tabla con una fila por escenario, lista para graficar
    periodo (u otra métrica de oscilación) vs. distancia.
    """
    rows = []
    for spec in scenario_specs:
        row = compute_scenario_oscillation_point(spec["scenario_dir"])
        row["patch_distance"] = spec["distance"]
        row["group"] = spec.get("group", "(sin grupo)")
        rows.append(row)
    return pd.DataFrame(rows)


def plot_period_vs_distance(df: pd.DataFrame, save_path: Optional[Path] = None):
    """
    Grafica T_prom vs. patch_distance, con barras de error entre réplicas.
    Si `df` tiene más de un valor en "group", dibuja una curva por grupo
    (ej. foraging_mode instant vs. incremental, como en el script original
    del usuario, amplitud_vs_distance_plots.py).
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for group, sub in df.groupby("group"):
        sub = sub.sort_values("patch_distance")
        ax.errorbar(
            sub["patch_distance"], sub["T_prom_mean"], yerr=sub["T_prom_std"],
            fmt="-o", capsize=4, label=str(group),
        )

    ax.set_xlabel(r"Distancia al parche ($d$)")
    ax.set_ylabel("Periodo promedio del ciclo (pasos)")
    ax.set_title("Periodo de oscilación del MSD vs. distancia al parche")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_amplitude_vs_distance(df: pd.DataFrame, save_path: Optional[Path] = None):
    """
    Igual que plot_period_vs_distance, pero para amplitud inicial/final —
    equivalente ensemble de amplitud_vs_distance_plots.py.
    """
    fig, axs = plt.subplots(1, len(df["group"].unique()), figsize=(6 * len(df["group"].unique()), 5), squeeze=False)
    axs = axs[0]

    for ax, (group, sub) in zip(axs, df.groupby("group")):
        sub = sub.sort_values("patch_distance")
        ax.errorbar(
            sub["patch_distance"], sub["amp_ini_mean"], yerr=sub["amp_ini_std"],
            fmt="-o", capsize=4, label=r"Amplitud inicial ($A_{\mathrm{ini}}$)",
        )
        ax.errorbar(
            sub["patch_distance"], sub["amp_fin_mean"], yerr=sub["amp_fin_std"],
            fmt="--s", capsize=4, label=r"Amplitud final ($A_{\mathrm{fin}}$)",
        )
        ax.set_title(str(group))
        ax.set_xlabel(r"Distancia al parche ($d$)")
        ax.set_ylabel("Amplitud del MSD")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Amplitud de las oscilaciones del MSD vs. distancia al parche")
    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
