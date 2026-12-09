
""" Tools for analyzing exploration metrics from honeybee trajectory NPZ files. """
# ===
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.spatial import ConvexHull
from matplotlib.patches import Rectangle
# ==================================================================
# 


def compute_window_exploration_metrics(
    all_positions,
    window_size=2500,
):
    """
    Calcula métricas espacio--temporales en ventanas consecutivas.

    Convención:
    - Ventana w = [start, end] para el territorio utilizado.
    - Movimientos: transiciones start -> ... -> end.
    - Nuevos sitios: primera visita global en (start, end].
      La posición inicial t=0 no se considera nuevo territorio.
    """
    positions = np.asarray(all_positions)

    if positions.ndim != 3 or positions.shape[2] != 2:
        raise ValueError("all_positions debe tener forma (n_times, n_bees, 2).")
    if window_size <= 0:
        raise ValueError("window_size debe ser positivo.")

    n_times, n_bees, _ = positions.shape
    T = n_times - 1

    # IDs de celdas
    x = positions[..., 0]
    y = positions[..., 1]
    xmin = int(x.min())
    ymin = int(y.min())
    ymax = int(y.max())
    ny = ymax - ymin + 1

    cell_ids = (
        (x.astype(np.int64) - xmin) * ny
        + (y.astype(np.int64) - ymin)
    )

    flat_ids = cell_ids.ravel()
    _, first_indices = np.unique(flat_ids, return_index=True)
    first_visit_times = first_indices // n_bees

    initial_sites = int(np.sum(first_visit_times == 0))
    final_sites = int(len(first_visit_times))

    displacement = np.diff(positions, axis=0)
    moved_per_transition = np.sum(
        np.any(displacement != 0, axis=2),
        axis=1,
    )

    rows = []
    window_id = 0

    start = 0
    while start < T:
        end = min(start + int(window_size), T)

        visited_ids = np.unique(
            cell_ids[start:end + 1].ravel()
        )
        S_w = int(len(visited_ids))

        # Asigna las primeras visitas en el borde a la ventana previa.
        delta_S_w = int(np.sum(
            (first_visit_times > start)
            & (first_visit_times <= end)
        ))

        M_w = int(
            moved_per_transition[start:end].sum()
        )

        eta_new = (
            delta_S_w / M_w
            if M_w > 0
            else np.nan
        )

        Q_w = (
            delta_S_w / S_w
            if S_w > 0
            else np.nan
        )

        rows.append({
            "window": window_id,
            "start": int(start),
            "end": int(end),
            "label": f"{start}-{end}",
            "S_w": S_w,
            "Delta_S_w": delta_S_w,
            "M_w": M_w,
            "eta_new_w": eta_new,
            "Q_w": Q_w,
        })

        window_id += 1
        start = end

    df = pd.DataFrame(rows)

    expected_new = final_sites - initial_sites
    expected_moves = int(moved_per_transition.sum())

    checks = {
        "sum_Delta_S_w": int(df["Delta_S_w"].sum()),
        "expected_new_sites": int(expected_new),
        "sum_M_w": int(df["M_w"].sum()),
        "expected_moves": int(expected_moves),
        "new_sites_ok": bool(df["Delta_S_w"].sum() == expected_new),
        "moves_ok": bool(df["M_w"].sum() == expected_moves),
    }

    if not checks["new_sites_ok"]:
        raise RuntimeError("Check de conservación de nuevos sitios falló.")
    if not checks["moves_ok"]:
        raise RuntimeError("Check de conservación de movimientos falló.")

    return {
        "table": df,
        "checks": checks,
        "window_size": int(window_size),
        "first_visit_times": first_visit_times,
    }


def plot_window_exploration_metrics(window_result):
    """Grafica S_w, Delta S_w, eta_new_w y Q_w."""
    df = window_result["table"]
    x = np.arange(len(df))
    labels = df["label"].astype(str).to_list()

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))

    width = 0.38
    axs[0].bar(x - width / 2, df["S_w"], width=width, label=r"$S_w$")
    axs[0].bar(x + width / 2, df["Delta_S_w"], width=width, label=r"$\Delta S_w$")
    axs[0].set(
        ylabel="Número de sitios",
        title="Territorio utilizado y territorio nuevo",
    )
    axs[0].legend()

    axs[1].bar(x, df["eta_new_w"])
    axs[1].set(
        ylabel=r"$\eta_w^{\mathrm{new}}$",
        title="Eficiencia de expansión",
    )

    axs[2].bar(x, df["Q_w"])
    axs[2].set(
        ylabel=r"$Q_w$",
        title="Fracción de expansión",
        ylim=(0, 1.05),
    )

    for ax, panel in zip(axs, ["a)", "b)", "c)"]):
        ax.set_xlabel("Ventana temporal")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.grid(True, alpha=0.3, axis="y")
        ax.text(
            -0.10, 1.03, panel,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    fig.tight_layout()
    plt.show()


def compute_state_composition_by_window(
    all_states,
    window_table,
):
    """
    Calcula la fracción media de abejas en cada estado dentro de cada ventana.

    Para evitar duplicar los bordes:
    - primera ventana: [start, end]
    - ventanas siguientes: (start, end]
    """
    states_array = np.asarray(all_states)
    states = np.unique(states_array)

    rows = []

    for j, row in window_table.iterrows():
        start = int(row["start"])
        end = int(row["end"])

        if j == 0:
            block = states_array[start:end + 1]
        else:
            block = states_array[start + 1:end + 1]

        entry = {
            "window": int(row["window"]),
            "label": str(row["label"]),
            "start": start,
            "end": end,
        }

        for state in states:
            entry[str(state)] = float(
                np.mean(block == state)
            )

        rows.append(entry)

    df = pd.DataFrame(rows)

    state_columns = [str(state) for state in states]
    sums = df[state_columns].sum(axis=1).to_numpy()

    if not np.allclose(sums, 1.0):
        raise RuntimeError("Las fracciones de estados no suman 1 en alguna ventana.")

    return {
        "table": df,
        "states": np.asarray(state_columns),
    }


def plot_state_composition_by_window(state_window_result):
    """Stacked bar de la composición media de estados por ventana."""
    df = state_window_result["table"]
    states = list(state_window_result["states"])

    x = np.arange(len(df))
    bottom = np.zeros(len(df))

    fig, ax = plt.subplots(figsize=(9, 5))

    for state in states:
        values = df[state].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, label=state)
        bottom += values

    ax.set(
        xlabel="Ventana temporal",
        ylabel="Fracción media",
        title="Composición de estados por ventana",
        ylim=(0, 1.05),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], rotation=30, ha="right")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    plt.show()


def last_finite(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    return float(valid[-1]) if len(valid) else np.nan


def build_global_summary(
    msd_fit,
    discovery_result,
    area_result,
    hull_result,
    shape_result,
    perimeter_result,
    overlap_result,
    coverage_result,
    efficiency_result,
    auc_result,
):
    """Construye una tabla compacta de resultados globales."""
    tau = np.asarray(discovery_result["tau"], dtype=float)

    rows = [
        ("Temporal", "gamma_1", float(msd_fit.get("gamma1", np.nan))),
        ("Temporal", "gamma_2", float(msd_fit.get("gamma2", np.nan))),
        ("Temporal", "Delta t_break", float(msd_fit.get("t_break", np.nan))),
        ("Temporal", "Delta t_peak", float(msd_fit.get("t_peak", np.nan))),
        ("Descubrimiento", "mediana(tau)", float(np.nanmedian(tau))),
        ("Descubrimiento", "q90(tau)", float(np.nanquantile(tau, 0.90))),
        ("Descubrimiento", "q95(tau)", float(np.nanquantile(tau, 0.95))),
        ("Espacial", "S_union(T)", float(np.asarray(area_result["union_sites"])[-1])),
        ("Espacial", "A_exp(T)", float(np.asarray(area_result["explored_area"])[-1])),
        ("Espacial", "A_hull(T)", last_finite(hull_result["hull_area"])),
        ("Espacial", "filling_ratio(T)", last_finite(hull_result["filling_ratio"])),
        ("Espacial", "anisotropy(T)", last_finite(shape_result["anisotropy"])),
        ("Espacial", "P_occ(T)", last_finite(perimeter_result["occupied_perimeter"])),
        ("Espacial", "P_hull(T)", last_finite(perimeter_result["hull_perimeter"])),
        ("Redundancia", "O_exp(T)", last_finite(overlap_result["overlap_exploration"])),
        ("Cobertura", "C_ref_euclidean(T)", last_finite(coverage_result["coverage_euclidean"])),
        ("Cobertura", "C_ref_chebyshev(T)", last_finite(coverage_result["coverage_chebyshev"])),
        ("Espacio-tiempo", "eta(T)", last_finite(efficiency_result["efficiency"])),
        ("Espacio-tiempo", "AUC_A", float(auc_result["auc_area"])),
    ]

    return pd.DataFrame(
        rows,
        columns=["dimension", "metric", "value"],
    )