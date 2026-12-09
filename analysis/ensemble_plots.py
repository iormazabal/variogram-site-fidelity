"""
ensemble_plots.py

Gráficos a nivel de escenario (media ± desviación estándar entre réplicas),
construidos sobre los resultados de `aggregate.py`. Son gráficos NUEVOS (no
existían en el notebook original, que trabajaba con una sola réplica) — el
notebook original sigue siendo la referencia para "cómo se ve una réplica
individual"; estos son el complemento a nivel de ensemble.

Todas guardan a archivo si se les pasa `save_path`; si no, muestran en pantalla
(igual que el resto de las funciones de `analysis/`).
"""

from pathlib import Path
from typing import Optional

import numpy as np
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


def plot_msd_ensemble(msd_result: dict, save_path: Optional[Path] = None):
    """MSD promedio ± std entre réplicas (Categoría A), en log-log."""
    mean = msd_result["msd_curve"]["mean"]
    std = msd_result["msd_curve"]["std"]
    n = msd_result["msd_curve"]["n_replicas"]
    lag = np.arange(1, len(mean) + 1)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(lag, mean, "-", color="C0", lw=1.8, label=f"MSD promedio (n={n} réplicas)")
    ax.fill_between(
        lag, np.clip(mean - std, 1e-12, None), mean + std,
        alpha=0.25, color="C0", label="± 1 desv. estándar entre réplicas",
    )

    g1 = msd_result["gamma1"]
    g2 = msd_result["gamma2"]
    ax.set_title(
        f"MSD del ensemble — "
        rf"$\gamma_1={g1['mean']:.3f}\pm{g1['std']:.3f}$, "
        rf"$\gamma_2={g2['mean']:.3f}\pm{g2['std']:.3f}$"
    )
    ax.set_xlabel(r"Lag $\Delta t$")
    ax.set_ylabel(r"$MSD_{\mathrm{FW}}(\Delta t)$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_coverage_ensemble(cov_result: dict, save_path: Optional[Path] = None, metric: str = "euclidean"):
    """Cobertura normalizada promedio ± std entre réplicas (Categoría D)."""
    key = f"coverage_{metric}"
    mean = cov_result[key]["mean"]
    std = cov_result[key]["std"]
    n = cov_result[key]["n_replicas"]
    time = np.arange(len(mean))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, mean, lw=1.8, label=f"Cobertura promedio (n={n} réplicas)")
    ax.fill_between(time, mean - std, mean + std, alpha=0.25, label="± 1 desv. estándar")
    ax.set_xlabel("Tiempo")
    ax.set_ylabel(r"$C_{\mathrm{ref}}(t)$")
    ax.set_title(f"Cobertura espacial normalizada ({metric}, dominio compartido entre réplicas)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_state_dynamics_ensemble(state_result: dict, save_path: Optional[Path] = None):
    """Fracción de abejas por estado, promedio ± std entre réplicas (Categoría A)."""
    states = state_result["states"]
    mean = state_result["mean"]   # (n_times, n_states)
    std = state_result["std"]
    n = state_result["n_replicas"]
    time = np.arange(mean.shape[0])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for j, state in enumerate(states):
        ax.plot(time, mean[:, j], label=str(state))
        ax.fill_between(time, mean[:, j] - std[:, j], mean[:, j] + std[:, j], alpha=0.15)

    ax.set_xlabel("Tiempo")
    ax.set_ylabel(r"Fracción media de abejas $f_s(t)$")
    ax.set_title(f"Composición de estados — promedio ± std entre {n} réplicas")
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    _finish(fig, save_path)


def plot_hull_filling_ensemble(hull_result: dict, save_path: Optional[Path] = None):
    """Filling ratio (densidad de ocupación dentro del hull) ± std entre réplicas."""
    table_mean = hull_result["mean"]
    table_std = hull_result["std"]
    n = hull_result["n_replicas"]
    time = table_mean["time"].to_numpy()
    mean = table_mean["filling_ratio"].to_numpy()
    std = table_std["filling_ratio"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, mean, "-o", markersize=3, lw=1.5, label=f"Filling ratio promedio (n={n})")
    ax.fill_between(time, mean - std, mean + std, alpha=0.25)
    ax.set_xlabel("Tiempo")
    ax.set_ylabel(r"$\phi(t) = A_{\mathrm{exp}}/A_{\mathrm{hull}}$")
    ax.set_title("Densidad de ocupación del territorio (filling ratio)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_fpt_ensemble(fpt_result: dict, save_path: Optional[Path] = None):
    """FPT medio vs. radio, con barras de error entre réplicas."""
    df = fpt_result["aggregated"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        df["radius"], df["mean_fpt_avg"], yerr=df["mean_fpt_std"],
        fmt="-o", capsize=4, label=f"FPT medio (n={int(df['n_replicas'].iloc[0])} réplicas)",
    )
    ax.set_xlabel(r"Escala espacial $r$")
    ax.set_ylabel("First-Passage Time")
    ax.set_yscale("log")
    ax.set_title("Tiempo de primer paso vs. escala espacial — entre réplicas")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_window_exploration_ensemble(window_result: dict, save_path: Optional[Path] = None):
    """S_w y Delta S_w por ventana, con barras de error entre réplicas."""
    mean = window_result["mean"]
    std = window_result["std"]
    x = np.arange(len(mean))
    labels = mean["label"].astype(str).to_list()

    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.38
    ax.bar(x - width / 2, mean["S_w"], width=width, yerr=std["S_w"], capsize=3, label=r"$S_w$")
    ax.bar(x + width / 2, mean["Delta_S_w"], width=width, yerr=std["Delta_S_w"], capsize=3, label=r"$\Delta S_w$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Número de sitios (media ± std entre réplicas)")
    ax.set_title("Territorio utilizado y territorio nuevo, por ventana")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    _finish(fig, save_path)


def plot_anisotropy_ensemble(anis_result: dict, save_path: Optional[Path] = None):
    """Anisotropía espacial ± std entre réplicas."""
    mean = anis_result["mean"]
    std = anis_result["std"]
    n = anis_result["n_replicas"]
    time = mean["time"].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, mean["anisotropy"], "-o", markersize=3, lw=1.5, label=f"Anisotropía promedio (n={n})")
    ax.fill_between(
        time, mean["anisotropy"] - std["anisotropy"], mean["anisotropy"] + std["anisotropy"], alpha=0.25
    )
    ax.set_xlabel("Tiempo")
    ax.set_ylabel(r"$\mathcal{A}(t)$")
    ax.set_title("Anisotropía espacial del territorio explorado")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_spatial_redundancy_ensemble(redund_result: dict, save_path: Optional[Path] = None):
    """Redundancia O(t) (excluyendo la posición inicial) ± std entre réplicas."""
    agg = redund_result["overlap_exploration"]
    mean, std, n = agg["mean"], agg["std"], agg["n_replicas"]
    time = np.arange(len(mean))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, mean, lw=1.8, label=f"Redundancia promedio (n={n} réplicas)")
    ax.fill_between(time, mean - std, mean + std, alpha=0.25)
    ax.set_xlabel("Tiempo")
    ax.set_ylabel(r"$O_{\mathrm{exp}}(t)$")
    ax.set_title("Redundancia espacial entre individuos (excluyendo posición inicial)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_perimeter_comparison_ensemble(perim_result: dict, save_path: Optional[Path] = None):
    """P_occ y P_hull ± std entre réplicas, y su razón."""
    mean, std = perim_result["mean"], perim_result["std"]
    time = mean["time"].to_numpy()

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))

    axs[0].plot(time, mean["occupied_perimeter"], "-o", markersize=3, label=r"$P_{\mathrm{occ}}$")
    axs[0].fill_between(
        time, mean["occupied_perimeter"] - std["occupied_perimeter"],
        mean["occupied_perimeter"] + std["occupied_perimeter"], alpha=0.2,
    )
    axs[0].plot(time, mean["hull_perimeter"], "-o", markersize=3, label=r"$P_{\mathrm{hull}}$")
    axs[0].fill_between(
        time, mean["hull_perimeter"] - std["hull_perimeter"],
        mean["hull_perimeter"] + std["hull_perimeter"], alpha=0.2,
    )
    axs[0].set(xlabel="Tiempo", ylabel="Perímetro", title="Frontera efectiva vs. convex hull")
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(time, mean["perimeter_ratio"], "-o", markersize=3, color="C2")
    axs[1].fill_between(
        time, mean["perimeter_ratio"] - std["perimeter_ratio"],
        mean["perimeter_ratio"] + std["perimeter_ratio"], alpha=0.2, color="C2",
    )
    axs[1].axhline(1.0, linestyle="--", linewidth=1.0, color="gray")
    axs[1].set(xlabel="Tiempo", ylabel=r"$P_{\mathrm{occ}}/P_{\mathrm{hull}}$", title="Complejidad relativa de la frontera")
    axs[1].grid(True, alpha=0.3)

    for ax, label in zip(axs, ["a)", "b)"]):
        ax.text(-0.10, 1.03, label, transform=ax.transAxes, fontsize=14, fontweight="bold", ha="right", va="bottom")

    _finish(fig, save_path)


def plot_new_territory_rate_ensemble(rate_result: dict, save_path: Optional[Path] = None, rolling_window: int = 100):
    """Delta S_union(t) suavizado con media móvil, ± std entre réplicas."""
    agg = rate_result["new_sites"]
    mean, std, n = agg["mean"], agg["std"], agg["n_replicas"]
    time = np.arange(len(mean))

    if rolling_window > 1:
        kernel = np.ones(rolling_window) / rolling_window
        mean_smooth = np.convolve(mean, kernel, mode="same")
    else:
        mean_smooth = mean

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, mean, lw=0.6, alpha=0.3, color="C0", label=r"$\Delta S_{\cup}(t)$ (media entre réplicas, sin suavizar)")
    ax.plot(time, mean_smooth, lw=1.8, color="C0", label=f"Media móvil ({rolling_window} pasos)")
    ax.set_xlabel("Tiempo")
    ax.set_ylabel(r"$\Delta S_{\cup}(t)$")
    ax.set_title(f"Tasa de incorporación de nuevo territorio — promedio entre {n} réplicas")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _finish(fig, save_path)


def plot_collective_efficiency_ensemble(eff_result: dict, save_path: Optional[Path] = None):
    """eta(t) ± std entre réplicas."""
    agg = eff_result["efficiency"]
    mean, std, n = agg["mean"], agg["std"], agg["n_replicas"]
    time = np.arange(len(mean))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, mean, lw=1.8, label=f"Eficiencia promedio (n={n} réplicas)")
    ax.fill_between(time, mean - std, mean + std, alpha=0.25)
    ax.set_xlabel("Tiempo")
    ax.set_ylabel(r"$\eta(t)$")
    ax.set_title("Eficiencia colectiva de exploración")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_explored_area_auc_ensemble(auc_result: dict, save_path: Optional[Path] = None):
    """Área explorada ± std entre réplicas, con el AUC promedio como referencia."""
    agg = auc_result["explored_area"]
    mean, std, n = agg["mean"], agg["std"], agg["n_replicas"]
    time = np.arange(len(mean))
    auc_mean = auc_result["auc_area"]["mean"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, mean, lw=1.8, label=f"Área explorada promedio (n={n} réplicas)")
    ax.fill_between(time, mean - std, mean + std, alpha=0.2)
    ax.axhline(auc_mean, linestyle="--", linewidth=1.5, color="C1", label=rf"$AUC_A={auc_mean:.1f}$")
    ax.set_xlabel("Tiempo")
    ax.set_ylabel(r"$A_{\mathrm{exp}}(t)$")
    ax.set_title("Área explorada integrada en el tiempo — entre réplicas")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _finish(fig, save_path)


def plot_state_composition_by_window_ensemble(state_win_result: dict, save_path: Optional[Path] = None):
    """Composición media de estados por ventana, apilada (sin barras de error:
    con muchos estados apilados, las barras de error se superponen y quedan
    ilegibles; el detalle numérico con su std queda en el .csv)."""
    mean = state_win_result["mean"]
    non_state_cols = {"window", "label", "start", "end"}
    state_cols = [c for c in mean.columns if c not in non_state_cols]

    x = np.arange(len(mean))
    bottom = np.zeros(len(mean))

    fig, ax = plt.subplots(figsize=(9, 5))
    for state in state_cols:
        values = mean[state].to_numpy(dtype=float)
        ax.bar(x, values, bottom=bottom, label=state)
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(mean["label"], rotation=30, ha="right")
    ax.set_ylabel("Fracción media de tiempo (promedio entre réplicas)")
    ax.set_title("Composición de estados por ventana — promedio entre réplicas")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    _finish(fig, save_path)


def plot_local_exponent_ensemble(local_exp_result: dict, save_path: Optional[Path] = None):
    """alpha_loc(lag) +/- std entre réplicas."""
    lag = local_exp_result["lag"]
    mean, std, n = local_exp_result["mean"], local_exp_result["std"], local_exp_result["n_replicas"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(lag, mean, lw=1.8, label=f"Exponente local promedio (n={n} réplicas)")
    ax.fill_between(lag, mean - std, mean + std, alpha=0.25)
    ax.axhline(1.0, linestyle="--", lw=1.0, color="gray", label="Difusión normal")
    ax.set_xlabel(r"Lag $\Delta t$")
    ax.set_ylabel(r"$\alpha_{\mathrm{loc}}(\Delta t)$")
    ax.set_title("Exponente local del MSD")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    _finish(fig, save_path)


def plot_discovery_intervals_ensemble(disc_result: dict, save_path: Optional[Path] = None):
    """Distribución (entre réplicas) de los estadísticos resumen de tau: cada
    punto es UNA réplica (su mediana/media de tau), no una abeja individual."""
    df = disc_result["per_replica"]

    fig, ax = plt.subplots(figsize=(7, 5))
    cols = ["mean_tau", "median_tau", "q90_tau", "q95_tau"]
    data = [df[c].dropna().to_numpy() for c in cols]
    ax.boxplot(data, tick_labels=[r"media", r"mediana", r"$q_{90}$", r"$q_{95}$"], showmeans=True)
    ax.set_ylabel(r"$\tau_n$ (pasos)")
    ax.set_title(f"Tiempos entre descubrimientos — distribución entre {len(df)} réplicas")
    ax.grid(True, alpha=0.3, axis="y")
    _finish(fig, save_path)


def plot_explored_area_ensemble(area_result: dict, save_path: Optional[Path] = None):
    """S_union(t) y area explorada(t), +/- std entre réplicas, dos paneles."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))

    for ax, key, ylabel, title in [
        (axs[0], "union_sites", r"$S_\cup(t)$", "Sitios distintos descubiertos"),
        (axs[1], "explored_area", r"$A_{\mathrm{exp}}(t)$", "Área explorada"),
    ]:
        agg = area_result[key]
        mean, std, n = agg["mean"], agg["std"], agg["n_replicas"]
        t = np.arange(len(mean))
        ax.plot(t, mean, lw=1.8, label=f"n={n} réplicas")
        ax.fill_between(t, mean - std, mean + std, alpha=0.25)
        ax.set(xlabel="Tiempo", ylabel=ylabel, title=title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    _finish(fig, save_path)


def plot_oscillation_spectrum_ensemble(osc_result: dict, save_path: Optional[Path] = None, max_replicas: Optional[int] = None):
    """
    Superpone el periodograma de cada réplica (no se promedian: el tramo
    oscilatorio tiene un largo distinto en cada réplica, según su propio
    t_break, así que los ejes de frecuencia no son directamente comparables
    punto a punto -- superponerlos, en vez de forzar un promedio, muestra
    tanto la forma típica del espectro como cuánto varía entre réplicas).
    """
    spectra = osc_result.get("per_replica_spectra", {})
    if not spectra:
        raise ValueError("No hay espectros por réplica (¿ninguna réplica mostró tramo oscilatorio?).")

    items = list(spectra.items())
    if max_replicas is not None:
        items = items[:max_replicas]

    fig, ax = plt.subplots(figsize=(8, 5))
    for replica_id, spec in items:
        ax.plot(spec["xf"], spec["powers"], lw=0.8, alpha=0.5, color="C0")

    if osc_result.get("aggregated") is not None:
        f_dom_mean = osc_result["aggregated"]["f_dom"]["mean"]
        f_dom_std = osc_result["aggregated"]["f_dom"]["std"]
        ax.axvline(
            f_dom_mean, color="C1", linestyle="--", lw=2,
            label=rf"$f_{{\mathrm{{dom}}}}={f_dom_mean:.4f}\pm{f_dom_std:.4f}$",
        )
        ax.legend(loc="best")

    ax.set_xlabel("Frecuencia")
    ax.set_ylabel("Amplitud")
    ax.set_title(f"Periodogramas superpuestos (n={len(items)} réplicas)")
    ax.grid(True, alpha=0.3)
    _finish(fig, save_path)
