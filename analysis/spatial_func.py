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
def compute_explored_area(
    all_positions,
    cell_area=1.0,
):
    """
    Calcula el número acumulado de sitios distintos visitados
    colectivamente y el área explorada.

    Parameters
    ----------
    all_positions : ndarray
        Array de posiciones con forma:

            (n_times, n_bees, 2)

        Se asume que las coordenadas identifican celdas
        de una retícula.

    cell_area : float
        Área física representada por cada celda.

        Si cada celda tiene área unitaria:

            cell_area = 1.0

    Returns
    -------
    dict
        Contiene:

        "time"
            tiempos 0, ..., T

        "union_sites"
            S_union(t): número acumulado de sitios distintos

        "new_sites"
            número de sitios descubiertos por primera vez
            exactamente en cada tiempo

        "explored_area"
            A_exp(t) = cell_area * S_union(t)

        "cell_area"
            área utilizada por celda

        "n_times"
            número de tiempos

        "n_bees"
            número de individuos
    """

    all_positions = np.asarray(
        all_positions
    )

    # --------------------------------------------------
    # Validación
    # --------------------------------------------------

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = (
        all_positions.shape
    )

    # --------------------------------------------------
    # Coordenadas
    # --------------------------------------------------

    x = all_positions[..., 0]
    y = all_positions[..., 1]

    xmin = x.min()
    ymin = y.min()

    ymax = y.max()

    # Número de valores posibles en la dirección y.
    ny = int(
        ymax - ymin + 1
    )

    # --------------------------------------------------
    # Codificar cada celda (x,y) mediante un entero único
    #
    # id = (x - xmin) * ny + (y - ymin)
    # --------------------------------------------------

    cell_ids = (
        (x.astype(np.int64) - int(xmin))
        * ny
        +
        (y.astype(np.int64) - int(ymin))
    )

    # --------------------------------------------------
    # Aplanado temporal
    #
    # El orden es:
    #
    # t=0: abeja 0, abeja 1, ...
    # t=1: abeja 0, abeja 1, ...
    # ...
    #
    # Por tanto:
    #
    # first_index // n_bees
    #
    # entrega el tiempo de la primera visita.
    # --------------------------------------------------

    flat_ids = cell_ids.ravel()

    _, first_indices = np.unique(
        flat_ids,
        return_index=True,
    )

    first_visit_times = (
        first_indices // n_bees
    )

    # --------------------------------------------------
    # Cuántos sitios nuevos aparecen exactamente
    # en cada tiempo
    # --------------------------------------------------

    new_sites = np.bincount(
        first_visit_times,
        minlength=n_times,
    )

    # --------------------------------------------------
    # Número acumulado de sitios distintos
    # --------------------------------------------------

    union_sites = np.cumsum(
        new_sites
    )

    # --------------------------------------------------
    # Área explorada
    # --------------------------------------------------

    explored_area = (
        cell_area
        * union_sites
    )

    time = np.arange(
        n_times
    )

    # --------------------------------------------------
    # Resultado
    # --------------------------------------------------

    area_result = {
        "time": time,
        "union_sites": union_sites,
        "new_sites": new_sites,
        "explored_area": explored_area,
        "cell_area": cell_area,
        "n_times": n_times,
        "n_bees": n_bees,
    }

    return area_result
# ==================================================================
# 
def plot_explored_area(
    area_result,
    logx=False,
    logy=False,
):
    """
    Grafica:

    a) número acumulado de sitios distintos visitados;
    b) área explorada acumulada.
    """

    time = area_result["time"]

    union_sites = area_result[
        "union_sites"
    ]

    explored_area = area_result[
        "explored_area"
    ]

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12, 4.8),
    )

    # ==================================================
    # a) Sitios distintos
    # ==================================================

    if logx and logy:

        valid = (
            (time > 0)
            & (union_sites > 0)
        )

        axs[0].loglog(
            time[valid],
            union_sites[valid],
        )

    elif logx:

        valid = time > 0

        axs[0].semilogx(
            time[valid],
            union_sites[valid],
        )

    elif logy:

        axs[0].semilogy(
            time,
            union_sites,
        )

    else:

        axs[0].plot(
            time,
            union_sites,
        )

    axs[0].set(
        xlabel="Tiempo",
        ylabel=r"$S_{\cup}(t)$",
        title="Sitios distintos visitados",
    )

    axs[0].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # b) Área explorada
    # ==================================================

    if logx and logy:

        valid = (
            (time > 0)
            & (explored_area > 0)
        )

        axs[1].loglog(
            time[valid],
            explored_area[valid],
        )

    elif logx:

        valid = time > 0

        axs[1].semilogx(
            time[valid],
            explored_area[valid],
        )

    elif logy:

        axs[1].semilogy(
            time,
            explored_area,
        )

    else:

        axs[1].plot(
            time,
            explored_area,
        )

    axs[1].set(
        xlabel="Tiempo",
        ylabel=r"$A_{\mathrm{exp}}(t)$",
        title="Área explorada",
    )

    axs[1].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # Etiquetas a), b)
    # ==================================================

    panel_labels = [
        "a)",
        "b)",
    ]

    for ax, label in zip(
        axs,
        panel_labels,
    ):

        ax.text(
            -0.10,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    fig.tight_layout()

    plt.show()
# ==================================================================
# 
def plot_discovery_area(
    area_result,
    rolling_window=100,
):
    """
    Grafica:

    a) sitios distintos acumulados;
    b) tasa de descubrimiento de nuevos sitios.
    """

    time = area_result["time"]

    union_sites = area_result[
        "union_sites"
    ]

    new_sites = area_result[
        "new_sites"
    ].astype(float)

    # --------------------------------------------------
    # Suavizado de la tasa
    # --------------------------------------------------

    if rolling_window > 1:

        kernel = (
            np.ones(rolling_window)
            / rolling_window
        )

        new_sites_smooth = np.convolve(
            new_sites,
            kernel,
            mode="same",
        )

    else:

        new_sites_smooth = (
            new_sites
        )

    # --------------------------------------------------
    # Figura
    # --------------------------------------------------

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12, 4.8),
    )

    # ==================================================
    # a) Acumulado
    # ==================================================

    axs[0].plot(
        time,
        union_sites,
    )

    axs[0].set(
        xlabel="Tiempo",
        ylabel=r"$S_{\cup}(t)$",
        title="Territorio acumulado",
    )

    axs[0].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # b) Nuevos sitios
    # ==================================================

    axs[1].plot(
        time,
        new_sites_smooth,
    )

    axs[1].set(
        xlabel="Tiempo",
        ylabel=r"$\Delta S_{\cup}(t)$",
        title="Tasa de descubrimiento",
    )

    axs[1].grid(
        True,
        alpha=0.3,
    )

    # Panel labels
    for ax, label in zip(
        axs,
        ["a)", "b)"],
    ):

        ax.text(
            -0.10,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    fig.tight_layout()

    plt.show()
# ==================================================================
# 
def compute_hull_filling(
    all_positions,
    cell_area=1.0,
    n_snapshots=60,
):
    """
    Calcula la evolución acumulada de:

        - sitios distintos visitados
        - área explorada
        - área del convex hull
        - perímetro del convex hull
        - filling ratio

    directamente desde all_positions.

    Parameters
    ----------
    all_positions : ndarray
        Array de forma:

            (n_times, n_bees, 2)

        Las coordenadas representan centros de celdas
        de una retícula.

    cell_area : float
        Área representada por cada celda.

    n_snapshots : int
        Número aproximado de tiempos en los que se
        calcula la geometría del convex hull.

        El último tiempo siempre se incluye.

    Returns
    -------
    dict
        Contiene:

        "time"
        "union_sites"
        "explored_area"
        "hull_area"
        "hull_perimeter"
        "filling_ratio"
    """

    all_positions = np.asarray(
        all_positions
    )

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = (
        all_positions.shape
    )

    # ==================================================
    # 1. Codificar las celdas
    # ==================================================

    x = all_positions[..., 0]
    y = all_positions[..., 1]

    xmin = x.min()
    ymin = y.min()
    ymax = y.max()

    ny = int(
        ymax - ymin + 1
    )

    cell_ids = (
        (x.astype(np.int64) - int(xmin))
        * ny
        +
        (y.astype(np.int64) - int(ymin))
    )

    flat_ids = cell_ids.ravel()

    # ==================================================
    # 2. Primera visita colectiva a cada celda
    # ==================================================

    unique_ids, first_indices = np.unique(
        flat_ids,
        return_index=True,
    )

    first_visit_times = (
        first_indices // n_bees
    )

    # Coordenadas de cada celda única
    first_positions = (
        all_positions.reshape(-1, 2)[
            first_indices
        ]
    )

    # Ordenar por tiempo de descubrimiento
    order = np.argsort(
        first_visit_times
    )

    first_visit_times = (
        first_visit_times[order]
    )

    unique_cells = (
        first_positions[order]
    )

    # ==================================================
    # 3. Tiempos en que calculamos geometría
    # ==================================================

    snapshot_times = np.unique(
        np.linspace(
            0,
            n_times - 1,
            int(n_snapshots),
            dtype=int,
        )
    )

    if snapshot_times[-1] != n_times - 1:
        snapshot_times = np.append(
            snapshot_times,
            n_times - 1,
        )

    # ==================================================
    # 4. Métricas
    # ==================================================

    rows = []

    cell_side = np.sqrt(
        cell_area
    )

    half_side = (
        cell_side / 2.0
    )

    for t in snapshot_times:

        # Celdas descubiertas hasta t
        n_visited = np.searchsorted(
            first_visit_times,
            t,
            side="right",
        )

        cells = unique_cells[
            :n_visited
        ].astype(float)

        union_sites = len(cells)

        explored_area = (
            union_sites
            * cell_area
        )

        # ----------------------------------------------
        # Hull usando las cuatro esquinas
        # de cada celda visitada
        # ----------------------------------------------

        if union_sites == 0:

            hull_area = 0.0
            hull_perimeter = 0.0
            filling_ratio = np.nan

        else:

            corners = np.vstack(
                [
                    cells
                    + [-half_side, -half_side],

                    cells
                    + [-half_side, +half_side],

                    cells
                    + [+half_side, -half_side],

                    cells
                    + [+half_side, +half_side],
                ]
            )

            if len(corners) >= 3:

                hull = ConvexHull(
                    corners
                )

                # En scipy.spatial.ConvexHull para 2D:
                #
                # volume = área
                # area   = perímetro

                hull_area = float(
                    hull.volume
                )

                hull_perimeter = float(
                    hull.area
                )

            else:

                hull_area = (
                    explored_area
                )

                hull_perimeter = np.nan

            if hull_area > 0:

                filling_ratio = (
                    explored_area
                    / hull_area
                )

            else:

                filling_ratio = np.nan

        rows.append(
            {
                "time": t,

                "union_sites":
                    union_sites,

                "explored_area":
                    explored_area,

                "hull_area":
                    hull_area,

                "hull_perimeter":
                    hull_perimeter,

                "filling_ratio":
                    filling_ratio,
            }
        )

    df = pd.DataFrame(
        rows
    )

    result = {
        "time":
            df["time"].to_numpy(),

        "union_sites":
            df["union_sites"].to_numpy(),

        "explored_area":
            df["explored_area"].to_numpy(),

        "hull_area":
            df["hull_area"].to_numpy(),

        "hull_perimeter":
            df["hull_perimeter"].to_numpy(),

        "filling_ratio":
            df["filling_ratio"].to_numpy(),

        "table":
            df,

        "cell_area":
            cell_area,
    }

    return result
# ==================================================================
# 
def plot_hull_filling(
    hull_result,
):
    """
    Grafica:

    a) área explorada y área del convex hull;
    b) filling ratio.
    """

    time = hull_result[
        "time"
    ]

    explored_area = hull_result[
        "explored_area"
    ]

    hull_area = hull_result[
        "hull_area"
    ]

    filling = hull_result[
        "filling_ratio"
    ]

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12, 4.8),
    )

    # ==================================================
    # a) Área efectiva vs extensión geométrica
    # ==================================================

    axs[0].plot(
        time,
        explored_area,
        marker="o",
        markersize=3,
        label=r"$A_{\mathrm{exp}}$",
    )

    axs[0].plot(
        time,
        hull_area,
        marker="o",
        markersize=3,
        label=r"$A_{\mathrm{hull}}$",
    )

    axs[0].set(
        xlabel="Tiempo",
        ylabel="Área",
        title="Cobertura y extensión espacial",
    )

    axs[0].grid(
        True,
        alpha=0.3,
    )

    axs[0].legend()

    # ==================================================
    # b) Filling ratio
    # ==================================================

    axs[1].plot(
        time,
        filling,
        marker="o",
        markersize=3,
    )

    axs[1].set(
        xlabel="Tiempo",
        ylabel=r"$\phi(t)$",
        title="Filling ratio",
        ylim=(0, 1.05),
    )

    axs[1].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # Panel labels
    # ==================================================

    for ax, label in zip(
        axs,
        ["a)", "b)"],
    ):

        ax.text(
            -0.10,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    fig.tight_layout()

    plt.show()

# ==================================================================
# 
def compute_spatial_support(
    all_positions,
    food_sources=None,
    cell_area=1.0,
):
    """
    Calcula el territorio visitado y su envolvente convexa a partir de
    all_positions, sin graficar nada (ver `plot_spatial_support` para la
    versión que además dibuja el mapa).

    Parameters
    ----------
    all_positions : ndarray
        Array de forma (n_times, n_bees, 2). Se asume que las coordenadas
        representan celdas de una retícula.

    food_sources : array-like or None
        Coordenadas de las fuentes de alimento, forma (n_sources, 2).

    cell_area : float
        Área física de cada celda.

    Returns
    -------
    dict
        unique_cells, hull_vertices, hive, food_sources, hull_area,
        hull_perimeter, n_unique_cells, explored_area.
    """
    all_positions = np.asarray(all_positions)

    if all_positions.ndim != 3 or all_positions.shape[2] != 2:
        raise ValueError("all_positions debe tener forma (n_times, n_bees, 2).")

    flat_positions = all_positions.reshape(-1, 2)
    unique_cells = np.unique(flat_positions, axis=0).astype(float)

    hive = all_positions[0, 0].astype(float)

    cell_side = np.sqrt(cell_area)
    half_side = cell_side / 2.0

    hull_vertices = np.empty((0, 2), dtype=float)
    hull_area = np.nan
    hull_perimeter = np.nan

    if len(unique_cells) > 0:
        corners = np.vstack([
            unique_cells + [-half_side, -half_side],
            unique_cells + [-half_side, +half_side],
            unique_cells + [+half_side, -half_side],
            unique_cells + [+half_side, +half_side],
        ])

        if len(corners) >= 3:
            hull = ConvexHull(corners)
            hull_vertices = corners[hull.vertices]
            # scipy ConvexHull en 2D: volume -> área, area -> perímetro
            hull_area = float(hull.volume)
            hull_perimeter = float(hull.area)

    if food_sources is not None:
        food_sources = np.asarray(food_sources, dtype=float)
        if food_sources.ndim != 2 or food_sources.shape[1] != 2:
            raise ValueError("food_sources debe tener forma (n_sources, 2).")

    return {
        "unique_cells": unique_cells,
        "hull_vertices": hull_vertices,
        "hive": hive,
        "food_sources": food_sources,
        "hull_area": hull_area,
        "hull_perimeter": hull_perimeter,
        "n_unique_cells": len(unique_cells),
        "explored_area": len(unique_cells) * cell_area,
    }


def plot_spatial_support(
    all_positions,
    food_sources=None,
    cell_area=1.0,
    max_plot_cells=150_000,
    title="Territorio visitado y extensión geométrica",
    padding=0.05,
    figsize=(7, 7),
):
    """
    Dibuja el mapa de territorio visitado (celdas, convex hull, panal y
    fuentes de alimento opcionales), a partir de `compute_spatial_support`.

    Parameters
    ----------
    all_positions : ndarray
        Array de forma (n_times, n_bees, 2).

    food_sources : array-like or None
        Coordenadas de las fuentes de alimento, forma (n_sources, 2).
        Por ejemplo: food_sources = data["cell_list"]

    cell_area : float
        Área física de cada celda.

    max_plot_cells : int or None
        Número máximo de celdas que se muestran mediante scatter (el
        muestreo afecta solo al dibujo; el convex hull ya viene calculado
        con TODAS las celdas distintas, desde compute_spatial_support).

    title, padding, figsize
        Parámetros estéticos del gráfico.

    Returns
    -------
    dict
        El mismo resultado de `compute_spatial_support`.
    """
    support = compute_spatial_support(all_positions, food_sources=food_sources, cell_area=cell_area)

    unique_cells = support["unique_cells"]
    hull_vertices = support["hull_vertices"]
    hive = support["hive"]
    food_sources = support["food_sources"]

    if max_plot_cells is not None and len(unique_cells) > max_plot_cells:
        idx = np.linspace(0, len(unique_cells) - 1, max_plot_cells, dtype=int)
        cells_plot = unique_cells[idx]
    else:
        cells_plot = unique_cells

    all_reference_points = [unique_cells, hive.reshape(1, 2)]
    if food_sources is not None:
        all_reference_points.append(food_sources)
    reference_points = np.vstack(all_reference_points)

    xmin = reference_points[:, 0].min()
    xmax = reference_points[:, 0].max()
    ymin = reference_points[:, 1].min()
    ymax = reference_points[:, 1].max()

    dx = max(xmax - xmin, 1.0)
    dy = max(ymax - ymin, 1.0)
    padx = padding * dx
    pady = padding * dy

    fig, ax = plt.subplots(figsize=figsize)

    ax.scatter(cells_plot[:, 0], cells_plot[:, 1], s=4, alpha=0.30, label="Celdas visitadas")

    if len(hull_vertices) >= 2:
        hull_closed = np.vstack([hull_vertices, hull_vertices[0]])
        ax.plot(hull_closed[:, 0], hull_closed[:, 1], linewidth=1.8, label="Convex hull")

    ax.scatter(hive[0], hive[1], marker="X", s=90, zorder=5, label="Panal")

    if food_sources is not None:
        ax.scatter(
            food_sources[:, 0], food_sources[:, 1],
            marker="*", s=80, alpha=0.8, zorder=4, label="Fuentes de alimento",
        )

    ax.set(
        xlabel="x", ylabel="y", title=title,
        xlim=(xmin - padx, xmax + padx), ylim=(ymin - pady, ymax + pady),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.20)
    ax.legend()

    fig.tight_layout()
    plt.show()

    return support


# ==================================================================
# 
def compute_anisotropy_hull_perimeter(
    all_positions,
    cell_size=1.0,
    n_snapshots=60,
):
    """
    Calcula la evolución acumulada de:

        - anisotropía espacial
        - perímetro del convex hull

    directamente desde all_positions.

    Parameters
    ----------
    all_positions : ndarray
        Array de forma:

            (n_times, n_bees, 2)

        Se asume que las coordenadas representan
        celdas de una retícula.

    cell_size : float
        Longitud física del lado de una celda.

        Si las coordenadas están expresadas en
        unidades de celda:

            cell_size = 1.0

    n_snapshots : int
        Número aproximado de tiempos en los que
        se calculan las métricas geométricas.

    Returns
    -------
    dict
        Contiene:

            time
            anisotropy
            hull_perimeter
            hull_area
            lambda1
            lambda2
            union_sites
            table
    """

    all_positions = np.asarray(
        all_positions
    )

    # --------------------------------------------------
    # Validación
    # --------------------------------------------------

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = (
        all_positions.shape
    )

    # ==================================================
    # 1. Codificar cada celda mediante un entero único
    # ==================================================

    x = all_positions[..., 0]
    y = all_positions[..., 1]

    xmin = int(x.min())
    ymin = int(y.min())
    ymax = int(y.max())

    ny = ymax - ymin + 1

    cell_ids = (
        (x.astype(np.int64) - xmin)
        * ny
        +
        (y.astype(np.int64) - ymin)
    )

    flat_ids = cell_ids.ravel()

    # ==================================================
    # 2. Primera visita colectiva a cada celda
    # ==================================================

    _, first_indices = np.unique(
        flat_ids,
        return_index=True,
    )

    first_visit_times = (
        first_indices // n_bees
    )

    flat_positions = (
        all_positions.reshape(-1, 2)
    )

    unique_cells = flat_positions[
        first_indices
    ].astype(float)

    # Orden temporal de descubrimiento
    order = np.argsort(
        first_visit_times
    )

    first_visit_times = (
        first_visit_times[order]
    )

    unique_cells = (
        unique_cells[order]
    )

    # ==================================================
    # 3. Snapshots
    # ==================================================

    snapshot_times = np.unique(
        np.linspace(
            0,
            n_times - 1,
            int(n_snapshots),
            dtype=int,
        )
    )

    if snapshot_times[-1] != n_times - 1:

        snapshot_times = np.append(
            snapshot_times,
            n_times - 1,
        )

    # ==================================================
    # 4. Métricas geométricas
    # ==================================================

    rows = []

    half_side = (
        cell_size / 2.0
    )

    for t in snapshot_times:

        # Número de celdas descubiertas hasta t
        n_visited = np.searchsorted(
            first_visit_times,
            t,
            side="right",
        )

        cells = unique_cells[
            :n_visited
        ].astype(float)

        # Convertir de índices de celda a unidades
        # físicas si cell_size != 1.
        cells_phys = (
            cells * cell_size
        )

        # ==================================================
        # ANISOTROPÍA
        # ==================================================

        if len(cells_phys) >= 2:

            center = np.mean(
                cells_phys,
                axis=0,
            )

            centered = (
                cells_phys - center
            )

            gyration_tensor = (
                centered.T
                @ centered
                / len(cells_phys)
            )

            eigenvalues = np.linalg.eigvalsh(
                gyration_tensor
            )

            lambda2 = float(
                eigenvalues[0]
            )

            lambda1 = float(
                eigenvalues[1]
            )

            denominator = (
                lambda1 + lambda2
            )

            if denominator > 0:

                anisotropy = (
                    (lambda1 - lambda2) ** 2
                    / denominator ** 2
                )

            else:

                anisotropy = np.nan

        else:

            lambda1 = np.nan
            lambda2 = np.nan
            anisotropy = np.nan

        # ==================================================
        # CONVEX HULL DE CELDAS COMPLETAS
        # ==================================================

        if len(cells_phys) > 0:

            corners = np.vstack(
                [
                    cells_phys
                    + [-half_side, -half_side],

                    cells_phys
                    + [-half_side, +half_side],

                    cells_phys
                    + [+half_side, -half_side],

                    cells_phys
                    + [+half_side, +half_side],
                ]
            )

            hull = ConvexHull(
                corners
            )

            # En scipy para 2D:
            #
            # hull.volume = área
            # hull.area   = perímetro

            hull_area = float(
                hull.volume
            )

            hull_perimeter = float(
                hull.area
            )

        else:

            hull_area = np.nan
            hull_perimeter = np.nan

        # ==================================================
        # Guardar
        # ==================================================

        rows.append(
            {
                "time": t,

                "union_sites":
                    n_visited,

                "anisotropy":
                    anisotropy,

                "lambda1":
                    lambda1,

                "lambda2":
                    lambda2,

                "hull_area":
                    hull_area,

                "hull_perimeter":
                    hull_perimeter,
            }
        )

    df = pd.DataFrame(
        rows
    )

    return {
        "time":
            df["time"].to_numpy(),

        "anisotropy":
            df["anisotropy"].to_numpy(),

        "lambda1":
            df["lambda1"].to_numpy(),

        "lambda2":
            df["lambda2"].to_numpy(),

        "hull_area":
            df["hull_area"].to_numpy(),

        "hull_perimeter":
            df["hull_perimeter"].to_numpy(),

        "union_sites":
            df["union_sites"].to_numpy(),

        "table":
            df,

        "cell_size":
            cell_size,
    }
# ==================================================================
# 
def plot_anisotropy_hull_perimeter(
    shape_result,
):
    """
    Grafica:

    a) anisotropía espacial acumulada;
    b) perímetro del convex hull.
    """

    time = shape_result[
        "time"
    ]

    anisotropy = shape_result[
        "anisotropy"
    ]

    hull_perimeter = shape_result[
        "hull_perimeter"
    ]

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12, 4.8),
    )

    # ==================================================
    # a) Anisotropía
    # ==================================================

    axs[0].plot(
        time,
        anisotropy,
        marker="o",
        markersize=3,
    )

    axs[0].set(
        xlabel="Tiempo",
        ylabel=r"$\mathcal{A}(t)$",
        title="Anisotropía espacial",
        ylim=(0, 1.05),
    )

    axs[0].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # b) Perímetro del convex hull
    # ==================================================

    axs[1].plot(
        time,
        hull_perimeter,
        marker="o",
        markersize=3,
    )

    axs[1].set(
        xlabel="Tiempo",
        ylabel=r"$P_{\mathrm{hull}}(t)$",
        title="Perímetro del convex hull",
    )

    axs[1].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # Letras de panel
    # ==================================================

    for ax, label in zip(
        axs,
        ["a)", "b)"],
    ):

        ax.text(
            -0.10,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    fig.tight_layout()

    plt.show()
# ==================================================================
# 
def compute_spatial_redundancy(
    all_positions,
):
    """
    Calcula la redundancia espacial acumulada entre individuos.

    Definición principal:

        O(t) = 1 - S_union(t) / sum_i S_i(t)

    donde:

        S_union(t):
            sitios distintos visitados colectivamente
            hasta el tiempo t.

        S_i(t):
            sitios distintos visitados por el individuo i
            hasta el tiempo t.

    También calcula una variante que excluye las posiciones
    iniciales, útil cuando todos los individuos comienzan
    en el mismo panal.

    Parameters
    ----------
    all_positions : ndarray
        Array con forma:

            (n_times, n_bees, 2)

    Returns
    -------
    dict

        "time"
            tiempos de la simulación.

        "union_sites"
            S_union(t).

        "sum_individual_sites"
            sum_i S_i(t).

        "overlap"
            O(t) incluyendo la posición inicial.

        "union_sites_exploration"
            sitios colectivos excluyendo las posiciones
            presentes inicialmente.

        "sum_individual_sites_exploration"
            suma de sitios individuales excluyendo
            la posición inicial de cada individuo.

        "overlap_exploration"
            redundancia espacial excluyendo el origen inicial.

        "final_individual_sites"
            número final de sitios distintos por individuo.
    """

    all_positions = np.asarray(
        all_positions
    )

    # --------------------------------------------------
    # Validación
    # --------------------------------------------------

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = (
        all_positions.shape
    )

    # ==================================================
    # 1. Codificar las coordenadas como IDs enteros
    # ==================================================

    x = all_positions[..., 0]
    y = all_positions[..., 1]

    xmin = int(x.min())
    ymin = int(y.min())
    ymax = int(y.max())

    ny = (
        ymax - ymin + 1
    )

    cell_ids = (
        (x.astype(np.int64) - xmin)
        * ny
        +
        (y.astype(np.int64) - ymin)
    )

    # ==================================================
    # 2. Sitios colectivos
    # ==================================================

    # El aplanamiento conserva el orden:
    #
    # t=0: abeja 0, ..., abeja N-1
    # t=1: abeja 0, ..., abeja N-1
    # ...

    flat_ids = cell_ids.ravel()

    _, first_indices_global = np.unique(
        flat_ids,
        return_index=True,
    )

    # Convertir el índice plano al tiempo
    first_times_global = (
        first_indices_global
        // n_bees
    )

    # Número de sitios nuevos colectivos en cada tiempo
    new_union_sites = np.bincount(
        first_times_global,
        minlength=n_times,
    )

    # Sitios colectivos acumulados
    union_sites = np.cumsum(
        new_union_sites
    )

    # ==================================================
    # 3. Sitios individuales
    # ==================================================

    # Aquí acumulamos cuántos primeros descubrimientos
    # individuales ocurren en cada tiempo.

    new_individual_sites_total = np.zeros(
        n_times,
        dtype=np.int64,
    )

    final_individual_sites = np.zeros(
        n_bees,
        dtype=np.int64,
    )

    for bee in range(n_bees):

        _, first_times_bee = np.unique(
            cell_ids[:, bee],
            return_index=True,
        )

        first_times_bee = np.sort(
            first_times_bee
        )

        final_individual_sites[bee] = (
            len(first_times_bee)
        )

        new_individual_sites_total += np.bincount(
            first_times_bee,
            minlength=n_times,
        )

    # --------------------------------------------------
    # Suma acumulada:
    #
    # sum_i S_i(t)
    # --------------------------------------------------

    sum_individual_sites = np.cumsum(
        new_individual_sites_total
    )

    # ==================================================
    # 4. Redundancia espacial original
    # ==================================================

    overlap = np.full(
        n_times,
        np.nan,
        dtype=float,
    )

    valid = (
        sum_individual_sites > 0
    )

    overlap[valid] = (
        1.0
        -
        union_sites[valid]
        / sum_individual_sites[valid]
    )

    # ==================================================
    # 5. Variante excluyendo la condición inicial
    # ==================================================

    # Número de posiciones distintas presentes en t=0.
    initial_union_sites = len(
        np.unique(
            cell_ids[0]
        )
    )

    # Cada individuo aporta exactamente una posición
    # inicial a su propio conjunto.
    union_sites_exploration = (
        union_sites
        - initial_union_sites
    )

    sum_individual_sites_exploration = (
        sum_individual_sites
        - n_bees
    )

    overlap_exploration = np.full(
        n_times,
        np.nan,
        dtype=float,
    )

    valid_exp = (
        sum_individual_sites_exploration
        > 0
    )

    overlap_exploration[valid_exp] = (
        1.0
        -
        union_sites_exploration[valid_exp]
        / sum_individual_sites_exploration[valid_exp]
    )

    # ==================================================
    # Resultado
    # ==================================================

    return {
        "time":
            np.arange(n_times),

        "union_sites":
            union_sites,

        "sum_individual_sites":
            sum_individual_sites,

        "overlap":
            overlap,

        "union_sites_exploration":
            union_sites_exploration,

        "sum_individual_sites_exploration":
            sum_individual_sites_exploration,

        "overlap_exploration":
            overlap_exploration,

        "final_individual_sites":
            final_individual_sites,

        "n_bees":
            n_bees,

        "n_times":
            n_times,

        "initial_union_sites":
            initial_union_sites,
    }
# ==================================================================
# 
def plot_spatial_redundancy(
    overlap_result,
    exclude_initial=True,
):
    """
    Grafica la redundancia espacial acumulada.

    Panel a):
        redundancia espacial O(t).

    Panel b):
        sitios colectivos frente a la suma
        de sitios individuales.

    Parameters
    ----------
    overlap_result : dict
        Resultado de compute_spatial_redundancy().

    exclude_initial : bool
        Si True, elimina la contribución trivial
        de la posición inicial compartida.
    """

    time = overlap_result[
        "time"
    ]

    if exclude_initial:

        overlap = overlap_result[
            "overlap_exploration"
        ]

        union_sites = overlap_result[
            "union_sites_exploration"
        ]

        individual_sites = overlap_result[
            "sum_individual_sites_exploration"
        ]

        overlap_label = (
            r"$O_{\mathrm{exp}}(t)$"
        )

    else:

        overlap = overlap_result[
            "overlap"
        ]

        union_sites = overlap_result[
            "union_sites"
        ]

        individual_sites = overlap_result[
            "sum_individual_sites"
        ]

        overlap_label = (
            r"$O(t)$"
        )

    # ==================================================
    # Figura
    # ==================================================

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12, 4.8),
    )

    # ==================================================
    # a) Redundancia espacial
    # ==================================================

    valid = np.isfinite(
        overlap
    )

    axs[0].plot(
        time[valid],
        overlap[valid],
    )

    axs[0].set(
        xlabel="Tiempo",
        ylabel=overlap_label,
        title="Redundancia espacial",
        ylim=(0, 1.05),
    )

    axs[0].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # b) Componentes de la redundancia
    # ==================================================

    axs[1].plot(
        time,
        union_sites,
        label=r"$S_{\cup}(t)$",
    )

    axs[1].plot(
        time,
        individual_sites,
        label=r"$\sum_i S_i(t)$",
    )

    axs[1].set(
        xlabel="Tiempo",
        ylabel="Número de sitios",
        title="Cobertura colectiva e individual",
    )

    axs[1].grid(
        True,
        alpha=0.3,
    )

    axs[1].legend()

    # ==================================================
    # Letras a), b)
    # ==================================================

    for ax, label in zip(
        axs,
        ["a)", "b)"],
    ):

        ax.text(
            -0.10,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    fig.tight_layout()

    plt.show()

# ==================================================================
# 
def compute_normalized_coverage(
    all_positions,
    margin=0,
):
    """
    Calcula la cobertura espacial acumulada normalizada
    respecto de dominios inferidos usando:

        1. distancia Euclidiana;
        2. distancia Chebyshev.

    Parameters
    ----------
    all_positions : ndarray
        Array con forma:

            (n_times, n_bees, 2)

        Se asume una retícula de celdas.

    margin : int
        Margen adicional, en celdas, agregado al
        semiancho del dominio inferido.

    Returns
    -------
    dict
        Contiene:

        time
        union_sites

        hive

        radius_euclidean
        half_width_euclidean
        n_ref_euclidean
        coverage_euclidean

        radius_chebyshev
        half_width_chebyshev
        n_ref_chebyshev
        coverage_chebyshev
    """

    all_positions = np.asarray(
        all_positions
    )

    # --------------------------------------------------
    # Validación
    # --------------------------------------------------

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = (
        all_positions.shape
    )

    # ==================================================
    # 1. Panal / origen
    # ==================================================

    hive = all_positions[
        0, 0
    ].astype(float)

    # ==================================================
    # 2. Número acumulado de sitios distintos
    # ==================================================

    x = all_positions[..., 0]
    y = all_positions[..., 1]

    xmin = int(x.min())
    ymin = int(y.min())
    ymax = int(y.max())

    ny = (
        ymax - ymin + 1
    )

    cell_ids = (
        (x.astype(np.int64) - xmin)
        * ny
        +
        (y.astype(np.int64) - ymin)
    )

    flat_ids = cell_ids.ravel()

    _, first_indices = np.unique(
        flat_ids,
        return_index=True,
    )

    first_visit_times = (
        first_indices // n_bees
    )

    new_sites = np.bincount(
        first_visit_times,
        minlength=n_times,
    )

    union_sites = np.cumsum(
        new_sites
    )

    # ==================================================
    # 3. Distancias respecto del panal
    # ==================================================

    dx = (
        all_positions[..., 0]
        - hive[0]
    )

    dy = (
        all_positions[..., 1]
        - hive[1]
    )

    # --------------------------------------------------
    # Euclidiana
    # --------------------------------------------------

    radius_euclidean = np.sqrt(
        np.max(
            dx**2 + dy**2
        )
    )

    half_width_euclidean = (
        int(np.ceil(radius_euclidean))
        + int(margin)
    )

    n_ref_euclidean = (
        2 * half_width_euclidean + 1
    ) ** 2

    coverage_euclidean = (
        union_sites
        / n_ref_euclidean
    )

    # --------------------------------------------------
    # Chebyshev
    # --------------------------------------------------

    radius_chebyshev = np.max(
        np.maximum(
            np.abs(dx),
            np.abs(dy),
        )
    )

    half_width_chebyshev = (
        int(np.ceil(radius_chebyshev))
        + int(margin)
    )

    n_ref_chebyshev = (
        2 * half_width_chebyshev + 1
    ) ** 2

    coverage_chebyshev = (
        union_sites
        / n_ref_chebyshev
    )

    # ==================================================
    # Resultado
    # ==================================================

    return {
        "time":
            np.arange(n_times),

        "union_sites":
            union_sites,

        "new_sites":
            new_sites,

        "hive":
            hive,

        # Euclidiana
        "radius_euclidean":
            radius_euclidean,

        "half_width_euclidean":
            half_width_euclidean,

        "n_ref_euclidean":
            n_ref_euclidean,

        "coverage_euclidean":
            coverage_euclidean,

        # Chebyshev
        "radius_chebyshev":
            radius_chebyshev,

        "half_width_chebyshev":
            half_width_chebyshev,

        "n_ref_chebyshev":
            n_ref_chebyshev,

        "coverage_chebyshev":
            coverage_chebyshev,

        "margin":
            margin,
    }
# ==================================================================
# 
def plot_normalized_coverage(
    coverage_result,
):
    """
    Grafica:

    a) cobertura normalizada Euclidiana y Chebyshev;
    b) diferencia entre ambas definiciones.
    """

    time = coverage_result[
        "time"
    ]

    cov_euc = coverage_result[
        "coverage_euclidean"
    ]

    cov_cheb = coverage_result[
        "coverage_chebyshev"
    ]

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12, 4.8),
    )

    # ==================================================
    # a) Cobertura normalizada
    # ==================================================

    axs[0].plot(
        time,
        cov_euc,
        label="Euclidiana",
    )

    axs[0].plot(
        time,
        cov_cheb,
        label="Chebyshev",
    )

    axs[0].set(
        xlabel="Tiempo",
        ylabel=r"$C_{\mathrm{ref}}(t)$",
        title="Cobertura espacial normalizada",
        ylim=(0, 1.05),
    )

    axs[0].grid(
        True,
        alpha=0.3,
    )

    axs[0].legend()

    # ==================================================
    # b) Sensibilidad
    # ==================================================

    difference = (
        cov_cheb - cov_euc
    )

    axs[1].plot(
        time,
        difference,
    )

    axs[1].axhline(
        0,
        linestyle="--",
        linewidth=1,
    )

    axs[1].set(
        xlabel="Tiempo",
        ylabel=(
            r"$C_{\mathrm{ref}}^{(\infty)}"
            r"-C_{\mathrm{ref}}^{(2)}$"
        ),
        title="Sensibilidad a la definición del dominio",
    )

    axs[1].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # Letras de panel
    # ==================================================

    for ax, label in zip(
        axs,
        ["a)", "b)"],
    ):

        ax.text(
            -0.10,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    fig.tight_layout()

    plt.show()

# ==================================================================
# 

def plot_reference_domain(
    all_positions,
    coverage_result,
    food_sources=None,
    max_bees=100,
    max_time_points=2000,
    show_chebyshev_domain=True,
    figsize=(13, 5.2),
):
    """
    Visualiza las trayectorias y los dominios espaciales
    de referencia usados para normalizar la cobertura.

    Parameters
    ----------
    all_positions : ndarray
        Array de forma:

            (n_times, n_bees, 2)

    coverage_result : dict
        Resultado de:

            compute_normalized_coverage(...)

        Debe contener:
            hive
            half_width_euclidean
            half_width_chebyshev
            time
            coverage_euclidean
            coverage_chebyshev

    food_sources : array-like or None
        Coordenadas de fuentes de alimento.
        Forma esperada:

            (n_sources, 2)

    max_bees : int
        Número máximo de trayectorias mostradas.

    max_time_points : int
        Número aproximado máximo de puntos temporales
        dibujados por trayectoria.

    show_chebyshev_domain : bool
        Si True, muestra también el dominio Chebyshev.

    figsize : tuple
        Tamaño de la figura.
    """

    all_positions = np.asarray(
        all_positions
    )

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = (
        all_positions.shape
    )

    # ==================================================
    # 1. Panal
    # ==================================================

    hive = np.asarray(
        coverage_result["hive"],
        dtype=float,
    )

    # ==================================================
    # 2. Selección de abejas
    # ==================================================

    bee_ids = np.unique(
        np.linspace(
            0,
            n_bees - 1,
            min(max_bees, n_bees),
            dtype=int,
        )
    )

    # ==================================================
    # 3. Submuestreo temporal para visualización
    # ==================================================

    time_stride = max(
        1,
        int(
            np.ceil(
                n_times / max_time_points
            )
        ),
    )

    # ==================================================
    # 4. Dominios
    # ==================================================

    H_euc = coverage_result[
        "half_width_euclidean"
    ]

    H_cheb = coverage_result[
        "half_width_chebyshev"
    ]

    # Las coordenadas representan centros de celdas.
    # Por ello sumamos 0.5 para dibujar los bordes
    # externos del cuadrado de referencia.

    euc_xmin = hive[0] - H_euc - 0.5
    euc_ymin = hive[1] - H_euc - 0.5

    euc_side = (
        2 * H_euc + 1
    )

    cheb_xmin = hive[0] - H_cheb - 0.5
    cheb_ymin = hive[1] - H_cheb - 0.5

    cheb_side = (
        2 * H_cheb + 1
    )

    # ==================================================
    # 5. Figura
    # ==================================================

    fig, axs = plt.subplots(
        1,
        2,
        figsize=figsize,
    )

    # ==================================================
    # a) Trayectorias + dominio
    # ==================================================

    ax = axs[0]

    for bee in bee_ids:

        ax.plot(
            all_positions[
                ::time_stride,
                bee,
                0,
            ],
            all_positions[
                ::time_stride,
                bee,
                1,
            ],
            alpha=0.15,
            linewidth=0.7,
        )

    # --------------------------------------------------
    # Panal
    # --------------------------------------------------

    ax.scatter(
        hive[0],
        hive[1],
        marker="X",
        s=90,
        zorder=6,
        label="Panal",
    )

    # --------------------------------------------------
    # Fuentes de alimento
    # --------------------------------------------------

    if food_sources is not None:

        food_sources = np.asarray(
            food_sources,
            dtype=float,
        )

        ax.scatter(
            food_sources[:, 0],
            food_sources[:, 1],
            marker="*",
            s=70,
            alpha=0.8,
            zorder=5,
            label="Fuentes de alimento",
        )

    # --------------------------------------------------
    # Dominio Euclidiano
    # --------------------------------------------------

    rect_euc = Rectangle(
        (
            euc_xmin,
            euc_ymin,
        ),
        euc_side,
        euc_side,
        fill=False,
        linewidth=2,
        linestyle="--",
        label="Referencia Euclidiana",
    )

    ax.add_patch(
        rect_euc
    )

    # --------------------------------------------------
    # Dominio Chebyshev
    # --------------------------------------------------

    if show_chebyshev_domain:

        rect_cheb = Rectangle(
            (
                cheb_xmin,
                cheb_ymin,
            ),
            cheb_side,
            cheb_side,
            fill=False,
            linewidth=1.7,
            linestyle=":",
            label="Referencia Chebyshev",
        )

        ax.add_patch(
            rect_cheb
        )

    # --------------------------------------------------
    # Límites
    # --------------------------------------------------

    # Usamos el dominio Euclidiano como referencia
    # porque normalmente es el más grande.

    padding = 0.05 * euc_side

    ax.set_xlim(
        euc_xmin - padding,
        euc_xmin + euc_side + padding,
    )

    ax.set_ylim(
        euc_ymin - padding,
        euc_ymin + euc_side + padding,
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.set(
        xlabel="x",
        ylabel="y",
        title="Trayectorias y dominio de referencia",
    )

    ax.grid(
        True,
        alpha=0.25,
    )

    ax.legend()

    # ==================================================
    # b) Cobertura normalizada
    # ==================================================

    time = coverage_result[
        "time"
    ]

    cov_euc = coverage_result[
        "coverage_euclidean"
    ]

    cov_cheb = coverage_result[
        "coverage_chebyshev"
    ]

    axs[1].plot(
        time,
        cov_euc,
        linewidth=2,
        label="Euclidiana",
    )

    axs[1].plot(
        time,
        cov_cheb,
        linewidth=2,
        linestyle="--",
        label="Chebyshev",
    )

    axs[1].set(
        xlabel="Tiempo",
        ylabel=r"$C_{\mathrm{ref}}(t)$",
        title="Cobertura del dominio de referencia",
    )

    axs[1].grid(
        True,
        alpha=0.3,
    )

    axs[1].legend()

    # ==================================================
    # Etiquetas a), b)
    # ==================================================

    for ax, label in zip(
        axs,
        ["a)", "b)"],
    ):

        ax.text(
            -0.10,
            1.03,
            label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    fig.tight_layout()

    plt.show()

# ==================================================================
# 
def compute_new_territory_rate(all_positions):
    """
    Calcula la tasa temporal de incorporación de nuevo territorio.

    Definición
    ----------
        Delta S_union(t)
        = S_union(t) - S_union(t-1)

    para t >= 1.

    Se define:
        Delta S_union(0) = 0

    Parameters
    ----------
    all_positions : ndarray
        Array con forma:

            (n_times, n_bees, 2)

    Returns
    -------
    dict
        Contiene:

        time
            tiempos de la simulación.

        distinct_sites
            S_union(t), número acumulado de sitios distintos.

        new_sites
            Delta S_union(t), número de sitios nuevos
            incorporados exactamente en cada tiempo.

        initial_sites
            número de sitios distintos presentes en t=0.

        total_new_sites
            número total de sitios incorporados después de t=0.
    """

    all_positions = np.asarray(
        all_positions
    )

    # --------------------------------------------------
    # Validación
    # --------------------------------------------------

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = (
        all_positions.shape
    )

    # ==================================================
    # 1. Codificar cada celda mediante un ID entero
    # ==================================================

    x = all_positions[..., 0]
    y = all_positions[..., 1]

    xmin = int(x.min())
    ymin = int(y.min())
    ymax = int(y.max())

    ny = (
        ymax - ymin + 1
    )

    cell_ids = (
        (x.astype(np.int64) - xmin) * ny
        +
        (y.astype(np.int64) - ymin)
    )

    # ==================================================
    # 2. Primera visita colectiva de cada celda
    # ==================================================

    flat_ids = cell_ids.ravel()

    _, first_indices = np.unique(
        flat_ids,
        return_index=True,
    )

    first_visit_times = (
        first_indices // n_bees
    )

    # Cuántas celdas aparecen por primera vez
    # en cada instante.
    first_visits_per_time = np.bincount(
        first_visit_times,
        minlength=n_times,
    )

    # ==================================================
    # 3. Sitios distintos acumulados
    # ==================================================

    distinct_sites = np.cumsum(
        first_visits_per_time
    )

    # ==================================================
    # 4. Delta S_union(t)
    # ==================================================

    new_sites = np.zeros(
        n_times,
        dtype=np.int64,
    )

    new_sites[1:] = np.diff(
        distinct_sites
    )

    # En t=0 no existe t-1.
    new_sites[0] = 0

    initial_sites = int(
        distinct_sites[0]
    )

    total_new_sites = int(
        new_sites.sum()
    )

    return {
        "time":
            np.arange(n_times),

        "distinct_sites":
            distinct_sites,

        "new_sites":
            new_sites,

        "initial_sites":
            initial_sites,

        "total_new_sites":
            total_new_sites,
    }

# ==================================================================
# 
def plot_new_territory_rate(
    rate_result,
    rolling_window=100,
    show_raw=True,
):
    """
    Grafica la tasa de incorporación de nuevo territorio.

    Parameters
    ----------
    rate_result : dict
        Resultado de compute_new_territory_rate().

    rolling_window : int
        Tamaño de la ventana utilizada para suavizar
        visualmente Delta S_union(t).

    show_raw : bool
        Si True, muestra también los datos sin suavizar.
    """

    time = rate_result[
        "time"
    ]

    new_sites = rate_result[
        "new_sites"
    ].astype(float)

    # ==================================================
    # Media móvil
    # ==================================================

    if rolling_window > 1:

        kernel = np.ones(
            rolling_window,
            dtype=float,
        )

        numerator = np.convolve(
            new_sites,
            kernel,
            mode="same",
        )

        denominator = np.convolve(
            np.ones_like(new_sites),
            kernel,
            mode="same",
        )

        new_sites_smooth = (
            numerator / denominator
        )

    else:

        new_sites_smooth = (
            new_sites
        )

    # ==================================================
    # Figura
    # ==================================================

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    # Datos crudos
    if show_raw:

        ax.plot(
            time,
            new_sites,
            linewidth=0.7,
            alpha=0.25,
            label=r"$\Delta S_{\cup}(t)$",
        )

    # Media móvil
    ax.plot(
        time,
        new_sites_smooth,
        linewidth=1.8,
        label=(
            f"Media móvil "
            f"({rolling_window} pasos)"
        ),
    )

    ax.set(
        xlabel="Tiempo",
        ylabel=r"$\Delta S_{\cup}(t)$",
        title="Tasa de incorporación de nuevo territorio",
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    plt.show()

# ==================================================================
# 
def compute_collective_efficiency(all_positions):
    """
    Calcula la eficiencia colectiva acumulada de exploración.

    Definición
    ----------
        eta(t) =
            [S_union(t) - S_union(0)] / M(t)

    donde:

        S_union(t)
            número acumulado de sitios distintos visitados
            colectivamente hasta t.

        M(t)
            número acumulado de movimientos efectivos
            realizados por todos los individuos.

    Un movimiento es efectivo cuando:

        r_i(t) != r_i(t-1)

    Parameters
    ----------
    all_positions : ndarray
        Array con forma:

            (n_times, n_bees, 2)

    Returns
    -------
    dict
        Contiene:

        time
            tiempos de la simulación.

        distinct_sites
            S_union(t).

        moved_per_step
            número de individuos que se movieron
            en cada paso temporal.

        cumulative_moves
            M(t).

        efficiency
            eta(t).

        final_efficiency
            valor final de eta.

        initial_sites
            S_union(0).
    """

    all_positions = np.asarray(
        all_positions
    )

    # --------------------------------------------------
    # Validación
    # --------------------------------------------------

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = (
        all_positions.shape
    )

    # ==================================================
    # 1. Sitios distintos acumulados S_union(t)
    # ==================================================

    x = all_positions[..., 0]
    y = all_positions[..., 1]

    xmin = int(x.min())
    ymin = int(y.min())
    ymax = int(y.max())

    ny = ymax - ymin + 1

    cell_ids = (
        (x.astype(np.int64) - xmin) * ny
        +
        (y.astype(np.int64) - ymin)
    )

    flat_ids = cell_ids.ravel()

    _, first_indices = np.unique(
        flat_ids,
        return_index=True,
    )

    first_visit_times = (
        first_indices // n_bees
    )

    new_sites = np.bincount(
        first_visit_times,
        minlength=n_times,
    )

    distinct_sites = np.cumsum(
        new_sites
    )

    initial_sites = int(
        distinct_sites[0]
    )

    # ==================================================
    # 2. Movimientos efectivos
    # ==================================================

    # Diferencia de posiciones entre tiempos consecutivos
    displacement = np.diff(
        all_positions,
        axis=0,
    )

    # True cuando el individuo cambió de posición
    moved = np.any(
        displacement != 0,
        axis=2,
    )

    # Número de individuos que se movieron
    # en cada transición t-1 -> t
    moved_per_transition = np.sum(
        moved,
        axis=1,
    )

    # Para mantener la misma longitud que time:
    #
    # moved_per_step[0] = 0
    moved_per_step = np.zeros(
        n_times,
        dtype=np.int64,
    )

    moved_per_step[1:] = (
        moved_per_transition
    )

    # Movimientos acumulados M(t)
    cumulative_moves = np.cumsum(
        moved_per_step
    )

    # ==================================================
    # 3. Eficiencia colectiva
    # ==================================================

    new_territory_cumulative = (
        distinct_sites
        - initial_sites
    )

    efficiency = np.full(
        n_times,
        np.nan,
        dtype=float,
    )

    valid = (
        cumulative_moves > 0
    )

    efficiency[valid] = (
        new_territory_cumulative[valid]
        / cumulative_moves[valid]
    )

    # ==================================================
    # Resultado
    # ==================================================

    return {
        "time":
            np.arange(n_times),

        "distinct_sites":
            distinct_sites,

        "new_sites":
            new_sites,

        "moved_per_step":
            moved_per_step,

        "cumulative_moves":
            cumulative_moves,

        "efficiency":
            efficiency,

        "initial_sites":
            initial_sites,

        "final_efficiency":
            float(efficiency[-1])
            if np.isfinite(efficiency[-1])
            else np.nan,
    }


# ==================================================================
# 
def plot_collective_efficiency(
    eff_result,
):
    """
    Grafica la eficiencia colectiva acumulada:

        eta(t) =
        [S_union(t)-S_union(0)] / M(t)
    """

    time = eff_result[
        "time"
    ]

    efficiency = eff_result[
        "efficiency"
    ]

    valid = np.isfinite(
        efficiency
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        time[valid],
        efficiency[valid],
        linewidth=1.7,
    )

    ax.set(
        xlabel="Tiempo",
        ylabel=r"$\eta(t)$",
        title="Eficiencia colectiva de exploración",
        ylim=(0, 1.05),
    )
    ax.set_ylim(0, 0.03)

    ax.grid(
        True,
        alpha=0.3,
    )

    fig.tight_layout()

    plt.show()

# ==================================================================
# 
def compute_explored_area_auc(
    all_positions,
    cell_area=1.0,
):
    """
    Calcula el área explorada acumulada y su integral temporal.

    Definiciones
    ------------
    A_exp(t) = a0 * S_union(t)

    AUC_A = (1/T) * integral_0^T A_exp(t) dt

    Parameters
    ----------
    all_positions : ndarray
        Array de forma:

            (n_times, n_bees, 2)

    cell_area : float
        Área física representada por cada celda.

        Si cada celda tiene área unitaria:

            cell_area = 1.0

    Returns
    -------
    dict
        Contiene:

        time
            tiempos de la simulación.

        distinct_sites
            S_union(t).

        explored_area
            A_exp(t).

        cumulative_integral
            integral acumulada de A_exp(t).

        cumulative_mean_area
            promedio temporal acumulado del área explorada.

        auc_raw
            integral total sin normalizar.

        auc_area
            AUC_A = auc_raw / T.

        final_area
            área explorada al final de la simulación.
    """

    all_positions = np.asarray(
        all_positions
    )

    # --------------------------------------------------
    # Validación
    # --------------------------------------------------

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = all_positions.shape

    # ==================================================
    # 1. Sitios distintos acumulados
    # ==================================================

    x = all_positions[..., 0]
    y = all_positions[..., 1]

    xmin = int(x.min())
    ymin = int(y.min())
    ymax = int(y.max())

    ny = ymax - ymin + 1

    cell_ids = (
        (x.astype(np.int64) - xmin) * ny
        +
        (y.astype(np.int64) - ymin)
    )

    flat_ids = cell_ids.ravel()

    _, first_indices = np.unique(
        flat_ids,
        return_index=True,
    )

    first_visit_times = (
        first_indices // n_bees
    )

    new_sites = np.bincount(
        first_visit_times,
        minlength=n_times,
    )

    distinct_sites = np.cumsum(
        new_sites
    )

    # ==================================================
    # 2. Área explorada
    # ==================================================

    explored_area = (
        cell_area * distinct_sites
    )

    time = np.arange(
        n_times,
        dtype=float,
    )

    # ==================================================
    # 3. Integral acumulada mediante trapecios
    # ==================================================

    cumulative_integral = np.zeros(
        n_times,
        dtype=float,
    )

    if n_times > 1:

        dt = np.diff(time)

        trapezoids = (
            0.5
            * (
                explored_area[:-1]
                + explored_area[1:]
            )
            * dt
        )

        cumulative_integral[1:] = np.cumsum(
            trapezoids
        )

    # ==================================================
    # 4. Promedio temporal acumulado
    # ==================================================

    cumulative_mean_area = np.full(
        n_times,
        np.nan,
        dtype=float,
    )

    valid = time > 0

    cumulative_mean_area[valid] = (
        cumulative_integral[valid]
        / time[valid]
    )

    # En t=0 todavía no existe un intervalo temporal.
    cumulative_mean_area[0] = explored_area[0]

    # ==================================================
    # 5. AUC total
    # ==================================================

    T = time[-1] - time[0]

    auc_raw = float(
        cumulative_integral[-1]
    )

    if T > 0:

        auc_area = (
            auc_raw / T
        )

    else:

        auc_area = np.nan

    # ==================================================
    # Resultado
    # ==================================================

    return {
        "time":
            time,

        "distinct_sites":
            distinct_sites,

        "new_sites":
            new_sites,

        "explored_area":
            explored_area,

        "cumulative_integral":
            cumulative_integral,

        "cumulative_mean_area":
            cumulative_mean_area,

        "auc_raw":
            auc_raw,

        "auc_area":
            float(auc_area),

        "final_area":
            float(explored_area[-1]),

        "cell_area":
            cell_area,
    }

# ==================================================================
# 
def plot_explored_area_auc(
    auc_result,
):
    """
    Visualiza el área explorada y el AUC temporal normalizado.
    """

    time = auc_result[
        "time"
    ]

    explored_area = auc_result[
        "explored_area"
    ]

    auc_area = auc_result[
        "auc_area"
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    # --------------------------------------------------
    # Área explorada
    # --------------------------------------------------

    ax.plot(
        time,
        explored_area,
        linewidth=1.8,
        label=r"$A_{\mathrm{exp}}(t)$",
    )

    # --------------------------------------------------
    # Área bajo la curva
    # --------------------------------------------------

    ax.fill_between(
        time,
        0,
        explored_area,
        alpha=0.15,
        label="Área integrada",
    )

    # --------------------------------------------------
    # Promedio temporal = AUC_A
    # --------------------------------------------------

    ax.axhline(
        auc_area,
        linestyle="--",
        linewidth=1.5,
        label=(
            rf"$AUC_A={auc_area:.2f}$"
        ),
    )

    # --------------------------------------------------
    # Formato
    # --------------------------------------------------

    ax.set(
        xlabel="Tiempo",
        ylabel=r"$A_{\mathrm{exp}}(t)$",
        title="Área explorada integrada en el tiempo",
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    plt.show()

def plot_anisotropy_only(shape_result):
    """Grafica únicamente la anisotropía acumulada."""
    time = np.asarray(shape_result["time"])
    anisotropy = np.asarray(shape_result["anisotropy"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, anisotropy, marker="o", markersize=3)
    ax.set(
        xlabel="Tiempo",
        ylabel=r"$\mathcal{A}(t)$",
        title="Anisotropía espacial",
        ylim=(0, 1.05),
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


def compute_state_dynamics(all_states):
    """
    Calcula N_s(t) y f_s(t) para todos los estados presentes en all_states.

    all_states debe tener forma (n_times, n_bees).
    """
    states_array = np.asarray(all_states)

    if states_array.ndim != 2:
        raise ValueError("all_states debe tener forma (n_times, n_bees).")

    n_times, n_bees = states_array.shape
    states = np.unique(states_array)

    counts = np.column_stack([
        np.sum(states_array == state, axis=1)
        for state in states
    ]).astype(int)

    # Check de conservación de población
    if not np.all(counts.sum(axis=1) == n_bees):
        raise RuntimeError("La suma de individuos por estado no coincide con N.")

    fractions = counts / n_bees

    count_df = pd.DataFrame(counts, columns=states)
    count_df.insert(0, "time", np.arange(n_times))

    fraction_df = pd.DataFrame(fractions, columns=states)
    fraction_df.insert(0, "time", np.arange(n_times))

    return {
        "time": np.arange(n_times),
        "states": states,
        "counts": counts,
        "fractions": fractions,
        "count_df": count_df,
        "fraction_df": fraction_df,
        "n_bees": n_bees,
    }


def plot_state_dynamics(state_result):
    """Grafica número y fracción de abejas en cada estado."""
    time = state_result["time"]
    states = state_result["states"]
    counts = state_result["counts"]
    fractions = state_result["fractions"]

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.0))

    for j, state in enumerate(states):
        axs[0].plot(time, counts[:, j], label=str(state))
        axs[1].plot(time, fractions[:, j], label=str(state))

    axs[0].set(
        xlabel="Tiempo",
        ylabel=r"$N_s(t)$",
        title="Número de abejas por estado",
    )
    axs[1].set(
        xlabel="Tiempo",
        ylabel=r"$f_s(t)$",
        title="Fracción de abejas por estado",
        ylim=(0, 1.05),
    )

    for ax, label in zip(axs, ["a)", "b)"]):
        ax.grid(True, alpha=0.3)
        ax.text(
            -0.10, 1.03, label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    axs[0].legend()
    axs[1].legend()
    fig.tight_layout()
    plt.show()


def occupied_perimeter_from_cells(cells, cell_area=1.0):
    """
    Perímetro efectivo del conjunto de celdas:

        P_occ = sqrt(a0) * (4S - 2E),

    donde E cuenta pares adyacentes por borde.
    """
    cells = np.asarray(cells)

    if len(cells) == 0:
        return np.nan

    if cells.ndim != 2 or cells.shape[1] != 2:
        raise ValueError("cells debe tener forma (n_cells, 2).")

    if not np.allclose(cells, np.rint(cells)):
        raise ValueError(
            "P_occ está definido aquí para una retícula de coordenadas enteras."
        )

    cells_int = np.rint(cells).astype(np.int64)
    occupied = set(map(tuple, cells_int))

    E = 0
    for x, y in occupied:
        E += ((x + 1, y) in occupied)
        E += ((x, y + 1) in occupied)

    edge_length = np.sqrt(cell_area)
    return edge_length * (4 * len(occupied) - 2 * E)


def compute_perimeter_comparison(
    all_positions,
    cell_area=1.0,
    n_snapshots=60,
):
    """
    Calcula P_occ(t) y P_hull(t) sobre el territorio acumulado.
    El hull se calcula usando las celdas completas.
    """
    positions = np.asarray(all_positions)

    if positions.ndim != 3 or positions.shape[2] != 2:
        raise ValueError("all_positions debe tener forma (n_times, n_bees, 2).")

    n_times, n_bees, _ = positions.shape

    # Codificación de celdas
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
    first_times = first_indices // n_bees
    unique_cells = positions.reshape(-1, 2)[first_indices].astype(float)

    order = np.argsort(first_times)
    first_times = first_times[order]
    unique_cells = unique_cells[order]

    snapshot_times = np.unique(
        np.linspace(0, n_times - 1, int(n_snapshots), dtype=int)
    )
    if snapshot_times[-1] != n_times - 1:
        snapshot_times = np.append(snapshot_times, n_times - 1)

    side = np.sqrt(cell_area)
    half = side / 2.0

    rows = []

    for t in snapshot_times:
        n_visited = np.searchsorted(first_times, t, side="right")
        cells = unique_cells[:n_visited]

        p_occ = occupied_perimeter_from_cells(
            cells,
            cell_area=cell_area,
        )

        if len(cells) == 0:
            p_hull = np.nan
        else:
            cells_phys = cells * side
            corners = np.vstack([
                cells_phys + [-half, -half],
                cells_phys + [-half, +half],
                cells_phys + [+half, -half],
                cells_phys + [+half, +half],
            ])
            hull = ConvexHull(corners)
            p_hull = float(hull.area)  # en 2D, .area = perímetro

        ratio = (
            p_occ / p_hull
            if np.isfinite(p_occ) and np.isfinite(p_hull) and p_hull > 0
            else np.nan
        )

        rows.append({
            "time": int(t),
            "n_sites": int(n_visited),
            "occupied_perimeter": p_occ,
            "hull_perimeter": p_hull,
            "perimeter_ratio": ratio,
        })

    df = pd.DataFrame(rows)

    return {
        "time": df["time"].to_numpy(),
        "occupied_perimeter": df["occupied_perimeter"].to_numpy(),
        "hull_perimeter": df["hull_perimeter"].to_numpy(),
        "perimeter_ratio": df["perimeter_ratio"].to_numpy(),
        "table": df,
    }


def plot_perimeter_comparison(perimeter_result):
    """Compara P_occ y P_hull y muestra su razón."""
    time = perimeter_result["time"]
    p_occ = perimeter_result["occupied_perimeter"]
    p_hull = perimeter_result["hull_perimeter"]
    ratio = perimeter_result["perimeter_ratio"]

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))

    axs[0].plot(time, p_occ, marker="o", markersize=3, label=r"$P_{\mathrm{occ}}$")
    axs[0].plot(time, p_hull, marker="o", markersize=3, label=r"$P_{\mathrm{hull}}$")
    axs[0].set(
        xlabel="Tiempo",
        ylabel="Perímetro",
        title="Frontera efectiva vs convex hull",
    )
    axs[0].legend()

    axs[1].plot(time, ratio, marker="o", markersize=3)
    axs[1].axhline(1.0, linestyle="--", linewidth=1.0)
    axs[1].set(
        xlabel="Tiempo",
        ylabel=r"$P_{\mathrm{occ}}/P_{\mathrm{hull}}$",
        title="Complejidad relativa de la frontera",
    )

    for ax, label in zip(axs, ["a)", "b)"]):
        ax.grid(True, alpha=0.3)
        ax.text(
            -0.10, 1.03, label,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="bottom",
            clip_on=False,
        )

    fig.tight_layout()
    plt.show()