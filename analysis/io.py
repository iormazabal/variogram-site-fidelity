"""
io.py

Carga las réplicas guardadas por la Fase 1 (un .npz por réplica, dentro de
data/raw/<dataset>/<nombre-del-escenario>/replica_XXX.npz; ver paths.py) y las deja listas para que las
funciones de análisis las procesen una por una.

No junta las réplicas en un solo arreglo gigante (all_positions de 1000 abejas
x 10001 pasos x 50 réplicas sería enorme) — cada réplica se procesa de a una,
y son las funciones de agregación (ver aggregate.py) las que combinan los
resultados YA RESUMIDOS de cada una.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np


@dataclass
class Replica:
    """Una réplica ya cargada, lista para analizar."""
    path: Path
    replica_id: int
    seed: int
    all_positions: np.ndarray   # (T+1, N, 2)
    all_states: Optional[np.ndarray]  # (T+1, N) o None
    patch_resources_history: Optional[np.ndarray]
    cell_list: Optional[np.ndarray]
    config: dict  # todos los campos de SimulationConfig, tal como quedaron guardados
    tracked_bees: Optional[np.ndarray] = None   # índices de abejas guardadas (submuestra)
    extra: Optional[dict] = None                # otras claves (ocupación, versión, commit)


def _extract_replica_id(path: Path) -> int:
    # espera nombres tipo "replica_003.npz"
    stem = path.stem
    digits = "".join(c for c in stem if c.isdigit())
    return int(digits) if digits else -1


def leer_npz(path: Path) -> dict:
    """**Único lector** de los .npz de réplica del análisis: devuelve todas las claves, con
    `all_positions` reconstruido si el archivo usa el formato codificado en pasos
    (`posiciones_formato` = "pasos-v1", model/posiciones.py; DATOS_README.md) — mismos
    valores y dtype que el formato anterior, que se sigue leyendo tal cual (piloto v2.1,
    v2.0). Las claves `posiciones_*` no se devuelven."""
    with np.load(Path(path), allow_pickle=False) as data:
        d = {k: data[k] for k in data.files}
    if "posiciones_formato" in d:
        from model.posiciones import CLAVES, decodificar
        d["all_positions"] = decodificar(d)
        d = {k: v for k, v in d.items() if k not in CLAVES}
    return d


def load_replica(path: Path, decode_states: bool = True) -> Replica:
    """Carga una réplica. Compatible con los .npz v2.0 (estados en texto) y con el
    formato del encargo (estados en uint8 + `state_names`). Con decode_states=True,
    los estados se devuelven siempre como texto, como espera el análisis original;
    con False, los códigos uint8 se devuelven tal cual (mucho menos memoria)."""
    path = Path(path)
    d = leer_npz(path)
    if "state_names" in d and d.get("all_states") is not None and decode_states:
        d["all_states"] = d["state_names"][d["all_states"]]

    config_keys = [
        "max_steps", "n_bees", "hive_position", "patches_centers", "patch_side",
        "food_mode", "patch_resources", "reactivation_period",
        "hive_initial_resources", "max_search_steps", "max_gather", "alpha",
        "recruitment_enabled", "foraging_mode", "resting_mode", "unload_mode",
        # opciones del encargo (ausentes en v2.0)
        "geometria_parches", "destino_informado", "nivel_informacion", "orden_actualizacion",
        "presupuesto_busqueda", "registro_ciclos", "registro_eventos", "posiciones_dtype",
        "posiciones_submuestra", "estados_formato", "acumular_ocupacion",
    ]
    config = {k: d[k] for k in config_keys if k in d}

    return Replica(
        path=path,
        replica_id=_extract_replica_id(path),
        seed=int(d["seed"]),
        all_positions=d["all_positions"],
        all_states=d.get("all_states"),
        patch_resources_history=d.get("patch_resources_history"),
        cell_list=d.get("cell_list"),
        config=config,
        tracked_bees=d.get("tracked_bees"),
        extra={k: d[k] for k in ("occupancy", "occupancy_foraging", "occupancy_origin",
                                 "model_version", "git_commit", "state_names",
                                 "fieles_por_paso", "memoria_final_parche",
                                 "memoria_final_calidad", "memoria_por_paso",
                                 "entregado_acumulado") if k in d},
    )


def load_tables(path: Path) -> dict:
    """Tablas de ciclos y eventos guardadas junto a la réplica (Parquet), si existen."""
    import pandas as pd
    path = Path(path)
    out = {}
    for table in ("ciclos", "eventos"):
        f = path.with_name(f"{path.stem}_{table}.parquet")
        if f.exists():
            out[table] = pd.read_parquet(f)
    return out


def iter_replicas(scenario_dir: Path) -> Iterator[Replica]:
    """Itera, una por una, las réplicas de un escenario (orden por nombre de archivo)."""
    scenario_dir = Path(scenario_dir)
    paths = sorted(scenario_dir.glob("replica_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No se encontraron réplicas en {scenario_dir}")
    for path in paths:
        yield load_replica(path)


def count_replicas(scenario_dir: Path) -> int:
    return len(list(Path(scenario_dir).glob("replica_*.npz")))
