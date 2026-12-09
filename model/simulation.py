"""
simulation.py

Orquesta una réplica completa: arma el mapa y la colmena a partir de una
SimulationConfig, corre el loop de pasos, y guarda el resultado en un .npz.

Decisiones de diseño relevantes:
- Cada réplica genera su PROPIA semilla (a menos que se le pase una explícita) con
  `np.random.SeedSequence()`, y arma un único `np.random.Generator` a partir de ella.
  Ese generador se comparte entre la colmena y todas sus abejas (bee.hive.rng), así
  una sola semilla determina la réplica completa y no hay dependencia del estado
  aleatorio global de numpy. La semilla queda guardada en el propio .npz para poder
  reproducir esa réplica más adelante si hace falta.
- Las posiciones y estados se preasignan en arreglos de numpy de tamaño fijo
  (en vez de ir haciendo `list.append` y convertir al final), lo que evita
  duplicar memoria al convertir y es más rápido para T y N grandes.
- El nivel de recursos final de la colmena se lee directamente como atributo
  (`hive.resources`) al terminar la simulación, NO llamando a `hive.get_resources()`
  dentro del loop de pasos (ese era un bug real del código original: esa llamada
  no es un getter puro, resta recursos de verdad de la colmena en cada paso).
- Cada .npz guarda además `model_version` (model.MODEL_VERSION) y `git_commit`
  (hash de HEAD del repo; sufijo "-dirty" si hay cambios sin commitear en archivos
  versionados; "unknown" si git no está disponible). Son metadatos: no alteran
  ningún otro arreglo guardado.
- Registro (opciones registro_* de SimulationConfig). Con los valores por defecto,
  el resultado es idéntico al de model-v2.0. Con registro_ciclos / registro_eventos se
  agregan las tablas `ciclos` y `eventos` (model/recorder.py), que save_replica guarda
  en Parquet junto al .npz. posiciones_dtype, posiciones_submuestra, estados_formato y
  acumular_ocupacion cambian solo el almacenamiento.
"""

import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from model import MODEL_VERSION
from model.recorder import Recorder
from model.config import SimulationConfig
from model.hive import Hive
from model.map import Map


# Lista fija de los estados posibles del modelo (deben coincidir EXACTO con
# lo que devuelve get_state_name() en states.py). Se usa para guardar el
# estado de cada abeja como un número chico (uint8) en vez de la palabra
# completa durante el loop de pasos -- ver nota de memoria más abajo.
# Los estados nuevos se agregan AL FINAL: los códigos 0-5 de legacy no cambian.
STATE_NAMES = [
    "resting",
    "searching uninformed",
    "searching informed",
    "foraging",
    "returning",
    "recruiting",
    "deciding",            # nivel I1 (R2)
    "inspecting",          # R3 (n_insp > 0)
    "control_handling",    # R4, C-b / C-b-E
]
_STATE_TO_CODE = {name: np.uint8(i) for i, name in enumerate(STATE_NAMES)}


def _encode_states(state_names) -> np.ndarray:
    """Convierte una lista de nombres de estado (strings) a códigos uint8."""
    return np.array([_STATE_TO_CODE[s] for s in state_names], dtype=np.uint8)


def build_map(config: SimulationConfig) -> Map:
    infinite = config.food_mode == "infinite"
    map_ = Map()
    for center in config.patches_centers:
        map_.add_flower_patch(
            center=center,
            side=config.patch_side,
            initial_resources=config.patch_resources,
            infinite=infinite,
            reactivation_period=config.reactivation_period,
            geometria=config.geometria_parches,
        )
    return map_


def run_simulation(config: SimulationConfig, seed: Optional[int] = None) -> dict:
    """Corre UNA réplica completa y devuelve un diccionario con todos los
    resultados. No guarda nada a disco (eso lo hace save_replica)."""
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    rng = np.random.default_rng(seed)

    map_ = build_map(config)
    recorder = None
    if config.registro_ciclos or config.registro_eventos:
        recorder = Recorder(config.n_bees, ciclos=config.registro_ciclos, eventos=config.registro_eventos)
    hive = Hive(config, map_, rng, recorder=recorder)

    n_steps = config.max_steps
    n_patches = len(map_.flower_patches)

    # abejas cuyas posiciones se guardan (submuestra determinista, sin usar rng)
    if config.posiciones_submuestra:
        tracked = np.unique(np.linspace(0, config.n_bees - 1, config.posiciones_submuestra).round().astype(int))
    else:
        tracked = None
    pos_dtype = np.int16 if config.posiciones_dtype == "int16" else np.int32
    n_tracked = config.n_bees if tracked is None else len(tracked)

    # ocupación acumulada en línea (todas las abejas, todos los pasos)
    occ = occ_forage = None
    if config.acumular_ocupacion:
        cells = np.array([c for p in map_.flower_patches for c in p.cells])
        half = int(max(np.abs(cells).max(), 0)) + config.max_search_steps + 2
        occ_origin = -half
        occ = np.zeros((2 * half + 1, 2 * half + 1), dtype=np.int64)
        occ_forage = np.zeros_like(occ)
        forage_code = _STATE_TO_CODE["foraging"]

    # --- ARREGLO DE MEMORIA (ver conversación) ---
    # all_positions: int32 en vez de int64 -> misma información, mitad de
    # memoria (las coordenadas nunca se acercan al límite de int32).
    all_positions = np.empty((n_steps + 1, n_tracked, 2), dtype=pos_dtype)

    # all_states: códigos uint8 (1 byte) DURANTE el loop, en vez de texto
    # "<U20" (80 bytes fijos por elemento, sin importar el largo real de la
    # palabra). Con N=1000, T=100,000, esto es la diferencia entre ~8 GB y
    # ~0.1 GB sostenidos durante toda la simulación. Recién al final se
    # convierte a texto -- una sola vez, vectorizado -- así que el formato
    # final que se guarda al .npz y que usa el resto del pipeline (io.py,
    # todas las funciones de análisis) NO CAMBIA EN NADA.
    all_states_codes = np.empty((n_steps + 1, config.n_bees), dtype=np.uint8)

    patch_resources_history = np.empty((n_patches, n_steps + 1), dtype=float)

    def _record(step):
        pos = hive.get_bees_positions()
        codes = _encode_states(hive.get_bees_states())
        if pos_dtype is np.int16 and np.abs(pos).max() > np.iinfo(np.int16).max:
            raise OverflowError("posición fuera del rango de int16")
        all_positions[step] = pos if tracked is None else pos[tracked]
        all_states_codes[step] = codes
        patch_resources_history[:, step] = [p.resources for p in map_.flower_patches]
        if recorder is not None:
            fieles[step] = recorder.n_fieles
            memoria[step] = sum(b.last_patch_index is not None for b in hive.bees)
            entregado[step] = hive.entregado_total
        if occ is not None:
            ij = pos - occ_origin
            inside = np.all((ij >= 0) & (ij < occ.shape[0]), axis=1)
            np.add.at(occ, (ij[inside, 0], ij[inside, 1]), 1)
            f = inside & (codes == forage_code)
            np.add.at(occ_forage, (ij[f, 0], ij[f, 1]), 1)

    fieles = np.zeros(n_steps + 1, dtype=np.int32) if recorder is not None else None
    memoria = np.zeros(n_steps + 1, dtype=np.int32) if recorder is not None else None     # abejas con parche en memoria
    entregado = np.zeros(n_steps + 1, dtype=np.float64) if recorder is not None else None  # recurso al nido, acumulado
    _record(0)
    for step in range(1, n_steps + 1):
        hive.do_step()
        _record(step)

    # Conversión a texto, UNA SOLA VEZ, ya terminado el loop (indexado
    # vectorizado: cada código 0-5 se reemplaza por su palabra correspondiente).
    if config.estados_formato == "codigos":
        all_states = all_states_codes
    else:
        all_states = np.asarray(STATE_NAMES)[all_states_codes]

    results = {
        "seed": seed,
        "all_positions": all_positions,
        "all_states": all_states,
        "patch_resources_history": patch_resources_history,
        "final_hive_resources": hive.resources,
        "cell_list": np.array([cell for p in map_.flower_patches for cell in p.cells]),
    }
    if config.estados_formato == "codigos":
        results["state_names"] = np.asarray(STATE_NAMES)
    if tracked is not None:
        results["tracked_bees"] = tracked
    if occ is not None:
        results["occupancy"] = occ
        results["occupancy_foraging"] = occ_forage
        results["occupancy_origin"] = np.array([occ_origin, occ_origin])
    if config.sigma_B > 0 or config.desfase_o0 > 0:     # desfase fijo por abeja
        results["desfase_reposo"] = np.array([b.rest_offset for b in hive.bees], dtype=np.int32)
    if recorder is not None:
        results.update(recorder.tables())
        results["fieles_por_paso"] = fieles
        results["memoria_por_paso"] = memoria
        results["entregado_acumulado"] = entregado
    return results


_REPO_ROOT = Path(__file__).resolve().parent.parent


def _git_commit() -> str:
    """Hash de HEAD del repo del modelo, con sufijo "-dirty" si hay cambios sin
    commitear en archivos versionados. "unknown" si no se puede determinar."""
    try:
        def git(*args):
            return subprocess.run(
                ["git", "-C", str(_REPO_ROOT), *args],
                capture_output=True, text=True, check=True, timeout=10,
            ).stdout.strip()
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def save_replica(results: dict, config: SimulationConfig, output_path: Path) -> None:
    """Guarda una réplica en un único .npz: la config completa (aplanada) +
    todos los resultados de la simulación."""
    payload = config.to_npz_payload()
    payload.update(
        {
            "seed": results["seed"],
            "all_states": results["all_states"],
            "patch_resources_history": results["patch_resources_history"],
            "final_hive_resources": results["final_hive_resources"],
            "cell_list": results["cell_list"],
            "model_version": MODEL_VERSION,
            "git_commit": _git_commit(),
        }
    )
    for key in ("state_names", "tracked_bees", "occupancy", "occupancy_foraging", "occupancy_origin",
                "fieles_por_paso", "memoria_final_parche", "memoria_final_calidad", "desfase_reposo",
                "memoria_por_paso", "entregado_acumulado"):
        if key in results:                       # solo con opciones de registro no legacy
            payload[key] = results[key]
    if config.posiciones_codificacion == "pasos-v1":     # sin pérdida; error si un paso supera una celda
        from model.posiciones import codificar
        payload.update(codificar(results["all_positions"]))
    else:
        payload["all_positions"] = results["all_positions"]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    for table in ("ciclos", "eventos"):
        if table in results:
            _write_table(results[table], output_path.with_name(f"{output_path.stem}_{table}.parquet"))


def _write_table(columns: dict, path: Path) -> None:
    """Parquet con pyarrow, columna por columna (sin armar un DataFrame: pandas consolida las
    columnas en un bloque y las vuelve a copiar a Arrow, lo que duplicaba el pico de memoria
    con T = 10⁵). Leído con pandas da el mismo DataFrame que `pd.DataFrame(columns).to_parquet(
    index=False)`: int64, float64, bool y cadenas como `object` (prueba en
    tests/model/test_registro_columnas.py)."""
    import pyarrow as pa                         # solo se necesita con registro activo
    import pyarrow.parquet as pq
    arrays = []
    for c, v in columns.items():
        v = np.asarray(v)
        arrays.append(pa.array(v, type=pa.string()) if v.dtype.kind in "OU" else pa.array(v))
    pq.write_table(pa.Table.from_arrays(arrays, names=list(columns)), path)
