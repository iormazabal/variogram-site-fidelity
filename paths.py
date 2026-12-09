"""
paths.py

Única fuente de rutas del proyecto. Todas son absolutas (se calculan desde la
ubicación de este archivo), así que no dependen del directorio de trabajo.

Estructura:
    data/raw/<dataset>/<escenario>/replica_XXX.npz   simulaciones crudas
    data/derived/<dataset>/<nombre>/                 resultados intermedios reutilizables
    outputs/<dataset>/<nombre>/                      figuras y tablas

Los datasets de producción (PRODUCTION_DATASETS) son de SOLO LECTURA.

Variable de entorno BEES_OUTPUTS: si está definida (y no vacía), reemplaza la carpeta outputs/
(ruta absoluta, o relativa al directorio de trabajo; se resuelve al importar este módulo). Sirve
para regenerar resultados en otra carpeta sin sobrescribir los agregados versionados o los del
paquete de reproducción. Sin la variable, el comportamiento es el de siempre (ROOT / "outputs").
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data"
RAW = DATA / "raw"
DERIVED = DATA / "derived"
EXTERNAL = DATA / "external"   # datos de terceros (ignorado por git), cada uno con README.md de procedencia
OUTPUTS = (Path(os.environ["BEES_OUTPUTS"]).expanduser().resolve()
           if os.environ.get("BEES_OUTPUTS") else ROOT / "outputs")
# Paquete de reproducción del artículo 1 (build_paquete.py): carpeta y .zip armados, ignorados por git.
DIST = ROOT / "dist"
# Fuentes versionadas del paquete (README, licencias, entorno, scripts de reproduce/).
PAQUETE = ROOT / "paquete"
# Scripts de verificación y hashes de referencia: en el repositorio, paquete/reproduce/; en el paquete
# de reproducción (que no tiene paquete/), reproduce/ en la raíz.
REPRODUCE = (PAQUETE if PAQUETE.is_dir() else ROOT) / "reproduce"
LEGACY = ROOT / "legacy"
DOCS = ROOT / "docs"
# Salidas teóricas estables para el manuscrito (figura 2; studies/teoria_fosc_cv.py); se versionan con git add -f.
TEORIA = OUTPUTS / "teoria"

PRODUCTION_DATASETS = ("v2.0_instant", "v2.0_incremental")
DEFAULT_DATASET = "v2.0_instant"

# Trayectorias de Mosqueiro et al. 2017 (doi:10.6084/m9.figshare.3619779).
MOSQUEIRO = EXTERNAL / "2017_Mosqueiro_site-fidelity"
# Vuelos de Bombus de Woodgate et al. 2016 (doi:10.1371/journal.pone.0160333, S1 Dataset).
WOODGATE = EXTERNAL / "2016_Woodgate"
# Fase de análisis empírico (paso 1, inventario; docs/EMPIRICO_PASO1_FACTIBILIDAD.md):
# Apis seguidas con dron, Stentiford et al. 2026 (doi:10.5281/zenodo.17792002);
STENTIFORD = EXTERNAL / "2026_Stentiford"
# hormigas Temnothorax de Hunt et al. 2016 (Dryad doi:10.5061/dryad.jk53j; fuente de los datos),
# reanalizadas por Lecheval et al. 2024 (figshare doi:10.6084/m9.figshare.c.7302779.v1, solo código R,
# en la subcarpeta rsif20240149_si_001/);
HUNT = EXTERNAL / "2016_Hunt"
# alcatraces atlánticos de Votier et al. 2017 (Dryad doi:10.5061/dryad.8m1nf).
VOTIER = EXTERNAL / "2017_Votier"
# Viajes de Apis registrados con RFID en la entrada, Klein et al. 2019 (Sci. Rep., doi:10.1038/s41598-019-42677-x,
# Dataset S1); inspección de factibilidad del CV de salida a salida (docs/EMPIRICO_KLEIN_FACTIBILIDAD.md).
KLEIN = EXTERNAL / "2019_Klein"


def dataset_dir(dataset: str) -> Path:
    """Carpeta de un dataset crudo: data/raw/<dataset>/."""
    return RAW / dataset


def scenario_dir(dataset: str, scenario: str, grupo: str = "") -> Path:
    """Carpeta de réplicas de un escenario: data/raw/<dataset>/<escenario>/, o
    data/raw/<dataset>/<grupo>/<escenario>/ con `grupo` (p. ej. "instant_N1000" en el piloto
    v2.1, donde el nombre de escenario no lleva el modo ni N)."""
    return RAW / dataset / grupo / scenario if grupo else RAW / dataset / scenario


def output_dir(dataset: str, name: str, mkdir: bool = True) -> Path:
    """Carpeta de figuras/tablas: outputs/<dataset>/<nombre>/."""
    path = OUTPUTS / dataset / name
    if mkdir:
        path.mkdir(parents=True, exist_ok=True)
    return path


def derived_dir(dataset: str, name: str, mkdir: bool = True) -> Path:
    """Carpeta de resultados intermedios: data/derived/<dataset>/<nombre>/."""
    path = DERIVED / dataset / name
    if mkdir:
        path.mkdir(parents=True, exist_ok=True)
    return path
