"""
config.py

Define SimulationConfig: un único objeto que agrupa TODOS los parámetros de una
simulación. Se instancia y se modifica exclusivamente desde run.py / run_parallel_ensemble.py;
esta clase no se toca salvo que se quiera agregar un parámetro nuevo al modelo.

Convenciones importantes (acordadas antes de escribir este código):
- food_mode="infinite": los parches nunca se agotan (patch_resources y
  reactivation_period se ignoran).
- food_mode="finite": los parches se agotan con el uso.
- reactivation_period=0: sin reactivación (si se agota, no vuelve).
- reactivation_period=K>0: cada parche, de forma INDIVIDUAL (no por reloj global),
  se reactiva K pasos después de haber llegado a 0 recursos.
- foraging_mode / resting_mode / unload_mode: cada uno puede ser "instant" (se
  resuelve de una vez) o "incremental" (de a 1 recurso por paso). Son tres perillas
  independientes porque corresponden a tres momentos distintos de la abeja:
  recolectar en el parche, reponer energía en el nido, descargar la mochila en el nido.

Opciones del modelo. Los valores por defecto reproducen
model-v2.0 bit a bit (prueba golden) y no consumen números aleatorios adicionales:
- geometria_parches: "legacy" (celdas [c-3, c+4] con lado 8) | "simetrica" (bloque
  reflejado por cuadrante; los cuatro parches a la misma distancia mínima del nido).
- destino_informado: "legacy" (centro del parche; se detiene en la primera celda del
  parche que toca la recta) | "disperso" (celda uniforme del parche en cada viaje).
- nivel_informacion: None (se deriva de recruitment_enabled: False → I0, True → I2) |
  "I0" | "I1" | "I2". Si se da explícitamente, prevalece y fija
  recruitment_enabled = (nivel_informacion == "I2").
- orden_actualizacion: "legacy" (orden fijo, pizarra visible de inmediato) |
  "aleatorio" (permutación por paso, pizarra con doble búfer).
- presupuesto_busqueda: "legacy" | "estricto" (presupuesto respetado y
  sin foraging en parches agotados).
- pizarra: "legacy" (FIFO de largo N sin bajas) | "vigente" (una entrada por abeja,
  renovada o retirada en su siguiente decisión).
- n_insp: 0 (regla original) | n > 0 (R3: estado `inspecting` durante n viajes;
  requiere I1 o I2 y control_destino = "ninguno").
- control_destino (R4): "ninguno" | "aleatorio_parche" (C-a) | "aleatorio_distancia"
  (C-b, Chebyshev) | "aleatorio_distancia_euclidiana" (C-b-E).
- sigma_B, desfase_o0 (control positivo de σ_B): cada abeja recibe un
  desfase entero y fijo de su reposo, o_i = máx(0, o₀ + round(σ_B·z_i)), z_i ~ N(0, 1),
  que se cumple una vez por ciclo al volver al nido (después de descargar y reponer,
  antes de decidir). sigma_B = 0 no consume el generador; con además desfase_o0 = 0 el
  resultado es bit a bit el del diseño sin la opción. desfase_o0 es común a los
  escenarios comparados (o₀ = ⌈3·σ_B,máx⌉).
- registro_*: qué se registra y en qué formato. No cambian la dinámica.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple

VALID_FOOD_MODES = ("infinite", "finite")
VALID_IO_MODES = ("instant", "incremental")
VALID_OPTIONS = {
    "geometria_parches": ("legacy", "simetrica"),
    "destino_informado": ("legacy", "disperso"),
    "orden_actualizacion": ("legacy", "aleatorio"),
    "presupuesto_busqueda": ("legacy", "estricto"),
    "pizarra": ("legacy", "vigente"),
    "control_destino": ("ninguno", "aleatorio_parche", "aleatorio_distancia",
                        "aleatorio_distancia_euclidiana"),
    "posiciones_dtype": ("int32", "int16"),
    "posiciones_codificacion": ("ninguna", "pasos-v1"),
    "estados_formato": ("texto", "codigos"),
}
VALID_INFO_LEVELS = ("I0", "I1", "I2")


@dataclass
class SimulationConfig:
    # --- generales ---
    max_steps: int
    n_bees: int

    # --- espacio ---
    hive_position: Tuple[int, int] = (0, 0)
    patches_centers: List[Tuple[int, int]] = field(
        default_factory=lambda: [(10, 10), (10, -10), (-10, 10), (-10, -10)]
    )
    patch_side: int = 8

    # --- comida ---
    food_mode: str = "infinite"          # "infinite" | "finite"
    patch_resources: float = 100.0       # solo aplica si food_mode == "finite"
    reactivation_period: int = 0         # 0 = sin reactivación; K>0 = pasos para reactivarse

    # --- colmena ---
    hive_initial_resources: float = 1_000_000.0

    # --- abeja ---
    max_search_steps: int = 30           # también define Rc (1 paso = 1 recurso, tasa fija)
    max_gather: int = 15                 # carga máxima, Rf
    alpha: float = 1.0                   # tasa de "tumble" del random walk (1.0 = RW puro)

    # --- comportamiento ---
    recruitment_enabled: bool = True
    foraging_mode: str = "instant"        # "instant" | "incremental"
    resting_mode: str = "incremental"     # "instant" | "incremental"
    unload_mode: str = "instant"          # "instant" | "incremental"

    # --- opciones del modelo (por defecto: legacy = model-v2.0) ---
    geometria_parches: str = "legacy"
    destino_informado: str = "legacy"
    nivel_informacion: Optional[str] = None
    orden_actualizacion: str = "legacy"
    presupuesto_busqueda: str = "legacy"
    pizarra: str = "legacy"
    n_insp: int = 0
    control_destino: str = "ninguno"
    sigma_B: float = 0.0
    desfase_o0: int = 0

    # --- registro; no cambia la dinámica ---
    registro_ciclos: bool = False
    registro_eventos: bool = False
    posiciones_dtype: str = "int32"
    posiciones_codificacion: str = "ninguna"   # "pasos-v1": código 0–8 por paso (model/posiciones.py)
    posiciones_submuestra: int = 0        # 0 = todas las abejas
    estados_formato: str = "texto"        # "texto" (<U20, legacy) | "codigos" (uint8)
    acumular_ocupacion: bool = False

    def __post_init__(self):
        if self.food_mode not in VALID_FOOD_MODES:
            raise ValueError(f"food_mode inválido: {self.food_mode!r} (usar {VALID_FOOD_MODES})")
        for name in ("foraging_mode", "resting_mode", "unload_mode"):
            value = getattr(self, name)
            if value not in VALID_IO_MODES:
                raise ValueError(f"{name} inválido: {value!r} (usar {VALID_IO_MODES})")
        if self.reactivation_period < 0:
            raise ValueError("reactivation_period no puede ser negativo")
        if self.max_steps <= 0 or self.n_bees <= 0:
            raise ValueError("max_steps y n_bees deben ser positivos")
        for name, allowed in VALID_OPTIONS.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} inválido: {getattr(self, name)!r} (usar {allowed})")
        if self.nivel_informacion is not None:
            if self.nivel_informacion not in VALID_INFO_LEVELS:
                raise ValueError(f"nivel_informacion inválido: {self.nivel_informacion!r}")
            self.recruitment_enabled = self.nivel_informacion == "I2"
        if self.n_insp < 0:
            raise ValueError("n_insp no puede ser negativo")
        if self.n_insp > 0 and self.info_level == "I0":
            raise ValueError("n_insp > 0 requiere I1 o I2 (en I0 no hay memoria)")
        if self.n_insp > 0 and self.control_destino != "ninguno":
            raise ValueError("n_insp > 0 no se combina con los controles de destino")
        if self.control_destino != "ninguno" and self.info_level == "I0":
            raise ValueError("los controles de destino requieren I1 o I2")
        if self.sigma_B < 0 or self.desfase_o0 < 0:
            raise ValueError("sigma_B y desfase_o0 no pueden ser negativos")
        if not 0 <= self.posiciones_submuestra <= self.n_bees:
            raise ValueError("posiciones_submuestra debe estar en [0, n_bees]")

    @property
    def info_level(self) -> str:
        """Nivel de información efectivo: I0, I1 o I2."""
        if self.nivel_informacion is not None:
            return self.nivel_informacion
        return "I2" if self.recruitment_enabled else "I0"

    def scenario_name(self) -> str:
        """Nombre de carpeta legible y determinado por la config: food-.../recruit-.../react-..."""
        if self.nivel_informacion is None:
            info = f"recruit-{'yes' if self.recruitment_enabled else 'no'}"
        else:
            info = f"info-{self.nivel_informacion}"
        parts = [f"food-{self.food_mode}", info]
        if self.food_mode == "finite":
            react = "none" if self.reactivation_period == 0 else f"{self.reactivation_period:03d}"
            parts.append(f"react-{react}")
        # sufijos solo para opciones no legacy: los nombres legacy no cambian
        for field, tag in (("geometria_parches", "geo"), ("destino_informado", "dest"),
                           ("orden_actualizacion", "orden"), ("presupuesto_busqueda", "pres"),
                           ("pizarra", "piz")):
            value = getattr(self, field)
            if value != "legacy":
                parts.append(f"{tag}-{value}")
        if self.n_insp > 0:
            parts.append(f"insp-{self.n_insp:02d}")
        if self.control_destino != "ninguno":
            parts.append(f"ctrl-{self.control_destino}")
        if self.sigma_B > 0 or self.desfase_o0 > 0:
            parts.append(f"sigB-{self.sigma_B:g}-o0-{self.desfase_o0}")
        return "_".join(parts)

    def to_npz_payload(self) -> dict:
        """Representación aplanada, lista para np.savez_compressed (sin listas/None anidados)."""
        data = asdict(self)
        data["hive_position"] = list(self.hive_position)
        data["patches_centers"] = [list(c) for c in self.patches_centers]
        if data["nivel_informacion"] is None:        # np.savez sin objetos (allow_pickle=False)
            data["nivel_informacion"] = ""
        return data
