"""
bee.py

Define la clase Bee (la abeja). Guarda su posición, memoria de forrajeo (Rc/Rf) y
delega todo el comportamiento a su estado actual (ver states.py).

Decisiones de diseño relevantes (acordadas con el usuario antes de escribir esto):
- La abeja NO guarda su propia copia de `map` ni `alpha` ni `rng`: todo eso ya vive
  en `hive` (bee.hive.map, bee.hive.config.alpha, bee.hive.rng), para no duplicar
  referencias que ya son accesibles desde la colmena.
- Rc (energía propia) y "pasos máximos" son la misma cantidad, con una tasa fija de
  1 recurso por paso (así lo pide el PDF del modelo). `max_search_steps` es la única
  fuente de verdad; `resources_used` es la deuda acumulada. El presupuesto restante
  siempre se calcula con la misma fórmula, sin importar si la reposición ocurrió en
  el nido o en un parche (esto corrige un bug real del código original, donde ambas
  rutas usaban fórmulas distintas y el presupuesto podía crecer sin límite).
"""

import numpy as np

# Estados "de nido" y "de salida": su transición marca el inicio de un viaje
# (registro de ciclos). Deben coincidir con get_state_name() de states.py.
NEST_STATES = ("resting", "recruiting", "deciding")
DEPARTURE_STATES = ("searching uninformed", "searching informed", "inspecting")


class Bee:
    def __init__(self, bee_id: int, state, position, hive) -> None:
        self.bee_id = bee_id
        self.hive = hive
        self.position = np.array(position, dtype=int)

        # origen del destino del próximo viaje: sin_informacion | propio | pizarra | control
        # (lo fija el paso de decisión; solo lo lee el registro, no altera la dinámica)
        self.trip_origin = "sin_informacion"
        self.target_patch = None

        # R3 (n_insp > 0): parche en inspección y viajes de inspección hechos (+1)
        self.inspection_patch = None
        self.inspection_count = 0
        # parches donde la abeja extrajo recurso alguna vez; solo lo usa R3
        self.foraged_patches = set()
        # R4, C-b / C-b-E: celda de control del viaje y carga/reposo ficticios
        self.control_cell = None
        self.control_ficticio = False
        # pasos extra de reposo por ciclo (fijo en la vida de la abeja; Hive lo fija)
        self.rest_offset = 0

        self.state = None
        self.change_state(state)          # con registro: abre el viaje inicial en t=0

        self.gathered_resources = 0.0          # Rf actualmente en la mochila
        self.max_resources = hive.config.max_gather

        self.resources_used = 0.0              # deuda de Rc pendiente de reponer
        self.max_search_steps = hive.config.max_search_steps

        self.step_counter = 0
        self.direction_idx = int(hive.rng.integers(8))

        self.last_patch_index = None
        self.target_cell = None           # celda de destino del viaje informado actual
        self.last_patch_quality = 0.0

    # --- estado ---
    def change_state(self, new_state) -> None:
        old_name = self.state.get_state_name() if self.state is not None else None
        self.state = new_state
        self.state.set_bee(self)
        rec = self.hive.recorder
        if rec is not None:
            new_name = new_state.get_state_name()
            if new_name in DEPARTURE_STATES and (old_name is None or old_name in NEST_STATES):
                rec.departure(self, new_name)
            elif new_name == "resting" and old_name == "returning":
                rec.arrival(self)

    def do_bee_thing(self) -> None:
        self.state.do_thing()

    # --- movimiento ---
    def move_bee(self, new_position) -> None:
        self.position = np.asarray(new_position, dtype=int)
        self.resources_used += 1  # cada paso cuesta 1 recurso, tasa fija (PDF)
        self.step_counter += 1
        rec = self.hive.recorder
        if rec is not None:
            rec.move(self)        # distancia máxima por viaje

    def reset_step_counter(self) -> None:
        self.step_counter = 0

    def remaining_search_steps(self) -> float:
        """Presupuesto de pasos de búsqueda que le queda a la abeja en este momento."""
        return self.max_search_steps - self.resources_used

    def can_start_travel(self) -> bool:
        return self.remaining_search_steps() >= 1

    def replenish_resources(self, amount: float) -> None:
        """Repone `amount` unidades de Rc. Fórmula única, usada tanto si la
        reposición ocurre en el nido como en un parche."""
        self.resources_used = max(0.0, self.resources_used - amount)

    # --- carga (Rf) ---
    def is_at_maximum_gathered_resources(self) -> bool:
        return self.gathered_resources >= self.max_resources

    def add_to_gathered_resources(self, amount: float) -> None:
        self.gathered_resources += amount

    def unload_food(self) -> float:
        """Descarga la mochila hacia la colmena. Respeta hive.config.unload_mode:
        'instant' entrega todo de una vez; 'incremental' entrega de a 1 recurso."""
        if self.hive.config.unload_mode == "instant":
            amount = self.gathered_resources
            self.gathered_resources = 0.0
            return amount
        # incremental
        if self.gathered_resources > 0:
            self.gathered_resources -= 1
            return 1.0
        return 0.0

    # --- decisiones de reclutamiento ---
    def _quality_probability(self) -> float:
        if self.max_resources == 0:
            return 0.0
        return self.last_patch_quality / self.max_resources

    def keep_patch(self) -> bool:
        """Probabilidad de mantener el último parche visitado, basada en su calidad."""
        return self.hive.rng.random() < self._quality_probability()

    def should_advertise(self) -> bool:
        """Probabilidad de anunciar el parche mantenido en la pizarra de reclutamiento."""
        return self.hive.rng.random() < self._quality_probability()

    def get_last_foraging_index(self):
        return self.last_patch_index

    # --- memoria (R2) ---
    def forget_patch(self) -> None:
        """I0: borra la memoria del parche al volver al nido."""
        self.last_patch_index = None
        self.last_patch_quality = 0.0

    # --- inspección (R3) ---
    def begin_inspection(self, patch_index: int, al_llegar: bool) -> None:
        """Marca el parche "en inspección" con el contador en 1. La memoria
        queda en ese parche; la calidad la fija quien llama (carga parcial o 0)."""
        self.inspection_patch = patch_index
        self.inspection_count = 1
        self.last_patch_index = patch_index
        if al_llegar:
            self.last_patch_quality = 0.0
        rec = self.hive.recorder
        if rec is not None:
            rec.inspection_start(self, patch_index, al_llegar)

    def end_inspection(self, reactivado: bool) -> None:
        """Fin de la inspección: el parche se reactivó (la memoria sigue) o se agotaron
        los n_insp viajes (se borra la memoria)."""
        patch_index = self.inspection_patch
        self.inspection_patch = None
        self.inspection_count = 0
        if not reactivado:
            self.forget_patch()
        rec = self.hive.recorder
        if rec is not None:
            rec.inspection_end(self, patch_index, reactivado)

    def observe_depleted_patch(self, patch_index: int) -> None:
        """presupuesto_busqueda = "estricto": la abeja no entra en foraging en un parche
        agotado, pero su memoria queda igual que en legacy tras un foraging con
        extracción nula (ForagingState: last_patch_index = parche, calidad = 0)."""
        self.last_patch_index = patch_index
        self.last_patch_quality = 0.0
        rec = self.hive.recorder
        if rec is not None:
            rec.depleted_encounter(self, patch_index)
