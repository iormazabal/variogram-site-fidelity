"""
states.py

Los estados posibles de una abeja:
Searching Uninformed, Searching Informed, Foraging, Returning, Resting, Recruiting
y, con nivel_informacion = "I1", Deciding.

Cada estado sabe:
  1) qué hacer en un paso de tiempo (do_thing),
  2) cómo actualizar los datos de la abeja llamando a sus métodos,
  3) cuándo cambiar de estado.

Nota de diseño: la lógica de "¿encontré un parche? ¿se me acabaron los pasos?" vive
en un único método (`SearchingState._check_state_transition`), compartido por
SearchingUninformedState y SearchingInformedState. En la versión original del
código, este bloque estaba duplicado entre ambas clases, y una de las dos copias
tenía un bug de transición perdida. Al vivir en un solo lugar, ese tipo de bug ya
no puede ocurrir.

Opciones del modelo (valores por defecto = legacy, idénticos a model-v2.0):
- destino_informado = "disperso" (R1): en cada viaje informado se sortea una celda
  uniforme del parche; la abeja vuela hasta esa celda sin detenerse antes en otras
  celdas del parche. La búsqueda local de R1 no aplica con recursos por parche.
- nivel_informacion (R2): I0 borra la memoria al volver al nido; I1 decide con su
  memoria en un paso propio (`deciding`), sin pizarra; I2 es el comportamiento actual.
- presupuesto_busqueda = "estricto": una abeja no entra en `foraging` en un
  parche agotado (registra la observación en su memoria, como hace legacy) y sigue
  buscando con los pasos que le quedan.
- pizarra = "vigente": en cada decisión en el nido la abeja
  renueva su entrada (conserva y anuncia) o la retira (hive.py).
- n_insp > 0 (R3): si el parche se agota mientras la abeja recolecta, o si
  llega informada a su parche y lo encuentra agotado, pasa a `returning` con el parche
  "en inspección" y el contador en 1, sin sortear `keep_patch`. En los
  viajes siguientes vuela a su parche en `inspecting` (no anuncia). Una recluta que
  llega a un parche vacío donde nunca extrajo recurso no entra en inspección.
- control_destino (R4): C-a sustituye el parche de cada viaje informado por uno
  uniforme entre los reales; C-b y C-b-E sustituyen el destino por una celda a la
  distancia de un destino de R1 con ángulo uniforme, con manipulación y reposo
  ficticios (`control_handling`).
Los ganchos `rec.*` solo actúan si hive.recorder existe (registro) y nunca
consumen números aleatorios.
"""

from abc import ABC, abstractmethod

import numpy as np

from model.geometry import DIRECTIONS_8, bresenham


class AbstractBeeState(ABC):
    def __init__(self):
        self.bee = None

    def set_bee(self, bee) -> None:
        self.bee = bee

    @abstractmethod
    def do_thing(self):
        ...

    @abstractmethod
    def get_state_name(self) -> str:
        ...


class RestingState(AbstractBeeState):
    """La abeja está en el nido: primero descarga la mochila (Rf), y solo cuando
    ya no le queda nada por descargar empieza a reponer su propia energía (Rc).
    Una vez que ambas cosas están resueltas, cumple su desfase fijo de reposo
    (bee.rest_offset pasos; 0 por defecto) y decide su próximo destino. Cada
    llegada al nido crea un RestingState nuevo, así que el desfase se cumple una vez por
    ciclo."""

    def __init__(self):
        super().__init__()
        self.offset_left = None

    def get_state_name(self) -> str:
        return "resting"

    def do_thing(self):
        bee = self.bee
        bee.reset_step_counter()

        if bee.gathered_resources > 0:
            unloaded = bee.unload_food()
            if not bee.control_ficticio:     # C-b: descarga ficticia, la colmena no cambia
                bee.hive.add_to_gathered_resources(unloaded)
            return  # un paso, una acción: primero se descarga toda la mochila

        if bee.resources_used > 0:
            mode = bee.hive.config.resting_mode
            requested = bee.resources_used if mode == "instant" else 1.0
            if bee.control_ficticio:         # C-b: reposición ficticia, sin tocar la colmena
                granted = requested
            else:
                granted = bee.hive.get_resources(requested)
            bee.replenish_resources(granted)
            return

        if self.offset_left is None:
            self.offset_left = bee.rest_offset
        if self.offset_left > 0:             # desfase fijo de la abeja
            self.offset_left -= 1
            return

        bee.control_ficticio = False

        # ya no tiene mochila ni deuda pendiente: decide destino
        level = bee.hive.config.info_level
        if level == "I2":
            bee.change_state(RecruitingState())
        elif level == "I1":
            bee.change_state(DecidingState())
        else:
            bee.forget_patch()  # I0: sin memoria (en legacy, la memoria nunca se usaba)
            bee.trip_origin = "sin_informacion"
            bee.change_state(SearchingUninformedState())


class SearchingState(AbstractBeeState):
    """Clase base con la lógica compartida de movimiento aleatorio y de
    transición de estado. No se instancia directamente."""

    def _random_step(self):
        bee = self.bee
        rng = bee.hive.rng
        if rng.random() < bee.hive.config.alpha:
            bee.direction_idx = int(rng.integers(8))
        d = DIRECTIONS_8[bee.direction_idx]
        bee.move_bee(bee.position + d)

    def _patch_allowed(self) -> bool:
        """¿Puede la abeja entrar en foraging en la celda actual? (R1 lo restringe)."""
        return True

    def _check_state_transition(self):
        bee = self.bee
        hive = bee.hive
        patch = hive.map.get_flower_patch_in_position(bee.position)
        if patch is not None and self._patch_allowed():
            if (hive.config.n_insp > 0 and self.get_state_name() == "searching informed"
                    and patch is bee.target_patch and patch.is_depleted()
                    and hive.map.get_patch_index(patch) in bee.foraged_patches):
                # R3: llega a su parche y lo encuentra agotado → inspección,
                # con precedencia sobre el presupuesto estricto. Una recluta que nunca
                # extrajo recurso aquí sigue la regla original (searching uninformed).
                idx = hive.map.get_patch_index(patch)
                if hive.recorder is not None:
                    hive.recorder.depleted_encounter(bee, idx)
                bee.begin_inspection(idx, al_llegar=True)
                bee.change_state(ReturningState())
                return
            if hive.config.presupuesto_busqueda == "estricto" and patch.is_depleted():
                # no entra en foraging; registra lo observado, como en legacy, y
                # sigue buscando al azar con los pasos que le quedan (una abeja informada
                # deja de seguir su recta: su destino está vacío)
                bee.observe_depleted_patch(hive.map.get_patch_index(patch))
                if bee.remaining_search_steps() > 0:
                    if self.get_state_name() != "searching uninformed":
                        bee.change_state(SearchingUninformedState())
                    return
            else:
                if hive.recorder is not None and self.get_state_name() == "searching uninformed":
                    hive.recorder.discovery(bee, hive.map.get_patch_index(patch))
                bee.change_state(ForagingState())
                return
        if bee.remaining_search_steps() <= 0:
            bee.change_state(ReturningState())


class SearchingUninformedState(SearchingState):
    """Random walk clásico: la abeja no sabe dónde hay comida."""

    def get_state_name(self) -> str:
        return "searching uninformed"

    def do_thing(self):
        self._random_step()
        self._check_state_transition()


class SearchingInformedState(SearchingState):
    """La abeja ya conoce un parche (por experiencia propia o por reclutamiento) y
    va directo a él en línea recta (Bresenham).

    legacy:   destino = centro del parche; entra en foraging en la primera celda de
              un parche que toque la recta.
    disperso: destino = celda uniforme del parche, sorteada en cada viaje; solo entra
              en foraging al llegar a esa celda."""

    def __init__(self):
        super().__init__()
        self.path_to_target = None  # se calcula una sola vez, la primera vez que se necesita
        self.target = None

    def get_state_name(self) -> str:
        return "searching informed"

    def _patch_allowed(self) -> bool:
        if self.bee.hive.config.destino_informado == "legacy":
            return True
        return self.target is not None and tuple(int(c) for c in self.bee.position) == self.target

    def _plan_path(self):
        bee = self.bee
        hive = bee.hive
        x1, y1 = (int(c) for c in bee.position)
        patch = bee.target_patch
        if hive.config.destino_informado == "disperso":
            cells = patch.cells
            self.target = tuple(cells[int(hive.rng.integers(len(cells)))])
        else:
            self.target = tuple(int(c) for c in patch.get_position())
        bee.target_cell = self.target
        if hive.recorder is not None:
            hive.recorder.target(bee, hive.map.get_patch_index(patch), self.target)
        path = bresenham(x1, y1, self.target[0], self.target[1])
        if path and path[0] == (x1, y1):
            path.pop(0)
        self.path_to_target = path

    def do_thing(self):
        bee = self.bee
        if bee.target_patch is None:
            # No debería pasar en uso normal, pero si ocurre, no se queda pegada.
            self._random_step()
        else:
            if self.path_to_target is None:
                self._plan_path()
            if self.path_to_target:
                bee.move_bee(self.path_to_target.pop(0))
            elif self.bee.hive.config.destino_informado == "disperso" and not self._patch_allowed():
                # Recta terminada sin llegar a la celda (no ocurre: Bresenham termina en ella)
                self._random_step()
        self._check_state_transition()


class ForagingState(AbstractBeeState):
    """La abeja está sobre un parche. Prioridad (según PDF): primero repone su
    propia energía (Rc); solo cuando ya no debe nada, empieza a cargar para la
    colmena (Rf)."""

    def __init__(self):
        super().__init__()
        self.gathered_this_trip = 0.0  # memoria para evaluar la calidad del parche después
        self.extracted_any = False     # extrajo algo en esta estadía (R3)

    def get_state_name(self) -> str:
        return "foraging"

    def do_thing(self):
        bee = self.bee
        patch = bee.hive.map.get_flower_patch_in_position(bee.position)
        bee.last_patch_index = bee.hive.map.get_patch_index(patch)

        mode = bee.hive.config.foraging_mode
        extracted = 0.0

        if mode == "instant":
            if bee.resources_used > 0:
                debt = bee.resources_used
                got = patch.extract_resources(debt)
                bee.replenish_resources(got)
                extracted = got
            else:
                remaining_capacity = bee.max_resources - bee.gathered_resources
                if remaining_capacity > 0:
                    got = patch.extract_resources(remaining_capacity)
                    bee.add_to_gathered_resources(got)
                    self.gathered_this_trip += got
                    extracted = got
        else:  # incremental: de a 1 recurso por paso
            got = patch.extract_resources(1.0)
            extracted = got
            if bee.resources_used > 0:
                bee.replenish_resources(got)
            else:
                bee.add_to_gathered_resources(got)
                self.gathered_this_trip += got

        rec = bee.hive.recorder
        if rec is not None:
            rec.foraging_step(bee, bee.last_patch_index, extracted)
        if extracted > 0:
            self.extracted_any = True
            bee.foraged_patches.add(bee.last_patch_index)

        if bee.is_at_maximum_gathered_resources():
            bee.last_patch_quality = self.gathered_this_trip
            bee.change_state(ReturningState())
        elif extracted == 0:
            # el parche se quedó sin nada que dar en medio de la recolección
            bee.last_patch_quality = self.gathered_this_trip
            if bee.hive.config.n_insp > 0 and self._starts_inspection(patch):
                bee.begin_inspection(bee.last_patch_index, al_llegar=not self.extracted_any)
                bee.change_state(ReturningState())
            else:
                bee.change_state(SearchingUninformedState())

    def _starts_inspection(self, patch) -> bool:
        """R3: el parche se agotó mientras recolectaba, o la abeja llegó informada a su
        parche (donde ya extrajo recurso) y otra abeja lo vació en el mismo paso."""
        bee = self.bee
        if self.extracted_any:
            return True
        return (patch is bee.target_patch and bee.trip_origin in ("propio", "pizarra")
                and bee.last_patch_index in bee.foraged_patches)


class ReturningState(AbstractBeeState):
    """Vuelo directo de vuelta al nido en línea recta (Bresenham)."""

    def __init__(self):
        super().__init__()
        self.path_home = None

    def get_state_name(self) -> str:
        return "returning"

    def do_thing(self):
        bee = self.bee
        if self.path_home is None:
            x1, y1 = (int(c) for c in bee.position)
            x2, y2 = (int(c) for c in bee.hive.position)
            path = bresenham(x1, y1, x2, y2)
            if path and path[0] == (x1, y1):
                path.pop(0)
            self.path_home = path

        if self.path_home:
            bee.move_bee(self.path_home.pop(0))

        if not self.path_home:
            bee.change_state(RestingState())


class RecruitingState(AbstractBeeState):
    """Nivel I2 (recruitment_enabled=True). La abeja decide si mantiene su último
    parche o busca uno nuevo en la pizarra de reclutamiento de la colmena."""

    def get_state_name(self) -> str:
        return "recruiting"

    def do_thing(self):
        bee = self.bee
        hive = bee.hive

        if bee.inspection_patch is not None:          # R3: solo con n_insp > 0
            hive.withdraw_from_recruitment_board(bee)  # en inspección no anuncia
            _start_inspection_trip(bee)
        elif bee.last_patch_index is not None and bee.keep_patch():
            if bee.should_advertise():
                hive.add_to_recruitment_board(bee.last_patch_index, bee)
            else:
                hive.withdraw_from_recruitment_board(bee)
            _start_informed_trip(bee, bee.last_patch_index, "propio")
        else:
            hive.withdraw_from_recruitment_board(bee)
            board = hive.board_candidates(bee)
            if board:
                # Se lee SIEMPRE que haya al menos una entrada; el parche se elige uniforme
                # sobre las entradas (proporcional al número de anuncios por parche).
                chosen_index = int(hive.rng.choice(board))
                if hive.recorder is not None:
                    hive.recorder.board_read(bee, chosen_index, len(board))
                _start_informed_trip(bee, chosen_index, "pizarra")
            else:
                bee.trip_origin = "sin_informacion"
                bee.change_state(SearchingUninformedState())


class DecidingState(AbstractBeeState):
    """Nivel I1 (R2): memoria privada sin pizarra. Un paso de decisión en el nido,
    igual que `recruiting` en I2 pero sin leer ni escribir la pizarra, para que el
    ciclo dure lo mismo que en I2."""

    def get_state_name(self) -> str:
        return "deciding"

    def do_thing(self):
        bee = self.bee
        if bee.inspection_patch is not None:          # R3: solo con n_insp > 0
            _start_inspection_trip(bee)
        elif bee.last_patch_index is not None and bee.keep_patch():
            _start_informed_trip(bee, bee.last_patch_index, "propio")
        else:
            bee.trip_origin = "sin_informacion"
            bee.change_state(SearchingUninformedState())


# ---------------------------------------------------------------- decisión (R3, R4)

def _start_informed_trip(bee, patch_index: int, origin: str) -> None:
    """Viaje informado hacia `patch_index`. Con un control de destino (R4) el destino
    se reemplaza, después de la decisión (que consume el generador igual que sin control):
    - aleatorio_parche (C-a): parche uniforme entre los reales; la celda, con R1;
    - aleatorio_distancia (C-b) y _euclidiana (C-b-E): celda de control y vuelo a ella."""
    hive = bee.hive
    ctrl = hive.config.control_destino
    patches = hive.map.flower_patches
    if ctrl == "ninguno":
        bee.target_patch = patches[patch_index]
        bee.trip_origin = origin
        bee.change_state(SearchingInformedState())
    elif ctrl == "aleatorio_parche":
        bee.target_patch = patches[int(hive.rng.integers(len(patches)))]
        bee.trip_origin = "control"
        bee.change_state(SearchingInformedState())
    else:
        bee.target_patch = None
        bee.control_cell = control_cell(hive)
        bee.trip_origin = "control"
        bee.change_state(ControlFlightState())


def _start_inspection_trip(bee) -> None:
    bee.target_patch = bee.hive.map.flower_patches[bee.inspection_patch]
    bee.trip_origin = "inspeccion"
    bee.change_state(InspectingState())


def control_cell(hive):
    """Celda de destino de C-b / C-b-E.

    Se sortea una celda uniforme entre todas las celdas de los parches (la distribución
    de destinos de R1 con parche uniforme; con geometría simétrica, la de cualquier
    parche) y se toma su distancia: de Chebyshev d (C-b) o euclidiana r (C-b-E). Luego
    θ ~ U[0, 2π) y u = (cos θ, sin θ):
    - C-b:   celda = round(d·u/‖u‖∞): una coordenada es ±d exacta y la otra |·| ≤ d, así
             que la distancia de Chebyshev es exactamente d;
    - C-b-E: celda = round(r·u)."""
    cells = hive.map.all_cells
    x, y = cells[int(hive.rng.integers(len(cells)))]
    theta = hive.rng.uniform(0.0, 2.0 * np.pi)
    u = np.array([np.cos(theta), np.sin(theta)])
    if hive.config.control_destino == "aleatorio_distancia":
        d = max(abs(x), abs(y))
        v = d * u / np.abs(u).max()
    else:
        v = np.hypot(x, y) * u
    return tuple(int(c) for c in np.rint(v))


class InspectingState(SearchingInformedState):
    """R3: vuelo en línea recta al parche en inspección, con la misma regla de
    celda que un viaje informado (R1 con `disperso`). Solo se detiene en su parche. Al
    llegar: si se reactivó, `foraging`; si sigue agotado, `returning`, sumando 1 al
    contador, o borrando la memoria si el contador ya vale n_insp. Así hay exactamente
    n_insp viajes de inspección antes de olvidar el parche."""

    def get_state_name(self) -> str:
        return "inspecting"

    def _check_state_transition(self):
        bee = self.bee
        hive = bee.hive
        patch = hive.map.get_flower_patch_in_position(bee.position)
        if patch is not None and patch is bee.target_patch and self._patch_allowed():
            if not patch.is_depleted():
                bee.end_inspection(reactivado=True)
                bee.change_state(ForagingState())
                return
            if hive.recorder is not None:
                hive.recorder.depleted_encounter(bee, bee.inspection_patch)
            if bee.inspection_count < hive.config.n_insp:
                bee.inspection_count += 1
            else:
                bee.end_inspection(reactivado=False)
            bee.change_state(ReturningState())
            return
        if bee.remaining_search_steps() <= 0:
            bee.change_state(ReturningState())


class ControlFlightState(SearchingInformedState):
    """C-b / C-b-E: vuelo en línea recta a la celda de control. Se registra como
    `searching informed` (para que las series de estados sean comparables con R1) y no
    se detiene en los parches que cruza."""

    def _plan_path(self):
        bee = self.bee
        x1, y1 = (int(c) for c in bee.position)
        self.target = bee.control_cell
        bee.target_cell = self.target
        if bee.hive.recorder is not None:
            bee.hive.recorder.target(bee, -1, self.target)
        path = bresenham(x1, y1, self.target[0], self.target[1])
        if path and path[0] == (x1, y1):
            path.pop(0)
        self.path_to_target = path

    def do_thing(self):
        if self.path_to_target is None:
            self._plan_path()
        if self.path_to_target:
            self.bee.move_bee(self.path_to_target.pop(0))
        self._check_state_transition()

    def _check_state_transition(self):
        bee = self.bee
        if tuple(int(c) for c in bee.position) == self.target:
            bee.change_state(ControlHandlingState())
        elif bee.remaining_search_steps() <= 0:
            bee.change_state(ReturningState())


class ControlHandlingState(AbstractBeeState):
    """C-b / C-b-E: manipulación ficticia con la misma duración que la del
    modo, sin tocar ningún recurso real. Reproduce ForagingState con una fuente
    ficticia infinita: instant = 1 paso para la deuda y 1 para la carga; incremental =
    1 unidad por paso (d + 15 pasos). La carga ficticia marca el reposo ficticio."""

    def get_state_name(self) -> str:
        return "control_handling"

    def do_thing(self):
        bee = self.bee
        if bee.hive.config.foraging_mode == "instant":
            if bee.resources_used > 0:
                bee.replenish_resources(bee.resources_used)
            else:
                bee.add_to_gathered_resources(bee.max_resources - bee.gathered_resources)
        elif bee.resources_used > 0:
            bee.replenish_resources(1.0)
        else:
            bee.add_to_gathered_resources(1.0)
        bee.control_ficticio = True
        rec = bee.hive.recorder
        if rec is not None:
            rec.control_step(bee)
        if bee.is_at_maximum_gathered_resources():
            bee.last_patch_quality = bee.gathered_resources
            bee.change_state(ReturningState())
