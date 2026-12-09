"""
hive.py

La colmena: crea a las abejas, guarda la configuración y el generador de números
aleatorios (rng) que TODAS las abejas comparten (así una sola semilla determina
toda la réplica), avanza la simulación paso a paso, y gestiona los recursos propios
y la pizarra de reclutamiento.

Se eliminó del código original: `day_length` / `is_day_completed()` (reloj global de
"día", reemplazado por reactivación individual por parche, ver flower_patch.py),
`update_number_of_bees()` (crecimiento de colonia que nunca se implementó, siempre
agregaba 0 abejas nuevas), y los métodos set_verbose_on/off (no se usaban en ningún
run real).

Orden de actualización:
- legacy: las abejas actúan en orden fijo de índice y una escritura en la pizarra es
  visible de inmediato para las abejas que actúan después en el mismo paso.
- aleatorio: permutación `rng.permutation(N)` en cada paso y pizarra con doble búfer:
  lo escrito en el paso t va a `_board_pending` y se publica al terminar el paso,
  así que solo se puede leer desde t+1. Solo este modo consume el generador.

Pizarra:
- legacy: lista FIFO de largo N sin otras bajas (`recruitment_board`).
- vigente: a lo sumo una entrada por abeja (`_board_vigente`, dict abeja → parche en
  orden de publicación). En cada decisión en el nido la abeja **renueva** su entrada
  (si conserva el parche y `should_advertise`) o la **retira**. Una renovación saca la
  entrada anterior y agrega la nueva al final. Altas y bajas siguen el mismo búfer que
  el orden de actualización: inmediatas con `legacy`, publicadas al final del paso con
  `aleatorio`. La lectura excluye la entrada propia de la lectora (con doble búfer
  sigue publicada hasta el final del paso aunque la abeja acabe de retirarla).
"""

from typing import Dict, List

import numpy as np

from model.bee import Bee
from model.config import SimulationConfig
from model.map import Map
from model.states import SearchingUninformedState


class Hive:
    def __init__(self, config: SimulationConfig, map_: Map, rng: np.random.Generator,
                 recorder=None) -> None:
        self.config = config
        self.map = map_
        self.rng = rng

        self.position = np.array(config.hive_position, dtype=int)
        self.resources = config.hive_initial_resources
        self.time = 0

        self.recruitment_board: List[int] = []
        self.max_board_size = config.n_bees
        self._board_pending: List = []        # solo con orden_actualizacion = "aleatorio"
        self._board_vigente: Dict[int, int] = {}   # solo con pizarra = "vigente"
        self.entregado_total = 0.0             # recurso descargado en el nido, acumulado (no afecta la dinámica)
        self.recorder = recorder               # registro (None = sin registro)
        if recorder is not None:
            recorder.attach(self)               # antes de crear las abejas: viaje inicial en t=0

        self.bees: List[Bee] = [self._make_bee(i) for i in range(config.n_bees)]

        # desfase fijo del reposo por abeja (σ_B = 0 no consume el generador)
        if config.sigma_B > 0:
            z = self.rng.standard_normal(config.n_bees)
            offsets = np.maximum(0, config.desfase_o0 + np.rint(config.sigma_B * z).astype(int))
            for bee, o in zip(self.bees, offsets):
                bee.rest_offset = int(o)
        elif config.desfase_o0 > 0:
            for bee in self.bees:
                bee.rest_offset = int(config.desfase_o0)

    def _make_bee(self, bee_id: int) -> Bee:
        return Bee(bee_id, SearchingUninformedState(), self.position.copy(), self)

    def do_step(self) -> None:
        self.time += 1
        self.map.tick(self.time)
        if self.config.orden_actualizacion == "aleatorio":
            for i in self.rng.permutation(len(self.bees)):
                self.bees[i].do_bee_thing()
            self._publish_board()
        else:
            for bee in self.bees:
                bee.do_bee_thing()

    def add_to_gathered_resources(self, amount: float) -> None:
        self.resources += amount
        self.entregado_total += amount          # solo observa (registro: entregado_acumulado)

    def get_resources(self, amount: float) -> float:
        """Entrega hasta `amount` recursos propios de la colmena a una abeja."""
        granted = min(amount, self.resources)
        self.resources -= granted
        return granted

    def add_to_recruitment_board(self, patch_index: int, bee=None) -> None:
        if self.recorder is not None:
            self.recorder.board_write(bee, patch_index)
        if self.config.pizarra == "vigente":
            self._board_op(("alta", bee.bee_id, patch_index))
            return
        if self.config.orden_actualizacion == "aleatorio":
            self._board_pending.append(patch_index)   # visible desde el paso siguiente
            return
        self._append_to_board(patch_index)

    def withdraw_from_recruitment_board(self, bee) -> None:
        """pizarra = "vigente": la abeja retira su entrada (si la tiene) en su decisión.
        Con pizarra legacy no hace nada."""
        if self.config.pizarra == "vigente":
            self._board_op(("baja", bee.bee_id, -1))

    def _board_op(self, op) -> None:
        if self.config.orden_actualizacion == "aleatorio":
            self._board_pending.append(op)
        else:
            self._apply_vigente(op)

    def _apply_vigente(self, op) -> None:
        kind, bee_id, patch_index = op
        old = self._board_vigente.pop(bee_id, None)
        if old is not None and self.recorder is not None:
            self.recorder.board_withdraw(bee_id, old)
        if kind == "alta":
            self._board_vigente[bee_id] = patch_index
            if self.recorder is not None:
                self.recorder.board_publish(patch_index, bee_id)

    def board_candidates(self, bee) -> List[int]:
        """Parches entre los que elige una lectora (uniforme sobre las entradas).
        legacy: la lista FIFO misma; vigente: las entradas publicadas, sin la propia."""
        if self.config.pizarra == "vigente":
            return [p for b, p in self._board_vigente.items() if b != bee.bee_id]
        return self.recruitment_board

    def board_contents(self) -> List[int]:
        """Parches anunciados en la pizarra publicada (para pruebas y registro)."""
        if self.config.pizarra == "vigente":
            return list(self._board_vigente.values())
        return list(self.recruitment_board)

    def _append_to_board(self, patch_index: int) -> None:
        self.recruitment_board.append(patch_index)
        if self.recorder is not None:
            self.recorder.board_publish(patch_index)
        if len(self.recruitment_board) > self.max_board_size:
            dropped = self.recruitment_board.pop(0)
            if self.recorder is not None:
                self.recorder.board_drop(dropped)

    def _publish_board(self) -> None:
        """Doble búfer: publica, en orden de escritura, lo escrito durante el paso."""
        for item in self._board_pending:
            if self.config.pizarra == "vigente":
                self._apply_vigente(item)
            else:
                self._append_to_board(item)
        self._board_pending.clear()

    def get_bees_positions(self) -> np.ndarray:
        return np.array([bee.position for bee in self.bees])

    def get_bees_states(self) -> List[str]:
        return [bee.state.get_state_name() for bee in self.bees]
