"""
recorder.py — registro de ciclos y eventos.

El registrador solo **observa**: los estados y la colmena lo llaman en puntos fijos
(ver los ganchos `rec.*` de states.py, bee.py y hive.py). No modifica el estado de la
simulación ni consume números aleatorios, así que activarlo no cambia ninguna
trayectoria (prueba en tests/model/test_registro.py).

**Viajes** (una fila por viaje): empieza cuando la abeja pasa de un estado de nido
(`resting`, `recruiting`, `deciding`) a uno de salida (`searching uninformed`,
`searching informed`), o en t = 0 para el viaje inicial, y termina cuando entra en
`resting` al volver. Columnas:
    bee, trip, start, end, duration, start_state, target_patch, target_x, target_y,
    target_cheb, forage_patch, forage_x, forage_y, t_forage, forage_cheb,
    n_foraging_steps, empty_encounter, load, result, origen_destino, descubrimiento,
    max_cheb, max_r2
`result` ∈ {recolecta, parche_vacio, busqueda_fallida, censurado} y, con las reglas v2.1,
{reactivacion, inspeccion_fallida} para los viajes de inspección (sale en `inspecting`;
reactivacion = encontró el parche con recurso y volvió con carga) y
{recolecta_ficticia} para los de C-b / C-b-E; `load` es la carga al llegar al nido
(ficticia en C-b). Los viajes sin llegada al terminar la corrida quedan `censurado`
con end = −1.
`origen_destino` ∈ {sin_informacion, propio, pizarra, control, inspeccion}: propio =
memoria de haber forrajeado en ese parche; pizarra = destino leído de la pizarra;
control = destino fijado por C-a, C-b o C-b-E; inspeccion = viaje de inspección (R3).
Las abejas en inspección no cuentan en `fieles_por_paso`.
`descubrimiento` ∈ {"", independiente, reclutamiento, independiente_tras_reclutamiento_fallido}:
- independiente = el viaje tuvo un evento `descubrimiento` (búsqueda sin información que
  entra en foraging) y su origen no es pizarra;
- reclutamiento = viaje con origen pizarra a un parche donde la abeja nunca había
  extraído recurso ("haber forrajeado" = haber extraído recurso en ese parche; decisión
  del autor 1b, 2026-09-29);
- independiente_tras_reclutamiento_fallido = viaje con origen pizarra que termina en un
  descubrimiento propio (evento `descubrimiento` en un parche con recurso). **Cuenta como
  independiente**; la etiqueta aparte permite el
  análisis de sensibilidad (analysis/events.py). Un `descubrimiento` en un parche agotado
  (extra = 1, solo posible con presupuesto `legacy`) no cambia la etiqueta de un viaje de
  pizarra.

**Fieles por paso** (`fieles_por_paso`, una entrada por paso): número de abejas cuyo
viaje actual (o el último, si están en el nido) tiene origen `propio`. Con los eventos
`descubrimiento` y `reclutamiento` permite calcular, en cualquier ventana,
ŝ = descubrimientos independientes por paso y ρ̂ = reclutamientos por paso y por
abeja fiel (analysis/events.py, `discovery_rates`).

**Eventos** (una fila por evento, en el orden exacto de ejecución, `seq`):
    seq, t, kind, bee, patch, extra
- `escritura`: una abeja anuncia `patch` (extra = paso desde el que es legible:
  t en legacy, t+1 con doble búfer);
- `publicacion`: la entrada entra en la pizarra (inmediato en legacy; al final del
  paso con doble búfer); con pizarra `vigente`, bee = dueña de la entrada (−1 en legacy);
- `baja` (pizarra `vigente`): sale la entrada de la abeja `bee` (patch = la retirada),
  porque la retiró en su decisión o porque la renueva (baja seguida de publicacion);
- `descarte`: sale la entrada más antigua por FIFO (patch = la descartada);
- `lectura`: una abeja elige `patch` de la pizarra (extra = largo de la pizarra);
- `descubrimiento`: una abeja en `searching uninformed` entra en `foraging` en
  `patch` (extra = 1 si el parche estaba agotado);
- `parche_vacio`: con presupuesto estricto, una abeja encuentra un parche agotado y
  no entra en foraging;
- `reclutamiento`: sale un viaje con origen pizarra hacia un parche donde la abeja
  nunca había extraído recurso (t = salida);
- `reclutamiento_fallido`: un viaje con origen pizarra termina en un descubrimiento propio
  (patch = parche descubierto, extra = paso de salida del viaje; se empareja con el
  `reclutamiento` de la misma abeja y la misma salida, si lo hubo). Uno por viaje;
- `inspeccion_inicio` (R3): la abeja marca `patch` en inspección (extra = 1 si lo
  encontró agotado al llegar; 0 si se agotó mientras recolectaba);
- `inspeccion_fin` (R3): extra = 1 si encontró el parche reactivado; 0 si agotó los
  n_insp viajes y borró la memoria;
- `agotamiento`: la extracción deja el parche en 0 (durante el paso de una abeja);
- `reactivacion`: el tick del paso t recarga el parche (antes de que actúen las abejas).
  Se registran con ganchos en FlowerPatch y no desde patch_resources_history: con
  parches pequeños, un parche puede recargarse y vaciarse en el mismo paso, y el
  historial (muestreado al final del paso) no lo muestra.
**Memoria final** (`memoria_final_parche`, −1 = sin memoria, y `memoria_final_calidad`):
`last_patch_index` y `last_patch_quality` de cada abeja al terminar la corrida.

La pizarra en cualquier instante se reconstruye aplicando `publicacion`, `descarte` y
`baja` en orden de `seq` (analysis/events.py, `board_at`).

**Almacenamiento por columnas**: los viajes cerrados y los
eventos se guardan en una columna compacta por campo (`array` de la biblioteca estándar:
enteros de 4 bytes, reales de 8, cadenas como códigos de 1 byte con su vocabulario), no como
un diccionario o una tupla de Python por fila. Solo los viajes abiertos (a lo sumo uno por
abeja) son diccionarios. `tables()` devuelve las mismas columnas, valores y orden que el
almacenamiento anterior por filas, con los mismos dtypes numéricos y las cadenas como
`object` en lugar de '<U…' (los DataFrames y los Parquet resultantes son idénticos; prueba
`tests/model/test_registro_columnas.py`); no cambia la dinámica ni el generador.
"""

from array import array
from typing import Dict

import numpy as np

DESC_TRAS_FALLIDO = "independiente_tras_reclutamiento_fallido"
TRIP_COLUMNS = ("bee", "trip", "start", "end", "duration", "start_state", "target_patch",
                "target_x", "target_y", "target_cheb", "forage_patch", "forage_x", "forage_y",
                "t_forage", "forage_cheb", "n_foraging_steps", "empty_encounter", "load", "result",
                "origen_destino", "descubrimiento", "max_cheb", "max_r2")
EVENT_COLUMNS = ("seq", "t", "kind", "bee", "patch", "extra")
_TRIP_STR = ("start_state", "result", "origen_destino", "descubrimiento")
_TRIP_FLOAT = ("load",)
_TRIP_BOOL = ("empty_encounter",)
_TRIP_STORED = tuple(c for c in TRIP_COLUMNS if c != "duration")


class _Columns:
    """Columnas compactas de largo creciente: enteros de 4 bytes ('i'; un valor fuera de
    rango lanza OverflowError al agregarlo, nunca se trunca), reales ('d'), booleanos ('b')
    y cadenas (códigos 'B' con vocabulario, a lo sumo 255 valores). `to_numpy` da int64,
    float64 y bool, como `np.asarray` sobre la lista de valores de Python, y las cadenas como
    arreglo `object` de referencias al vocabulario (8 bytes por fila; el registro por filas
    daba '<U…', de 4 bytes por carácter: en un DataFrame y en el Parquet es lo mismo, porque
    pandas guarda las dos como `object`)."""

    def __init__(self, names, strings=(), floats=(), bools=()):
        self.names = tuple(names)
        self.kind = {c: "s" if c in strings else "f" if c in floats else "b" if c in bools else "i"
                     for c in self.names}
        code = {"s": "B", "f": "d", "b": "b", "i": "i"}
        self.data = {c: array(code[self.kind[c]]) for c in self.names}
        self.vocab = {c: {} for c in self.names if self.kind[c] == "s"}
        self.n = 0

    def encode(self, c, value):
        v = self.vocab[c]
        k = v.get(value)
        if k is None:
            if len(v) >= 255:
                raise OverflowError(f"más de 255 valores distintos en la columna {c}")
            k = v[value] = len(v)
        return k

    def to_numpy(self, c, extra=()):
        """Columna completa, más los valores de Python de `extra` al final."""
        kind = self.kind[c]
        if kind == "s":
            codes = np.concatenate([np.frombuffer(self.data[c], np.uint8),
                                    np.array([self.encode(c, x) for x in extra], np.uint8)])
            words = np.empty(len(self.vocab[c]), dtype=object)   # orden de inserción = código
            words[:] = list(self.vocab[c])
            return words[codes]                          # referencias a las mismas cadenas
        dtype = {"f": np.float64, "b": np.bool_, "i": np.int64}[kind]
        raw = {"f": np.float64, "b": np.int8, "i": np.int32}[kind]
        base = np.frombuffer(self.data[c], raw).astype(dtype)
        return np.concatenate([base, np.asarray(list(extra), dtype)]) if len(extra) else base


def _cheb(cell) -> int:
    return int(max(abs(int(cell[0])), abs(int(cell[1]))))


class Recorder:
    def __init__(self, n_bees: int, ciclos: bool = True, eventos: bool = True) -> None:
        self.ciclos = ciclos
        self.eventos = eventos
        self.hive = None
        self._open: Dict[int, dict] = {}
        self._n_trips = np.zeros(n_bees, dtype=np.int64)
        self._trips = _Columns(_TRIP_STORED, _TRIP_STR, _TRIP_FLOAT, _TRIP_BOOL)
        self._events = _Columns(EVENT_COLUMNS, strings=("kind",))
        self._seq = 0
        self._foraged = [set() for _ in range(n_bees)]   # parches con extracción > 0, por abeja
        self._origin = ["sin_informacion"] * n_bees       # origen del viaje actual, por abeja
        self._dep_time = np.zeros(n_bees, dtype=np.int64)  # salida del viaje actual
        self._failed = np.zeros(n_bees, dtype=bool)        # reclutamiento fallido ya registrado
        self.n_fieles = 0                                  # abejas con viaje actual de origen propio

    def attach(self, hive) -> None:
        self.hive = hive
        for i, patch in enumerate(hive.map.flower_patches):
            patch.on_event = lambda kind, _patch, i=i: self._event(kind, -1, i)

    # --- eventos ---
    def _event(self, kind, bee_id, patch, extra=-1):
        if self.eventos:
            d = self._events.data
            d["seq"].append(self._seq)
            d["t"].append(self.hive.time)
            d["kind"].append(self._events.encode("kind", kind))
            d["bee"].append(bee_id)
            d["patch"].append(patch)
            d["extra"].append(extra)
            self._events.n += 1
            self._seq += 1

    def board_write(self, bee, patch):
        visible = self.hive.time + (1 if self.hive.config.orden_actualizacion == "aleatorio" else 0)
        self._event("escritura", -1 if bee is None else bee.bee_id, patch, visible)

    def board_publish(self, patch, bee_id=-1):
        self._event("publicacion", bee_id, patch)

    def board_drop(self, patch):
        self._event("descarte", -1, patch)

    def board_withdraw(self, bee_id, patch):
        self._event("baja", bee_id, patch)

    # --- inspección (R3) y control (R4) ---
    def inspection_start(self, bee, patch_index, al_llegar):
        self._event("inspeccion_inicio", bee.bee_id, patch_index, int(al_llegar))

    def inspection_end(self, bee, patch_index, reactivado):
        self._event("inspeccion_fin", bee.bee_id, patch_index, int(reactivado))

    def control_step(self, bee):
        trip = self._open.get(bee.bee_id)
        if trip is None:
            return
        if trip["t_forage"] < 0:
            cell = bee.position
            trip.update(forage_x=int(cell[0]), forage_y=int(cell[1]), t_forage=self.hive.time,
                        forage_cheb=_cheb(cell))
        trip["n_foraging_steps"] += 1

    def board_read(self, bee, patch, board_len):
        self._event("lectura", bee.bee_id, patch, board_len)

    def discovery(self, bee, patch_index):
        depleted = int(self.hive.map.flower_patches[patch_index].is_depleted())
        i = bee.bee_id
        self._event("descubrimiento", i, patch_index, depleted)
        from_board = self._origin[i] == "pizarra"
        if from_board and not depleted and not self._failed[i]:
            self._failed[i] = True
            self._event("reclutamiento_fallido", i, patch_index, int(self._dep_time[i]))
        trip = self._open.get(i)
        if trip is None:
            return
        if from_board:
            if not depleted:
                trip["descubrimiento"] = DESC_TRAS_FALLIDO
        elif not trip["descubrimiento"]:
            trip["descubrimiento"] = "independiente"

    def depleted_encounter(self, bee, patch_index):
        self._event("parche_vacio", bee.bee_id, patch_index)
        if self.ciclos and bee.bee_id in self._open:
            self._open[bee.bee_id]["empty_encounter"] = True

    # --- viajes ---
    def departure(self, bee, state_name):
        i = bee.bee_id
        origin = bee.trip_origin
        self.n_fieles += (origin == "propio") - (self._origin[i] == "propio")
        self._origin[i] = origin
        self._dep_time[i] = self.hive.time
        self._failed[i] = False
        new_patch = -1
        if origin == "pizarra" and bee.target_patch is not None:
            target = self.hive.map.get_patch_index(bee.target_patch)
            if target not in self._foraged[i]:
                new_patch = target
                self._event("reclutamiento", i, target)
        if not self.ciclos:
            return
        self._open[i] = {
            "bee": i, "trip": int(self._n_trips[i]), "start": self.hive.time, "end": -1,
            "start_state": state_name, "target_patch": -1, "target_x": 0, "target_y": 0,
            "target_cheb": -1, "forage_patch": -1, "forage_x": 0, "forage_y": 0, "t_forage": -1,
            "forage_cheb": -1, "n_foraging_steps": 0, "empty_encounter": False, "load": 0.0,
            "result": "censurado", "origen_destino": origin,
            "descubrimiento": "reclutamiento" if new_patch >= 0 else "",
            "max_cheb": 0, "max_r2": 0,
        }
        self._n_trips[i] += 1

    def move(self, bee):
        trip = self._open.get(bee.bee_id)
        if trip is None:
            return
        dx, dy = (int(a) - int(b) for a, b in zip(bee.position, self.hive.position))
        c, r2 = max(abs(dx), abs(dy)), dx * dx + dy * dy
        if c > trip["max_cheb"]:
            trip["max_cheb"] = c
        if r2 > trip["max_r2"]:
            trip["max_r2"] = r2

    def target(self, bee, patch_index, cell):
        trip = self._open.get(bee.bee_id)
        if trip is not None and trip["target_patch"] < 0:
            trip.update(target_patch=patch_index, target_x=int(cell[0]), target_y=int(cell[1]),
                        target_cheb=_cheb(cell))

    def foraging_step(self, bee, patch_index, extracted):
        if extracted > 0:
            self._foraged[bee.bee_id].add(patch_index)
        trip = self._open.get(bee.bee_id)
        if trip is None:
            return
        if trip["t_forage"] < 0:
            cell = bee.position
            trip.update(forage_patch=patch_index, forage_x=int(cell[0]), forage_y=int(cell[1]),
                        t_forage=self.hive.time, forage_cheb=_cheb(cell))
        trip["n_foraging_steps"] += 1
        if extracted == 0:
            trip["empty_encounter"] = True

    def arrival(self, bee):
        trip = self._open.pop(bee.bee_id, None)
        if trip is None:
            return
        trip["end"] = self.hive.time
        trip["load"] = float(bee.gathered_resources)
        if bee.control_ficticio:
            trip["result"] = "recolecta_ficticia"
        elif trip["origen_destino"] == "inspeccion":
            trip["result"] = "reactivacion" if trip["load"] > 0 else "inspeccion_fallida"
        elif trip["load"] > 0:
            trip["result"] = "recolecta"
        elif trip["empty_encounter"]:
            trip["result"] = "parche_vacio"
        else:
            trip["result"] = "busqueda_fallida"
        t = self._trips
        for c in _TRIP_STORED:
            v = trip[c]
            t.data[c].append(t.encode(c, v) if t.kind[c] == "s" else v)
        t.n += 1

    # --- salida ---
    def tables(self) -> dict:
        """Columnas como arreglos de numpy (simulation.py las guarda en Parquet). Viajes
        cerrados más los abiertos (censurados), ordenados por (start, bee)."""
        out = {}
        if self.ciclos:
            opened = list(self._open.values())
            if self._trips.n + len(opened) == 0:                 # como np.asarray([])
                cols = {c: np.asarray([]) for c in _TRIP_STORED}
            else:
                cols = {c: self._trips.to_numpy(c, [r[c] for r in opened]) for c in _TRIP_STORED}
            order = np.lexsort((cols["bee"], cols["start"])) if len(cols["start"]) else slice(None)
            cols = {c: v[order] for c, v in cols.items()}
            start, end = np.array(cols["start"], np.int64), np.array(cols["end"], np.int64)
            cols["duration"] = np.where(end >= 0, end - start, -1)
            out["ciclos"] = {c: np.asarray(cols[c]) for c in TRIP_COLUMNS}
        # memoria de cada abeja al terminar la corrida
        bees = self.hive.bees
        out["memoria_final_parche"] = np.array(
            [-1 if b.last_patch_index is None else b.last_patch_index for b in bees], dtype=np.int16)
        out["memoria_final_calidad"] = np.array([b.last_patch_quality for b in bees], dtype=float)
        if self.eventos:
            if self._events.n == 0:
                out["eventos"] = {c: np.asarray([]) for c in EVENT_COLUMNS}
            else:
                out["eventos"] = {c: self._events.to_numpy(c) for c in EVENT_COLUMNS}
        return out
