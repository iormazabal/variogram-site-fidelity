"""
events.py — lectura del registro de eventos y de ciclos (model/recorder.py).

- `board_at_seq` / `board_at`: composición de la pizarra reconstruida desde los eventos
  `publicacion`, `descarte` (FIFO, pizarra legacy) y `baja` (pizarra vigente: sale la
  entrada de esa abeja), aplicados en el orden de ejecución (`seq`).
- `independent_discoveries`: descubrimientos independientes = viajes que salen sin
  información (`searching uninformed`) y llegan a forrajear, con su tiempo y su parche.
- `discovery_events`, `recruitment_events`: descubrimientos y reclutamientos desde el
  registro de eventos, con el tratamiento de los viajes de pizarra que terminan en un
  descubrimiento propio como parámetro (`tras_fallido`):
    "independiente" (por defecto; decisión del autor 1a, 2026-09-29): el descubrimiento
        cuenta como independiente y el `reclutamiento` de ese viaje no cuenta;
    "reclutamiento" (sensibilidad): el viaje cuenta como reclutamiento y su
        descubrimiento no cuenta como independiente.
- `board_length`: largo de la pizarra al final de cada paso.
"""

TRAS_FALLIDO = ("independiente", "reclutamiento")

from typing import List

import numpy as np
import pandas as pd


def _board_ops(events) -> pd.DataFrame:
    ev = pd.DataFrame(events)
    ops = ev[ev.kind.isin(["publicacion", "descarte", "baja"]) & (ev.seq >= 0)]
    return ops.sort_values("seq")


def board_at_seq(events, seq: int) -> List[int]:
    """Pizarra inmediatamente antes del evento número `seq` (parches, en orden)."""
    board: List[tuple] = []          # (dueña, parche); dueña = −1 con pizarra legacy
    ops = _board_ops(events).loc[lambda d: d.seq < seq, ["kind", "bee", "patch"]]
    for kind, bee, patch in ops.itertuples(index=False):
        if kind == "publicacion":
            board.append((int(bee), int(patch)))
        elif kind == "descarte":
            dropped = board.pop(0)[1]
            if dropped != int(patch):
                raise ValueError(f"registro inconsistente: se descartó {patch} pero la más antigua era {dropped}")
        else:
            k = next((j for j, e in enumerate(board) if e[0] == int(bee)), None)
            if k is None or board[k][1] != int(patch):
                raise ValueError(f"registro inconsistente: baja de la abeja {bee} sin su entrada {patch}")
            board.pop(k)
    return [p for _, p in board]


def board_at(events, t: int) -> List[int]:
    """Pizarra al terminar el paso t (después de actuar todas las abejas y de publicar)."""
    ev = pd.DataFrame(events)
    later = ev[(ev.seq >= 0) & (ev.t > t)]
    cut = int(later.seq.min()) if len(later) else int(ev.seq.max()) + 1 if len(ev) else 0
    return board_at_seq(events, cut)


def independent_discoveries(ciclos) -> pd.DataFrame:
    """Viajes que salen sin información y forrajean: abeja, viaje, salida, primer paso
    de foraging (`t_forage`), parche y resultado del viaje, ordenados por tiempo."""
    c = pd.DataFrame(ciclos)
    d = c[(c.start_state == "searching uninformed") & (c.t_forage >= 0)]
    return d[["bee", "trip", "start", "t_forage", "forage_patch", "forage_x", "forage_y", "result"]] \
        .sort_values(["t_forage", "bee"]).reset_index(drop=True)


def _failed_pairs(ev: pd.DataFrame) -> pd.DataFrame:
    return ev[ev.kind == "reclutamiento_fallido"]


def discovery_events(eventos, tras_fallido: str = "independiente",
                     incluir_agotados: bool = True) -> pd.DataFrame:
    """Eventos `descubrimiento` (t, bee, patch, agotado, tras_fallido), en orden de `seq`.
    `tras_fallido` marca los que cierran un viaje de pizarra (evento `reclutamiento_fallido`
    inmediatamente después, misma abeja y parche). Con tras_fallido="reclutamiento" se
    excluyen. Con incluir_agotados=False se excluyen los de parches agotados (extra = 1;
    solo ocurren con presupuesto `legacy`)."""
    if tras_fallido not in TRAS_FALLIDO:
        raise ValueError(f"tras_fallido debe ser uno de {TRAS_FALLIDO}")
    ev = pd.DataFrame(eventos)
    d = ev[ev.kind == "descubrimiento"].copy()
    fail = _failed_pairs(ev)
    d["tras_fallido"] = d.seq.isin(fail.seq - 1)
    d["agotado"] = d.extra == 1
    if tras_fallido == "reclutamiento":
        d = d[~d.tras_fallido]
    if not incluir_agotados:
        d = d[~d.agotado]
    return d.sort_values("seq")[["seq", "t", "bee", "patch", "agotado", "tras_fallido"]].reset_index(drop=True)


def recruitment_events(eventos, tras_fallido: str = "independiente") -> pd.DataFrame:
    """Eventos `reclutamiento` (salida de un viaje de pizarra a un parche nuevo para la
    abeja). Con tras_fallido="independiente" se excluyen los viajes que terminaron en un
    descubrimiento propio (emparejados por abeja y paso de salida con
    `reclutamiento_fallido`)."""
    if tras_fallido not in TRAS_FALLIDO:
        raise ValueError(f"tras_fallido debe ser uno de {TRAS_FALLIDO}")
    ev = pd.DataFrame(eventos)
    r = ev[ev.kind == "reclutamiento"].copy()
    fail = _failed_pairs(ev)
    r["fallido"] = pd.MultiIndex.from_arrays([r.bee, r.t]).isin(
        pd.MultiIndex.from_arrays([fail.bee, fail.extra]))
    if tras_fallido == "independiente":
        r = r[~r.fallido]
    return r.sort_values("seq")[["seq", "t", "bee", "patch", "fallido"]].reset_index(drop=True)


def board_length(eventos, t_max: int) -> np.ndarray:
    """Largo de la pizarra (entradas vigentes) al final de cada paso t = 0..t_max:
    publicaciones − descartes − bajas acumulados; con doble búfer, las publicaciones y
    bajas del paso t ocurren al final de t."""
    ev = pd.DataFrame(eventos)
    ev = ev[ev.seq >= 0]
    n = np.zeros(t_max + 2, dtype=np.int64)
    np.add.at(n, np.clip(ev.t[ev.kind == "publicacion"].to_numpy(int), 0, t_max + 1), 1)
    np.add.at(n, np.clip(ev.t[ev.kind.isin(["descarte", "baja"])].to_numpy(int), 0, t_max + 1), -1)
    return np.cumsum(n)[: t_max + 1]


def discovery_rates(eventos, fieles_por_paso, t0: int, t1: int,
                    tras_fallido: str = "independiente", incluir_agotados: bool = True) -> dict:
    """ŝ y ρ̂ en la ventana de pasos [t0, t1):
    ŝ = descubrimientos independientes por paso (`discovery_events`);
    ρ̂ = reclutamientos por paso y por abeja fiel = `recruitment_events` /
        Σ_t fieles_por_paso[t] (abejas con viaje actual de origen propio).
    `tras_fallido` e `incluir_agotados`: ver `discovery_events` y `recruitment_events`."""
    d = discovery_events(eventos, tras_fallido, incluir_agotados)
    r = recruitment_events(eventos, tras_fallido)
    n_s = int(((d.t >= t0) & (d.t < t1)).sum())
    n_r = int(((r.t >= t0) & (r.t < t1)).sum())
    exposure = float(np.sum(np.asarray(fieles_por_paso)[t0:t1]))
    return {"s_hat": n_s / (t1 - t0), "rho_hat": n_r / exposure if exposure > 0 else float("nan"),
            "n_descubrimientos": n_s, "n_reclutamientos": n_r, "abeja_pasos_fieles": exposure}
