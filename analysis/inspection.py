"""
inspection.py — viajes y episodios de inspección (R3; diseño de inspección).

La frontera de inspección se mide en **viajes de inspección reales**: un viaje de
inspección no incluye manipulación, así que es más corto que uno de recolección.

- `inspection_trips(ciclos, eventos)`: viajes que salen en `inspecting`, con su duración
  (salida → llegada al nido), su ciclo (salida → salida siguiente de la misma abeja) y
  el paso de llegada al parche: el evento `parche_vacio` del viaje o, si lo encontró
  reactivado, `t_forage` (con destino disperso es salida + distancia de Chebyshev).
  Con las reglas del código (instant): viaje = 2d, ciclo = 2d + 3 (reposición 1, decisión
  1, paso de decisión: 1), frente a 2d + 2 y 2d + 6 de un viaje de recolección.
- `inspection_episodes(eventos, ciclos)`: un episodio va de `inspeccion_inicio` a
  `inspeccion_fin` de una abeja. Columnas: bee, patch, t_inicio, al_llegar, t_agot (último
  `agotamiento` del parche en o antes de t_inicio), t_fin, reactivado (1/0, −1 si queda
  abierto), n_viajes y `llegadas` (lista de Δ_k = llegada de la k-ésima inspección − t_agot).
- `k_equivalente(K, ciclo_medio)`: K expresado en ciclos de inspección.
- `frontier(episodes, K, n_insp)`: predicción de P(reactivado) para un episodio: el parche
  vacío desde t_agot tiene recurso otra vez desde el paso t_agot + K + 1 (MODEL_SPEC §6),
  así que la k-ésima inspección lo encuentra reactivado si Δ_k ≥ K + 1. Se estima con la
  distribución empírica de Δ_{n_insp} de episodios que llegaron a n_insp viajes.
"""

import numpy as np
import pandas as pd


_BIG = np.int64(1) << 40          # clave (abeja, paso) = abeja·2⁴⁰ + paso (T ≪ 2⁴⁰)


def _key(bee, t):
    return np.asarray(bee, np.int64) * _BIG + np.asarray(t, np.int64)


def inspection_trips(ciclos, eventos) -> pd.DataFrame:
    """Viajes que salen en `inspecting`, con `cycle` (salida → salida siguiente de la abeja) y
    `t_llegada_parche`: t_forage − 1 si lo encontró reactivado; si no, el primer `parche_vacio`
    de la abeja en (salida, llegada] (sin llegada: hasta el final); −1 si no hay. Vectorizada
    (2026-10-02); idéntica a la versión por viaje (tests/analysis/reference_inspection.py)."""
    c = pd.DataFrame(ciclos).sort_values(["bee", "start"]).copy()
    c["cycle"] = c.groupby("bee").start.shift(-1) - c.start
    t = c[c.start_state == "inspecting"].copy()
    ev = pd.DataFrame(eventos)
    em = ev[ev.kind == "parche_vacio"]
    em = em.sort_values(["bee", "t", "seq"] if "seq" in em else ["bee", "t"], kind="stable")
    ek = _key(em.bee.to_numpy(), em.t.to_numpy())
    eb, et = em.bee.to_numpy(np.int64), em.t.to_numpy(np.int64)
    b, s = t.bee.to_numpy(np.int64), t.start.to_numpy(np.int64)
    e, tf = t.end.to_numpy(np.int64), t.t_forage.to_numpy(np.int64)
    hi = np.where(e >= 0, e, np.iinfo(np.int64).max)
    i = np.searchsorted(ek, _key(b, s), side="right")          # primer evento con t > salida
    ok = i < ek.size
    ic = np.minimum(i, max(ek.size - 1, 0))
    ok &= (eb[ic] == b) & (et[ic] <= hi) if ek.size else np.zeros_like(ok)
    arrival = np.where(ok, et[ic] if ek.size else -1, -1)
    arrival = np.where(tf >= 0, tf - 1, arrival)               # entra en foraging en el paso de llegada
    t["t_llegada_parche"] = arrival.astype(np.int64)
    return t.reset_index(drop=True)


def inspection_episodes(eventos, ciclos) -> pd.DataFrame:
    """Vectorizada (2026-10-02); idéntica a la versión por episodio
    (tests/analysis/reference_inspection.py)."""
    ev = pd.DataFrame(eventos).sort_values("seq")
    trips = inspection_trips(ciclos, eventos)
    ini = ev[ev.kind == "inspeccion_inicio"]
    cols = ["bee", "patch", "t_inicio", "al_llegar", "t_agot", "t_fin", "reactivado", "n_viajes", "llegadas"]
    if not len(ini):
        return pd.DataFrame(columns=cols)
    b0 = ini.bee.to_numpy(np.int64)
    p0 = ini.patch.to_numpy(np.int64)
    t0 = ini.t.to_numpy(np.int64)
    # último `agotamiento` del parche con t ≤ t_inicio
    t_agot = np.full(len(ini), -1, np.int64)
    ag = ev[ev.kind == "agotamiento"]
    for p in np.unique(p0):
        ta = ag[ag.patch == p].t.to_numpy(np.int64)              # en orden de seq (= orden de t)
        m = p0 == p
        j = np.searchsorted(ta, t0[m], side="right") - 1
        t_agot[m] = np.where(j >= 0, ta[np.maximum(j, 0)] if ta.size else -1, -1)
    # primer `inspeccion_fin` de la abeja con t ≥ t_inicio (en orden de seq)
    en = ev[ev.kind == "inspeccion_fin"]
    en = en.assign(_o=np.arange(len(en))).sort_values(["bee", "t", "_o"], kind="stable")
    ek = _key(en.bee.to_numpy(), en.t.to_numpy())
    i = np.searchsorted(ek, _key(b0, t0), side="left")
    ic = np.minimum(i, max(ek.size - 1, 0))
    okf = (i < ek.size) & (en.bee.to_numpy(np.int64)[ic] == b0) if ek.size else np.zeros(len(ini), bool)
    t_fin = np.where(okf, en.t.to_numpy(np.int64)[ic] if ek.size else -1, -1)
    react = np.where(okf, en.extra.to_numpy(np.int64)[ic] if ek.size else -1, -1)
    # viajes de inspección de la abeja con salida en (t_inicio, t_fin] y llegada al parche ≤ t_fin
    tk = _key(trips.bee.to_numpy(), trips.start.to_numpy())
    arr = trips.t_llegada_parche.to_numpy(np.int64)
    lo = np.searchsorted(tk, _key(b0, t0), side="right")
    up = np.where(t_fin >= 0, t_fin, _BIG - 1)
    hi = np.searchsorted(tk, _key(b0, up), side="right")
    lim = np.where(t_fin >= 0, t_fin, np.iinfo(np.int64).max)
    lleg, nv = [], np.zeros(len(ini), np.int64)
    for k in range(len(ini)):
        a = arr[lo[k]:hi[k]]
        a = a[(a >= 0) & (a <= lim[k])]
        nv[k] = a.size
        lleg.append(list((a - t_agot[k]).astype(int)))
    return pd.DataFrame({"bee": b0.astype(int), "patch": p0.astype(int), "t_inicio": t0.astype(int),
                         "al_llegar": ini.extra.to_numpy().astype(int), "t_agot": t_agot.astype(int),
                         "t_fin": t_fin.astype(int), "reactivado": react.astype(int), "n_viajes": nv.astype(int),
                         "llegadas": lleg})[cols]


def k_equivalente(K, ciclo_medio: float):
    return np.asarray(K, dtype=float) / ciclo_medio


def frontier(episodes: pd.DataFrame, K: int, n_insp: int) -> float:
    """P(reactivado) predicha: fracción de episodios con Δ_{n_insp} ≥ K + 1, entre los
    que llegaron a n_insp viajes (se usa con corridas de K grande, donde casi ningún
    episodio se reactiva antes)."""
    d = [ll[n_insp - 1] for ll in episodes.llegadas if len(ll) >= n_insp]
    if not d:
        return float("nan")
    return float(np.mean(np.asarray(d) >= K + 1))


# --- agregación del diseño de inspección (producción v2.1, tanda 2) -------------------------------

def recuperacion(episodes: pd.DataFrame, t0: int, t1: int) -> dict:
    """Recuperación por inspección en una corrida, con los episodios cerrados (reactivado ≥ 0)
    que empiezan en [t0, t1). Principal (`H4-P`): fracción de episodios que terminan en
    reactivación (la abeja encuentra el parche reactivado en una inspección y vuelve a recolectar
    sin explorar; = P(reactivado) de la etapa D y el 0.689 de la predicción). Sensibilidad: media
    sobre los agotamientos (parche, t_agot) de la fracción de sus episodios reactivados, y fracción
    de agotamientos con al menos un episodio reactivado."""
    e = episodes[(episodes.t_inicio >= t0) & (episodes.t_inicio < t1) & (episodes.reactivado >= 0)]
    if not len(e):
        return {"n_episodios": 0, "frac_recuperacion": np.nan, "frac_recuperacion_por_agot": np.nan,
                "frac_agot_alguna": np.nan, "n_agot_con_episodios": 0}
    g = e.groupby(["patch", "t_agot"]).reactivado
    return {"n_episodios": int(len(e)), "frac_recuperacion": float(e.reactivado.mean()),
            "frac_recuperacion_por_agot": float(g.mean().mean()), "frac_agot_alguna": float((g.max() > 0).mean()),
            "n_agot_con_episodios": int(g.ngroups), "viajes_por_episodio": float(e.n_viajes.mean()),
            "delta1_media": float(np.mean([ll[0] for ll in e.llegadas if len(ll)])) if e.n_viajes.gt(0).any() else np.nan}


def ciclos_inspeccion(ciclos, eventos, t0: int, t1: int, trips_insp=None) -> dict:
    """Ciclo de inspección: ciclo (salida → salida siguiente) de los viajes de inspección sin manipulación
    (`inspeccion_fallida`) frente al de los viajes de recolección informados (`recolecta`), con
    salida en [t0, t1). Acortamiento = 1 − ciclo_insp/ciclo_recol (etapa D: 2d + 3 frente a 2d + 6
    en instant, ≈ 11 %)."""
    c = pd.DataFrame(ciclos).sort_values(["bee", "start"])
    c["cycle"] = c.groupby("bee").start.shift(-1) - c.start
    c = c[(c.start >= t0) & (c.start < t1)].dropna(subset=["cycle"])
    rec = c[(c.start_state == "searching informed") & (c.result == "recolecta")]
    ins = c[(c.start_state == "inspecting") & (c.result == "inspeccion_fallida")]
    out = {"ciclo_recol": float(rec.cycle.mean()), "n_recol": int(len(rec)),
           "ciclo_insp": float(ins.cycle.mean()) if len(ins) else np.nan, "n_insp_viajes": int(len(ins)),
           "d_insp": float(ins.target_cheb.mean()) if len(ins) and "target_cheb" in ins else np.nan,
           "d_recol": float(rec.target_cheb.mean()) if "target_cheb" in rec else np.nan}
    if len(ins) and "target_cheb" in ins:
        out["frac_ciclo_insp_2d3"] = float(np.mean(ins.cycle == 2 * ins.target_cheb + 3))
    out["acortamiento"] = 1 - out["ciclo_insp"] / out["ciclo_recol"] if len(ins) else np.nan
    return out


def ciclos_por_indice(ciclos, episodes: pd.DataFrame, t0: int, t1: int, k_max: int = 16) -> np.ndarray:
    """Ciclo de inspección, forma transitoria: ciclo medio del k-ésimo viaje (k = 1..k_max) de la abeja después
    del inicio de su episodio de inspección (episodios cerrados que empiezan en [t0, t1)). NaN si
    no hay viajes con ese k."""
    c = pd.DataFrame(ciclos).sort_values(["bee", "start"])
    c["cycle"] = c.groupby("bee").start.shift(-1) - c.start
    key = c.bee.to_numpy(np.int64) * _BIG + c.start.to_numpy(np.int64)
    bee = c.bee.to_numpy(np.int64)
    cyc = c.cycle.to_numpy(float)
    e = episodes[(episodes.t_inicio >= t0) & (episodes.t_inicio < t1) & (episodes.reactivado >= 0)]
    i0 = np.searchsorted(key, _key(e.bee.to_numpy(), e.t_inicio.to_numpy()), side="right")
    s = np.zeros(k_max)
    n = np.zeros(k_max)
    for k in range(k_max):
        i = i0 + k
        ok = i < len(key)
        i = i[ok]
        ok2 = (bee[i] == e.bee.to_numpy(np.int64)[ok]) & np.isfinite(cyc[i])
        s[k] += cyc[i][ok2].sum()
        n[k] += ok2.sum()
    with np.errstate(invalid="ignore"):
        return s / n


def n_estrella(K, delta1: float, ciclo_insp: float) -> float:
    """Inspecciones hasta la reactivación: n* = 1 + (K + 1 − Δ₁)/ciclo de inspección."""
    return 1 + (np.asarray(K, float) + 1 - delta1) / ciclo_insp
