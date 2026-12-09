"""
transitorio.py — análisis transitorio de Rf (recursos finitos sin reactivación), desde t = 0 hasta
el agotamiento total. En Rf los cuatro parches se
agotan en t ≈ 2 300–7 300, antes de la ventana estacionaria [20 000, 50 000): las métricas
estacionarias (D′, Φ, R₁ y las medidas por ciclo de la ventana) no existen. La lectura principal de
Rf es por bloques de viajes y por fase de agotamiento.

Definiciones (fijadas antes de mirar los resultados de Rf; las mismas que en la producción):
- **viajes con parche**: `forage_patch` ≥ 0 y carga > 0 (como `cycles.patch_persistence`);
- **pares consecutivos**: viajes con parche consecutivos de la misma abeja, en orden de salida; un
  par pertenece al bloque o a la fase en que **sale su segundo viaje**;
- **q** = fracción de pares al mismo parche; **λ_P** = Re Λ = media de cos(φ_{k+1} − φ_k) con φ el
  ángulo del centro del parche (como `cycles.directional_eigenvalue`, sin celda real);
- **fracción informada** = fracción de los viajes que salen en `searching informed` (todos los
  viajes, con o sin parche, como `por_replica.bloques_transicion`);
- **agotamiento**: evento `agotamiento` de cada parche (en Rf, uno por parche); t_(1) ≤ … ≤ t_(4)
  ordenados; **agotamiento total** = t_(4); fases [0, t_(1)), [t_(1), t_(2)), [t_(2), t_(3)),
  [t_(3), t_(4));
- **cascada**: orden del agotamiento frente al orden del primer descubrimiento de cada parche;
  separación t_(4) − t_(1) y huecos entre agotamientos sucesivos;
- **recolectado**: `entregado_acumulado` (recurso descargado en el nido) en t_(1) y en t_(4), su
  fracción del stock total (4 × recursos por parche; lo extraído es mayor porque la abeja paga en el
  parche la deuda del viaje de ida).

- `agotamientos(ev, n_parches)`: tiempos por parche, orden y primer descubrimiento;
- `pares_consecutivos(trips, centros)`: tabla de pares (salida del segundo viaje, mismo parche, cos);
- `bloques_viajes(trips, centros, B, t_fin)`: medidas por bloques de B viajes que salen en [0, t_fin);
- `por_fase(trips, centros, cortes)`: las mismas medidas en cada intervalo entre cortes;
- `resumen_rf(trips, ev, memoria, entregado, centros, N, stock_parche, B)`: todo junto, por réplica.
"""

import numpy as np
import pandas as pd


def agotamientos(ev, n_parches=4) -> dict:
    ev = pd.DataFrame(ev)
    ag = ev[ev.kind == "agotamiento"].sort_values("seq" if "seq" in ev else "t")
    t_ag = np.full(n_parches, np.nan)
    n_ag = np.zeros(n_parches, int)
    for p in range(n_parches):
        tp = ag[ag.patch == p].t.to_numpy()
        n_ag[p] = tp.size
        if tp.size:
            t_ag[p] = float(tp[0])
    ds = ev[ev.kind == "descubrimiento"]
    t_desc = np.array([float(ds[ds.patch == p].t.min()) if (ds.patch == p).any() else np.nan
                       for p in range(n_parches)])
    orden = np.argsort(np.where(np.isfinite(t_ag), t_ag, np.inf), kind="stable")
    return {"t_agot": t_ag, "n_agot": n_ag, "orden": orden, "t_desc": t_desc,
            "todos": bool(np.isfinite(t_ag).all())}


def _con_parche(trips):
    c = pd.DataFrame(trips)
    c = c[c.forage_patch >= 0]
    if "load" in c:
        c = c[c.load > 0]
    return c.sort_values(["bee", "start"], kind="stable")


def pares_consecutivos(trips, centros) -> pd.DataFrame:
    c = _con_parche(trips)
    b, p, s = c.bee.to_numpy(), c.forage_patch.to_numpy(int), c.start.to_numpy()
    mismo = b[1:] == b[:-1]
    cen = np.asarray(centros, float)
    phi = np.arctan2(cen[:, 1], cen[:, 0])
    a, d = p[:-1][mismo], p[1:][mismo]
    return pd.DataFrame({"t": s[1:][mismo], "igual": a == d, "cos": np.cos(phi[d] - phi[a])})


def _medidas(viajes, pares) -> dict:
    n = len(viajes)
    return {"n_viajes": n, "n_pares": int(len(pares)),
            "frac_informados": float((viajes.start_state == "searching informed").mean()) if n else np.nan,
            "frac_con_parche": float(((viajes.forage_patch >= 0) & (viajes.load > 0)).mean()) if n else np.nan,
            "q_mismo_parche": float(pares.igual.mean()) if len(pares) else np.nan,
            "lambda_P": float(pares.cos.mean()) if len(pares) else np.nan}


def bloques_viajes(trips, centros, B, t_fin) -> pd.DataFrame:
    """Viajes que salen en [0, t_fin), ordenados por salida, en bloques de B (el último bloque
    incompleto se descarta, como en `por_replica.bloques_transicion`)."""
    t = pd.DataFrame(trips)
    t = t[t.start < t_fin].sort_values("start", kind="stable").reset_index(drop=True)
    pr = pares_consecutivos(trips, centros)
    pr = pr[pr.t < t_fin].sort_values("t", kind="stable")
    rows = []
    for k in range(len(t) // B):
        g = t.iloc[k * B:(k + 1) * B]
        lo, hi = int(g.start.min()), int(g.start.max())
        prb = pr[(pr.t >= lo) & (pr.t <= hi)]
        rows.append({"B": B, "bloque": k, "t_ini": lo, "t_fin": hi, "t_centro": float(g.start.median()),
                     **_medidas(g, prb)})
    return pd.DataFrame(rows)


def por_fase(trips, centros, cortes) -> pd.DataFrame:
    t = pd.DataFrame(trips)
    pr = pares_consecutivos(trips, centros)
    rows = []
    for j in range(len(cortes) - 1):
        a, b = cortes[j], cortes[j + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            rows.append({"fase": j, "t_ini": a, "t_fin": b})
            continue
        rows.append({"fase": j, "t_ini": a, "t_fin": b,
                     **_medidas(t[(t.start >= a) & (t.start < b)], pr[(pr.t >= a) & (pr.t < b)])})
    return pd.DataFrame(rows)


def resumen_rf(trips, ev, memoria, entregado, centros, N, stock_parche, B=250) -> dict:
    """Resumen transitorio de una réplica de Rf: dict con escalares, `bloques` y `fases`."""
    ag = agotamientos(ev, len(centros))
    ts = np.sort(ag["t_agot"])
    t_tot = float(ts[-1]) if ag["todos"] else np.nan
    out = {"todos_agotados": ag["todos"], "n_agot_max_parche": int(ag["n_agot"].max()),
           "t_agot_total": t_tot}
    for i in range(len(ts)):
        out[f"t_agot_{i + 1}"] = float(ts[i])
    for p in range(len(centros)):
        out[f"t_agot_p{p}"] = float(ag["t_agot"][p])
        out[f"t_desc_p{p}"] = float(ag["t_desc"][p])
    gaps = np.diff(ts)
    out.update({"separacion_agot": float(ts[-1] - ts[0]), "hueco_max": float(gaps.max()),
                "hueco_1_2": float(gaps[0]), "frac_separacion": float((ts[-1] - ts[0]) / ts[-1])})
    od = np.argsort(ag["t_desc"], kind="stable")
    out["primero_descubierto_primero_agotado"] = bool(od[0] == ag["orden"][0])
    from scipy.stats import spearmanr
    out["spearman_desc_agot"] = float(spearmanr(ag["t_desc"], ag["t_agot"]).statistic)
    mem = np.asarray(memoria, float)
    out["memoria_max_frac"] = float(mem.max() / N)
    ent = np.asarray(entregado, float)
    stock = float(stock_parche) * len(centros)
    if np.isfinite(t_tot):
        i1, i4 = int(ts[0]), int(t_tot)
        out.update({"entregado_t1": float(ent[i1]), "entregado_total": float(ent[i4]),
                    "frac_stock_entregado": float(ent[i4] / stock)})
    cortes = [0.0, *ts.tolist()]
    fases = por_fase(trips, centros, cortes)
    tot = por_fase(trips, centros, [0.0, t_tot])
    for lab, f in (("transitorio", tot),):
        for m in ("frac_informados", "q_mismo_parche", "lambda_P", "frac_con_parche"):
            out[f"{m}_{lab}"] = float(f[m].iloc[0]) if m in f else np.nan
    for _, r in fases.iterrows():
        for m in ("frac_informados", "q_mismo_parche", "lambda_P"):
            out[f"{m}_fase{int(r.fase)}"] = float(r[m]) if m in r and pd.notna(r[m]) else np.nan
    bl = bloques_viajes(trips, centros, B, t_tot if np.isfinite(t_tot) else np.inf)
    return {**out, "bloques": bl, "fases": fases}


def bloques_viajes_vec(trips, centros, B, t_fin) -> pd.DataFrame:
    """`bloques_viajes` vectorizada (mismas definiciones y mismos valores): los pares de cada
    bloque son los que salen en [t_ini, t_fin] del bloque, contados con sumas acumuladas sobre
    los pares ordenados por t. Para series largas (transitorio con recursos ilimitados)."""
    t = pd.DataFrame(trips)
    t = t[t.start < t_fin].sort_values("start", kind="stable").reset_index(drop=True)
    nb = len(t) // B
    if nb == 0:
        return pd.DataFrame(columns=["B", "bloque", "t_ini", "t_fin", "t_centro", "n_viajes", "n_pares",
                                     "frac_informados", "frac_con_parche", "q_mismo_parche", "lambda_P"])
    t = t.iloc[:nb * B]
    blk = np.repeat(np.arange(nb), B)
    s = t.start.to_numpy()
    g = pd.DataFrame({"b": blk, "s": s, "inf": (t.start_state == "searching informed").to_numpy(),
                      "cp": ((t.forage_patch >= 0) & (t.load > 0)).to_numpy()}).groupby("b")
    lo, hi = g.s.min().to_numpy(), g.s.max().to_numpy()
    pr = pares_consecutivos(trips, centros)
    pr = pr[pr.t < t_fin].sort_values("t", kind="stable")
    pt = pr.t.to_numpy()
    ci = np.r_[0, np.cumsum(pr.igual.to_numpy(float))]
    cc = np.r_[0, np.cumsum(pr.cos.to_numpy(float))]
    a, b = np.searchsorted(pt, lo, "left"), np.searchsorted(pt, hi, "right")
    npar = b - a
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.where(npar > 0, (ci[b] - ci[a]) / npar, np.nan)
        lam = np.where(npar > 0, (cc[b] - cc[a]) / npar, np.nan)
    return pd.DataFrame({"B": B, "bloque": np.arange(nb), "t_ini": lo.astype(int), "t_fin": hi.astype(int),
                         "t_centro": g.s.median().to_numpy(float), "n_viajes": B, "n_pares": npar.astype(int),
                         "frac_informados": g.inf.mean().to_numpy(float), "frac_con_parche": g.cp.mean().to_numpy(float),
                         "q_mismo_parche": q, "lambda_P": lam})
