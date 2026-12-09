"""
fig3_datos.py — datos de la figura 3 del artículo 1 (paneles a y b), sobre la producción v2.1
(`model-v2.1`, etiqueta `produccion-v2.1`). No simula: lee las posiciones completas de
`data/raw/<dataset>/` (solo lectura).

Réplicas: todas las de R∞ de la matriz base, N = 1000, ambos modos (`Rinf-I0`, `Rinf-I1`, `Rinf-I2`, `C-a`, `C-b`,
`C-b-E`; 145 réplicas). Antes de calcular, cada réplica se **verifica contra la caché de producción**:
se vuelve a ejecutar `por_replica.analizar` con las opciones de producción (`run_analysis.opciones`)
y se compara con `outputs/<dataset>/analisis/por_replica/` (claves: `meseta`, `dos_var`, `R4`,
`T_medio`; `D_frac`, `Phi_frac`, `R1_frac`, medianas y `T_colonia` de las ventanas; D′_i, Φ_i y R₁,i
por abeja). Si una clave no coincide exactamente, la réplica no se usa.

Definiciones (fijadas en el plan aprobado por el autor, 2026-10-05):

- **Ventanas estacionarias:** las de producción (t₀ cada W/2 desde 0) contenidas en [20 000, 50 000):
  W = 600 (instant, 98 ventanas) y 3000 (incremental, 18 ventanas).
- **Semivariograma por abeja:** γ_i(Δ) = δ_i²(Δ)/2 con `msd_lag.tamsd` (el estimador de D′), vectorial
  sobre r y radial sobre ρ = |r| (nido en el origen). Grilla común por modo Δ = 0..L, L = máx sobre
  escenarios de ⌈4·T̄⌉, acotado a W/4: 147 (instant) y 325 (incremental).
- **Normalizadores por abeja y ventana:** ⟨|r_i|²⟩ con las W posiciones (también las del nido) y
  Var_i(ρ) (ddof = 0). Normalizador 0 → NaN (la abeja no cuenta en esa ventana).
- **Resumen por réplica:** en cada ventana, media, mediana, q25 y q75 entre abejas de γ_i/⟨|r_i|²⟩ y de
  γ_i^rad/Var_i(ρ); después, promedio sobre las ventanas (la convención de `resumen_ventanas`).
- **Curvas individuales:** 10 abejas por réplica (`elegir_abejas`, semilla fija); γ_i y γ_i^rad sin
  normalizar, sus normalizadores y T_i, promediados sobre las ventanas.
- **Períodos:** T̄ de la ventana larga (`T_medio` de la caché), T̄ de la colonia por ventana y T_i por
  ventana (`por_replica._periods_in`, los de D′).
- **Puente con D′:** `fidelity_index` sobre los mismos δ² (recortados al lag máximo de producción;
  `tamsd` no depende del lag máximo) debe dar el `W{W}_D` de la caché bit a bit (float32).
- **Mapas de ocupación** en [20 000, 50 000) (la ventana de R₄), fuera del nido (ρ > 2 euclidiana,
  la regla de R_k): de la colonia (`Rinf-I1`, `C-a`, `C-b`, `C-b-E`), sumados sobre réplicas; individuales,
  3 abejas de la réplica 0 de `Rinf-I1` y de `C-a`. R₄ recalculado desde el mapa frente a la caché.

Caché por réplica en `<salida>/cache/` (la marca de réplica terminada es `<clave>.json`, escrito al
final); con la caché completa, las tablas finales en `<salida>/`: `variogramas_resumen.parquet`,
`variogramas_individuales.parquet`, `periodos.csv`, `ocupacion_colonia.parquet`,
`ocupacion_colonia_meta.csv`, `ocupacion_individual.parquet`, `r4_por_replica.csv`,
`verificacion.csv`, `verificacion_resumen.csv` y `log.txt`.

Uso:  python studies/fig3_datos.py --workers 4 [--solo <clave> ...] [--salida <carpeta>]
      (se reanuda solo: las réplicas con marca se saltan; relanzar el mismo comando)
"""

import argparse
import json
import sys
import time
import traceback
from multiprocessing import get_context

# procesos con "spawn" en todas las plataformas: el método con que se produjeron los resultados (macOS) y sin el
# riesgo de bloqueo de "fork" en un proceso con varios hilos (Linux)
Pool = get_context("spawn").Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis import por_replica as pr  # noqa: E402
from analysis.fidelity import fidelity_index, required_max_lag  # noqa: E402
from analysis.msd_lag import tamsd  # noqa: E402
from analysis.spatial_v2 import angular_moments_map, occupancy_map  # noqa: E402

T_EST, T_FIN = 20_000, 50_000
GRUPOS = {"instant": "instant_N1000", "incremental": "incremental_N1000"}
MODOS = ("instant", "incremental")
ESCENARIOS = ("Rinf-I0", "Rinf-I1", "Rinf-I2", "C-a", "C-b", "C-b-E")
MAPAS = ("Rinf-I1", "C-a", "C-b", "C-b-E")
MAPAS_IND = ("Rinf-I1", "C-a")              # réplica 0
L_LAG = {"instant": 147, "incremental": 325}
SEMILLA = 2026_10_05
N_CURVAS, N_MAPA_IND = 10, 3
RHO_MIN = 2.0
ESTADISTICOS = ("media", "mediana", "q25", "q75")
# claves de la verificación que deben coincidir exactamente (ventanas: todas las de la réplica)
CLAVES_VENT = ("D_frac", "Phi_frac", "R1_frac", "D_mediana", "Phi_mediana", "R1_mediana", "T_colonia")
CLAVES_LARG = ("meseta", "dos_var", "R4", "T_medio")
ARREGLOS = ("D", "Phi", "R1", "Dn", "Phin", "R1n", "t0")


def clave(t):
    return f"{t['grupo']}__{t['escenario']}__r{t['replica']}"


def tareas(dataset):
    man = json.loads((paths.dataset_dir(dataset) / f"plan_{dataset}.json").read_text())["tareas"]
    return [t for t in man if t["grupo"] == GRUPOS.get(t["modo"]) and t["escenario"] in ESCENARIOS]


# ------------------------------------------------------------------------------- cálculo (con pruebas)

def elegir_abejas(N, n, modo, esc, rep, uso=0):
    """n abejas distintas de N, fijas por (modo, escenario, réplica, uso); uso 0 = curvas, 1 = mapas."""
    rng = np.random.default_rng(np.random.SeedSequence([SEMILLA, uso, MODOS.index(modo), ESCENARIOS.index(esc), rep]))
    return np.sort(rng.choice(N, n, replace=False))


def variogramas_ventana(X, t0, W, L, ml=0):
    """Semivariogramas por abeja en [t0, t0 + W): γ (L+1, N) vectorial y γ^rad radial, ⟨|r_i|²⟩ y
    Var_i(ρ) (N,), y δ² vectorial hasta máx(L, ml) (para el puente con D′)."""
    d2 = tamsd(X, max(L, ml), t0=t0, window=W, per_bee=True)
    d2r = tamsd(X, L, t0=t0, window=W, per_bee=True, radial=True)
    x = np.asarray(X[t0:t0 + W], np.float64)
    rho = np.linalg.norm(x, axis=-1)
    return {"g": d2[:L + 1] / 2, "gr": d2r / 2, "r2": (rho ** 2).mean(axis=0), "var_rho": rho.var(axis=0), "d2": d2}


def normalizar(g, nrm):
    """g (L+1, N) / nrm (N,); NaN donde nrm no es positivo."""
    nrm = np.asarray(nrm, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(nrm > 0, g / np.where(nrm > 0, nrm, 1.0), np.nan)


def resumen_entre_abejas(Y):
    """(4, L+1): media, mediana, q25 y q75 entre abejas (columnas de Y), sin NaN."""
    Y = np.asarray(Y, float)
    ok = np.isfinite(Y).any(axis=0)
    Y = Y[:, ok]
    if Y.shape[1] == 0:
        return np.full((4, Y.shape[0]), np.nan)
    q = np.quantile(Y, [0.5, 0.25, 0.75], axis=1)        # sin NaN: ok excluye abejas sin normalizador
    return np.vstack([Y.mean(axis=1), q])


def mapa_fuera(X, t0, t1, bees=None, half=None, rho_min=RHO_MIN):
    """Conteos abeja·paso por celda en [t0, t1) con ρ > rho_min (euclidiana, nido en el origen):
    DataFrame (x, y, count) y el mapa completo {counts, origin} (con el nido) para R_k."""
    Xs = X if bees is None else X[:, bees]
    if half is None:
        half = int(np.abs(Xs[t0:t1]).max())
    N = Xs.shape[1]
    cnt = sum(occupancy_map(Xs[:, b], t0, t1, half=half)["counts"] for b in pr._bloques(N))
    occ = {"counts": cnt, "origin": -half}
    ij = np.argwhere(cnt > 0)
    xy = ij - half
    fuera = np.hypot(xy[:, 0], xy[:, 1]) > rho_min
    df = pd.DataFrame({"x": xy[fuera, 0], "y": xy[fuera, 1], "count": cnt[ij[fuera, 0], ij[fuera, 1]].astype(np.int64)})
    return df, occ


def dif(a, b):
    """Máx |a − b| con los NaN en las mismas posiciones (∞ si no coinciden la forma o los NaN)."""
    try:
        a, b = np.asarray(a, float), np.asarray(b, float)
    except (TypeError, ValueError):
        return 0.0 if np.array_equal(np.asarray(a, object), np.asarray(b, object)) else np.inf
    if a.shape != b.shape:
        return np.inf
    na, nb = np.isnan(a), np.isnan(b)
    if (na != nb).any():
        return np.inf
    return float(np.max(np.abs(a[~na] - b[~na]), initial=0.0))


# ------------------------------------------------------------------------------- por réplica

def verificar(t, raw, cache_pr):
    """Reejecuta `por_replica.analizar` con las opciones de producción y compara con la caché."""
    from run_analysis import opciones
    key = clave(t)
    win, lg, res, trans = pr.analizar(raw / t["ruta"], opciones("prod_v2.1", t, {}), t["k"], t["replica"],
                                      t["escenario"], t["modo"])
    cw = pd.read_parquet(cache_pr / f"{key}_ventanas.parquet")
    cl = pd.read_parquet(cache_pr / f"{key}_largas.parquet")
    ct = pd.read_parquet(cache_pr / f"{key}_transicion.parquet")
    cz = np.load(cache_pr / f"{key}.npz")
    out = {"key": key}
    for c in CLAVES_VENT:
        out[f"dif_{c}"] = dif(win[c], cw[c]) if c in cw and c in win else np.nan
    for c in CLAVES_LARG:
        out[f"dif_{c}"] = dif(lg[c], cl[c]) if c in cl and c in lg else np.nan
    W = int(t["W"])
    for n in ARREGLOS:
        out[f"dif_W_{n}"] = dif(res[f"W{W}_{n}"], cz[f"W{W}_{n}"])
    otras = []
    for nombre, a, b in (("ventanas", win, cw), ("largas", lg, cl), ("transicion", trans, ct)):
        for c in sorted(set(a.columns) & set(b.columns)):
            if dif(a[c].to_numpy(), b[c].to_numpy()) != 0:
                otras.append(f"{nombre}.{c}")
    otras += [f"npz.{n}" for n in sorted(set(res) & set(cz.files)) if dif(res[n], cz[n]) != 0]
    out["otras_no_exactas"] = " ".join(otras)
    claves = [v for k_, v in out.items() if k_.startswith("dif_")]
    out["exacta"] = bool(all(v == 0 or np.isnan(v) for v in claves))
    # promedios de producción sobre las ventanas estacionarias (los de metricas_por_replica.csv)
    est = cw[(cw.W == W) & (cw.t0 >= T_EST) & (cw.t0 + cw.W <= T_FIN)]
    for c in ("D_frac", "Phi_frac", "R1_frac"):
        out[f"prod_{c}"] = float(est[c].mean()) if c in est else np.nan
    for c in ("meseta", "dos_var", "R4", "T_medio"):
        out[f"prod_{c}"] = float(cl[c].iloc[0])
    return out


def calcular(t, raw, cache_pr):
    """Variogramas, períodos, puente con D′ y mapas de una réplica verificada."""
    key, modo, esc, rep = clave(t), t["modo"], t["escenario"], t["replica"]
    W, L = int(t["W"]), L_LAG[modo]
    if L > W // 4:
        raise ValueError(f"L = {L} supera W/4 = {W // 4}")
    m = pr.cargar(raw / t["ruta"])
    X, trips = m["X"], m["trips"]
    N = X.shape[1]
    P = pr._periods(trips)
    cz = np.load(cache_pr / f"{key}.npz")
    t0s = cz[f"W{W}_t0"]
    sel = np.flatnonzero((t0s >= T_EST) & (t0s + W <= T_FIN))
    idx = elegir_abejas(N, N_CURVAS, modo, esc, rep)
    acc = {"vec": np.zeros((4, L + 1)), "rad": np.zeros((4, L + 1))}
    ind = {"g": np.zeros((L + 1, N_CURVAS)), "gr": np.zeros((L + 1, N_CURVAS)), "r2": np.zeros(N_CURVAS),
           "var_rho": np.zeros(N_CURVAS)}
    Ti_sum, Ti_n = np.zeros(N_CURVAS), np.zeros(N_CURVAS)
    per = {"T_colonia": 0.0, "T_i_mediana": 0.0, "T_i_q25": 0.0, "T_i_q75": 0.0}
    validas = {"vec": 0.0, "rad": 0.0}
    puente = 0.0
    for j in sel:
        t0 = int(t0s[j])
        Tc, Tb, _, _ = pr._periods_in(P, t0, t0 + W, N)
        ml = min(W - 1, required_max_lag(np.r_[Tc, Tb]))
        v = variogramas_ventana(X, t0, W, L, ml)
        D = fidelity_index(v["d2"][:ml + 1], Tb).astype(np.float32)
        puente = max(puente, dif(D, cz[f"W{W}_D"][j]))
        for tipo, g, nrm in (("vec", v["g"], v["r2"]), ("rad", v["gr"], v["var_rho"])):
            acc[tipo] += resumen_entre_abejas(normalizar(g, nrm))
            validas[tipo] += float(np.sum(nrm > 0))
        for n in ind:
            ind[n] += v[n][..., idx]
        ok = np.isfinite(Tb[idx])
        Ti_sum[ok] += Tb[idx][ok]
        Ti_n += ok
        per["T_colonia"] += Tc
        for n, q in zip(("T_i_mediana", "T_i_q25", "T_i_q75"), np.nanquantile(Tb, [0.5, 0.25, 0.75])):
            per[n] += q
    nv = len(sel)
    arr = {f"{tipo}_{s}": acc[tipo][i] / nv for tipo in acc for i, s in enumerate(ESTADISTICOS)}
    arr.update({f"ind_{n}": a / nv for n, a in ind.items()})
    arr["ind_bee"] = idx
    with np.errstate(invalid="ignore", divide="ignore"):
        arr["ind_T_i"] = np.where(Ti_n > 0, Ti_sum / np.maximum(Ti_n, 1), np.nan)
    arr["ind_n_T_i"] = Ti_n
    info = {"n_ventanas": nv, "t0_primera": int(t0s[sel[0]]), "t0_ultima": int(t0s[sel[-1]]), "W": W, "L": L,
            "abejas_validas_vec": validas["vec"] / nv, "abejas_validas_rad": validas["rad"] / nv,
            "dif_puente_D": puente, **{k_: v_ / nv for k_, v_ in per.items()}}
    mapas = {}
    if esc in MAPAS:
        half = int(np.abs(X[T_EST:T_FIN]).max())                  # la de `largas`: R₄ idéntico
        df, occ = mapa_fuera(X, T_EST, T_FIN, half=half)
        info["R4_mapa"] = float(angular_moments_map(occ)["R"][3])
        info["abeja_pasos_fuera"] = int(df["count"].sum())
        info["abeja_pasos_total"] = int(occ["counts"].sum())
        mapas["mapa"] = df
        if esc in MAPAS_IND and rep == 0:
            b = elegir_abejas(N, N_MAPA_IND, modo, esc, rep, uso=1)
            mapas["mapa_ind"] = pd.concat([mapa_fuera(X, T_EST, T_FIN, bees=[i])[0].assign(bee=int(i)) for i in b],
                                          ignore_index=True)
    return arr, info, mapas


def procesar(job):
    """Verifica y calcula una réplica; escribe la caché (marca `<clave>.json` al final)."""
    t, raw, cache_pr, cache = job
    key = clave(t)
    t0 = time.time()
    try:
        ver = verificar(t, raw, cache_pr)
        ver["t_verificacion_s"] = time.time() - t0
        meta = {"key": key, "modo": t["modo"], "esc": t["escenario"], "rep": t["replica"], "seed": t["seed"],
                "k": t["k"], "ruta": t["ruta"], "verificacion": ver}
        if not ver["exacta"]:
            (cache / f"{key}.fallo.json").write_text(json.dumps(meta, indent=1, default=float))
            return key, "no_coincide", time.time() - t0
        arr, info, mapas = calcular(t, raw, cache_pr)
        if info["dif_puente_D"] != 0:
            meta["calculo"] = info
            (cache / f"{key}.fallo.json").write_text(json.dumps(meta, indent=1, default=float))
            return key, "puente_D", time.time() - t0
        np.savez_compressed(cache / f"{key}.npz", **arr)
        for n, df in mapas.items():
            df.to_parquet(cache / f"{key}_{n}.parquet")
        meta["calculo"] = info
        meta["t_total_s"] = time.time() - t0
        (cache / f"{key}.fallo.json").unlink(missing_ok=True)
        (cache / f"{key}.error.txt").unlink(missing_ok=True)
        (cache / f"{key}.tmp.json").write_text(json.dumps(meta, indent=1, default=float))
        (cache / f"{key}.tmp.json").rename(cache / f"{key}.json")
        return key, "ok", time.time() - t0
    except Exception:
        (cache / f"{key}.error.txt").write_text(traceback.format_exc())
        return key, "error", time.time() - t0


# ------------------------------------------------------------------------------- tablas finales

def agregar(tasks, cache, out, dataset):
    """Tablas finales con las réplicas de `tasks` que tienen marca en la caché."""
    metas = [json.loads((cache / f"{clave(t)}.json").read_text()) for t in tasks if (cache / f"{clave(t)}.json").exists()]
    res, ind, per, ver, mapa, mind = [], [], [], [], [], []
    for m in metas:
        key, modo, esc, rep = m["key"], m["modo"], m["esc"], m["rep"]
        base = {"modo": modo, "esc": esc, "rep": rep, "seed": m["seed"]}
        z = np.load(cache / f"{key}.npz")
        c = m["calculo"]
        L = c["L"]
        for tipo, nombre in (("vec", "vectorial"), ("rad", "radial")):
            res.append(pd.DataFrame({**base, "tipo": nombre, "lag": np.arange(L + 1),
                                     **{s: z[f"{tipo}_{s}"] for s in ESTADISTICOS},
                                     "n_ventanas": c["n_ventanas"], "abejas_validas": c[f"abejas_validas_{tipo}"]}))
        for j, b in enumerate(z["ind_bee"]):
            ind.append(pd.DataFrame({**base, "bee": int(b), "lag": np.arange(L + 1), "gamma": z["ind_g"][:, j],
                                     "gamma_rad": z["ind_gr"][:, j], "r2_media": z["ind_r2"][j],
                                     "var_rho": z["ind_var_rho"][j], "T_i": z["ind_T_i"][j],
                                     "n_ventanas_T_i": int(z["ind_n_T_i"][j])}))
        v = m["verificacion"]
        per.append({**base, "W": c["W"], "L": L, "n_ventanas": c["n_ventanas"], "t0_primera": c["t0_primera"],
                    "t0_ultima": c["t0_ultima"], "T_medio": v["prod_T_medio"], "cuatro_T_medio": 4 * v["prod_T_medio"],
                    "T_colonia_ventanas": c["T_colonia"], "T_i_mediana": c["T_i_mediana"], "T_i_q25": c["T_i_q25"],
                    "T_i_q75": c["T_i_q75"]})
        ver.append({**base, "k": m["k"], **{k_: v_ for k_, v_ in v.items() if k_ != "key"},
                    "dif_puente_D": c["dif_puente_D"], "R4_mapa": c.get("R4_mapa", np.nan),
                    "t_total_s": m["t_total_s"]})
        if esc in MAPAS:
            mapa.append(pd.read_parquet(cache / f"{key}_mapa.parquet").assign(modo=modo, esc=esc, rep=rep))
            f = cache / f"{key}_mapa_ind.parquet"
            if f.exists():
                mind.append(pd.read_parquet(f).assign(modo=modo, esc=esc, rep=rep))
    if not metas:
        return None
    pd.concat(res, ignore_index=True).to_parquet(out / "variogramas_resumen.parquet")
    pd.concat(ind, ignore_index=True).to_parquet(out / "variogramas_individuales.parquet")
    per = pd.DataFrame(per)
    per.to_csv(out / "periodos.csv", index=False)
    ver = pd.DataFrame(ver)
    ver.to_csv(out / "verificacion.csv", index=False)
    dcols = [c for c in ver.columns if c.startswith("dif_") and c != "dif_puente_D"]
    ver.assign(dif_claves_max=ver[dcols].max(axis=1), dif_R4_mapa=(ver.R4_mapa - ver.prod_R4).abs(),
               otras=ver.otras_no_exactas.fillna("").str.len() > 0) \
        .groupby(["modo", "esc"], as_index=False) \
        .agg(n_replicas=("rep", "size"), semilla_min=("seed", "min"), semilla_max=("seed", "max"),
             exactas=("exacta", "sum"), dif_claves_max=("dif_claves_max", "max"),
             replicas_con_otras_no_exactas=("otras", "sum"), dif_puente_D_max=("dif_puente_D", "max"),
             dif_R4_mapa_max=("dif_R4_mapa", "max"), t_verificacion_medio_s=("t_verificacion_s", "mean"),
             t_total_medio_s=("t_total_s", "mean")) \
        .to_csv(out / "verificacion_resumen.csv", index=False)
    meta_mapa = pd.DataFrame([{"modo": m["modo"], "esc": m["esc"], "rep": m["rep"],
                               "abeja_pasos_fuera": m["calculo"]["abeja_pasos_fuera"],
                               "abeja_pasos_total": m["calculo"]["abeja_pasos_total"]}
                              for m in metas if m["esc"] in MAPAS])
    if mapa:
        col = pd.concat(mapa, ignore_index=True).groupby(["modo", "esc", "x", "y"], as_index=False)["count"].sum()
        col.to_parquet(out / "ocupacion_colonia.parquet")
        meta_mapa.groupby(["modo", "esc"], as_index=False).agg(
            n_replicas=("rep", "size"), abeja_pasos_fuera=("abeja_pasos_fuera", "sum"),
            abeja_pasos_total=("abeja_pasos_total", "sum")).to_csv(out / "ocupacion_colonia_meta.csv", index=False)
    if mind:
        pd.concat(mind, ignore_index=True)[["modo", "esc", "rep", "bee", "x", "y", "count"]] \
            .to_parquet(out / "ocupacion_individual.parquet")
    met = pd.read_csv(paths.output_dir(dataset, "agregacion") / "metricas_por_replica.csv")
    r4 = met[(met.N == 1000) & met.esc.isin(MAPAS) & met.grupo.isin(GRUPOS.values())][["modo", "esc", "rep", "seed", "R4"]]
    r4 = r4.merge(ver[["modo", "esc", "rep", "R4_mapa"]], on=["modo", "esc", "rep"], how="left")
    r4["dif"] = (r4.R4_mapa - r4.R4).abs()
    r4.to_csv(out / "r4_por_replica.csv", index=False)
    return ver, per, r4


def resumen_log(ver, per, r4, n_tareas):
    dcols = [c for c in ver.columns if c.startswith("dif_")]
    g = ver.groupby(["modo", "esc"])
    lin = [f"Réplicas con marca: {len(ver)}/{n_tareas}; verificación exacta en {int(ver.exacta.sum())}; "
           f"máx |dif| sobre todas las claves = {ver[dcols].max().max():.3g}; "
           f"columnas no exactas fuera de las claves: {sorted(set(' '.join(ver.otras_no_exactas.fillna('')).split())) or 'ninguna'}",
           "", "Réplicas por escenario y tiempo medio (s):",
           g.agg(n=("rep", "size"), t_medio_s=("t_total_s", "mean")).round(1).to_string(), "",
           "Períodos (media sobre réplicas):",
           per.groupby(["modo", "esc"])[["T_medio", "T_colonia_ventanas", "T_i_mediana", "n_ventanas", "L"]].mean()
           .round(3).to_string(), "",
           "R₄ por réplica (producción frente al mapa):",
           r4.groupby(["modo", "esc"]).agg(n=("rep", "size"), R4=("R4", "mean"), R4_sd=("R4", "std"),
                                           dif_max=("dif", "max")).to_string()]
    return lin


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Datos de la figura 3 (variogramas y mapas de ocupación).")
    ap.add_argument("--dataset", default="prod_v2.1")
    ap.add_argument("--workers", type=int, default=4, help="procesos (≈ 4.5 GiB cada uno)")
    ap.add_argument("--solo", nargs="*", default=None, help="solo esas claves (<grupo>__<escenario>__rN)")
    ap.add_argument("--salida", default=None, help="carpeta de salida (por defecto outputs/<dataset>/agregacion/fig3)")
    a = ap.parse_args(argv)
    raw = paths.dataset_dir(a.dataset)
    cache_pr = paths.output_dir(a.dataset, "analisis") / "por_replica"
    out = Path(a.salida) if a.salida else paths.output_dir(a.dataset, "agregacion/fig3")
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    tasks = tareas(a.dataset)
    if a.solo:
        tasks = [t for t in tasks if clave(t) in set(a.solo)]
        if len(tasks) != len(set(a.solo)):
            raise SystemExit(f"ABORTADO: claves desconocidas en --solo")
    hechas = [t for t in tasks if (cache / f"{clave(t)}.json").exists()]
    todo = [t for t in tasks if t not in hechas]
    todo.sort(key=lambda t: (MODOS.index(t["modo"]), ESCENARIOS.index(t["escenario"]), t["replica"]))
    log = out / "log.txt"

    def emit(fh, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        fh.write(line + "\n")
        fh.flush()

    fallos = 0
    t_ini = time.time()
    with open(log, "a") as fh:
        emit(fh, f"fig3, dataset {a.dataset}: {len(tasks)} réplicas; ya hechas {len(hechas)}; por hacer {len(todo)} "
                 f"con {a.workers} proceso(s)")
        if todo:
            jobs = [(t, raw, cache_pr, cache) for t in todo]
            with Pool(a.workers, maxtasksperchild=1) as pool:
                for i, (key, st, dt) in enumerate(pool.imap_unordered(procesar, jobs), 1):
                    fallos += st != "ok"
                    el = time.time() - t_ini
                    emit(fh, f"{i}/{len(jobs)} {st.upper()} {key} {dt:.0f} s | transcurrido {el / 3600:.2f} h, "
                             f"resta ≈ {el / i * (len(jobs) - i) / 3600:.2f} h")
        r = agregar(tasks, cache, out, a.dataset)
        if r is not None:
            for line in resumen_log(*r, len(tasks)):
                fh.write(line + "\n")
            print("\n".join(resumen_log(*r, len(tasks))))
        n_ok = len(r[0]) if r is not None else 0
        if fallos or n_ok < len(tasks):
            emit(fh, f"FIG3 INCOMPLETA: {n_ok}/{len(tasks)} réplicas; {fallos} con fallo en esta corrida "
                     f"(ver *.error.txt y *.fallo.json en {cache}); relanzar el mismo comando")
            return 1
        emit(fh, f"FIG3 COMPLETA: {n_ok}/{len(tasks)} réplicas verificadas y calculadas en "
                 f"{(time.time() - t_ini) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
