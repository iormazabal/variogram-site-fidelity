"""
fig1_datos.py — fragmentos de trayectorias de producción v2.1 para el esquema del modelo (figura 1 del
artículo 1; pedido de la sesión de manuscrito, plan aprobado el 2026-10-10). Sin simulación nueva ni
cálculo nuevo: se leen las posiciones, los estados y el registro de viajes de la réplica 0 (modo
instant, grupo instant_N1000) de `Rinf-I1` y `Rinf-I0`.

- **Ciclo k** = filas [start_k, start_{k+1}) del registro de viajes (`replica_000_ciclos.parquet`): de
  salida del nido a salida del nido (viaje start_k → end_k y fase en el nido). La fila t es el
  estado y la posición tras el paso t (`start` es la primera fila en estado de salida, en el nido).
- **Inicio:** la primera salida con t ≥ 20 000 (ventana estacionaria) de la abeja elegida.
- **Abeja:** sorteo uniforme entre las N con SeedSequence([SEMILLA, 1]) (A) y [SEMILLA, 2] (B); sin
  filtros (si algo no cumple, se reporta; no se cambia de abeja).
- **Fragmento A** (`Rinf-I1`, 4 ciclos): destino del viaje = target_x/target_y/target_cheb/target_patch del
  registro (fijados por el modelo al elegir el destino). Verificación: T = 2d + 6 (MODEL_SPEC §4).
- **Fragmento B** (`Rinf-I0`, 3 ciclos): sin destino; punto de giro = posición de distancia euclidiana máxima
  al nido en el viaje (filas start..end), la primera si hay empate; viaje_con_forrajeo = t_forage ≥ 0.

Uso:  python -m studies.fig1_datos     (≈ 30 s)
Salida: outputs/prod_v2.1/agregacion/fig1/{fragmento_A_I1.csv, fragmento_B_I0.csv, ciclos_A.csv,
        ciclos_B.csv, geometria.csv, README.md, log.txt}
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import paths
from analysis.io import leer_npz

DATASET = "prod_v2.1"
GRUPO = "instant_N1000"
REPLICA = 0
T_EST = 20_000
SEMILLA = 2026_10_10
FRAGMENTOS = {"A": ("Rinf-I1", 4, 1), "B": ("Rinf-I0", 3, 2)}     # escenario, ciclos, uso de la semilla


# ------------------------------------------------------------------------------- funciones (con pruebas)

def cortar_ciclos(starts, t_min, n):
    """Los n ciclos [start_k, start_{k+1}) desde la primera salida con start ≥ t_min (starts ordenados)."""
    s = np.asarray(starts, np.int64)
    i = int(np.searchsorted(s, t_min, side="left"))
    if i + n >= len(s):
        raise ValueError(f"no hay {n} ciclos completos desde t = {t_min}")
    return [(int(s[i + k]), int(s[i + k + 1])) for k in range(n)]


def punto_giro(xy, nido=(0, 0)):
    """Índice de la posición de distancia euclidiana máxima al nido (la primera si hay empate)."""
    d = np.asarray(xy, np.int64) - np.asarray(nido, np.int64)
    return int(np.argmax((d ** 2).sum(axis=1)))


def parche_de_celda(x, y, centros):
    """Índice del parche (orden de patches_centers) por cuadrante (geometría simétrica)."""
    for i, (cx, cy) in enumerate(centros):
        if np.sign(x) == np.sign(cx) and np.sign(y) == np.sign(cy):
            return i
    return -1


# ------------------------------------------------------------------------------- principal

def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tarea(escenario):
    man = json.loads((paths.dataset_dir(DATASET) / f"plan_{DATASET}.json").read_text())["tareas"]
    (t,) = [t for t in man if t["grupo"] == GRUPO and t["escenario"] == escenario and t["replica"] == REPLICA]
    return t


def fragmento(clave, d, ciclos, geo_centros, log):
    escenario, n_ciclos, uso = FRAGMENTOS[clave]
    N = int(d["n_bees"])
    nido = tuple(int(v) for v in d["hive_position"])
    rng = np.random.default_rng(np.random.SeedSequence([SEMILLA, uso]))
    bee = int(rng.integers(0, N))
    c = ciclos[ciclos.bee == bee].sort_values("trip").reset_index(drop=True)
    assert (c.trip.diff().dropna() == 1).all() and (c.start.diff().dropna() > 0).all()
    cortes = cortar_ciclos(c.start.to_numpy(), T_EST, n_ciclos)
    X, S, nombres = d["all_positions"], d["all_states"], d["state_names"]
    filas, resumen = [], []
    for k, (a, b) in enumerate(cortes):
        (v,) = c.index[c.start == a]
        v = c.loc[v]
        assert 0 <= v.end < b, (clave, k, v.end, b)
        t = np.arange(a, b)
        fr = pd.DataFrame({"t": t, "x": X[t, bee, 0].astype(int), "y": X[t, bee, 1].astype(int),
                           "estado": nombres[S[t, bee]], "ciclo": k, "viaje": int(v.trip)})
        r = dict(ciclo=k, viaje=int(v.trip), start=a, end=int(v.end), start_siguiente=b, T=b - a,
                 duracion_viaje=int(v.end) - a, estado_salida=str(v.start_state), origen=str(v.origen_destino),
                 resultado=str(v.result))
        if clave == "A":
            ok_parche = parche_de_celda(v.target_x, v.target_y, geo_centros) == int(v.target_patch)
            fr = fr.assign(destino_x=int(v.target_x), destino_y=int(v.target_y), destino_cheb=int(v.target_cheb),
                           parche_destino=int(v.target_patch))
            r.update(destino_x=int(v.target_x), destino_y=int(v.target_y), d=int(v.target_cheb),
                     parche_destino=int(v.target_patch), T_esperado=2 * int(v.target_cheb) + 6,
                     cumple_2d_mas_6=bool(b - a == 2 * int(v.target_cheb) + 6),
                     forrajeo_en_destino=bool((v.forage_x, v.forage_y) == (v.target_x, v.target_y)),
                     parche_coincide_cuadrante=bool(ok_parche))
        else:
            tv = np.arange(a, int(v.end) + 1)                   # el viaje: filas start..end
            xy = np.column_stack([X[tv, bee, 0], X[tv, bee, 1]]).astype(np.int64)
            j = punto_giro(xy, nido)
            gx, gy = (int(u) for u in xy[j] - np.asarray(nido))
            r2 = gx * gx + gy * gy
            con = bool(v.t_forage >= 0)
            fr = fr.assign(destino_x=pd.NA, destino_y=pd.NA, giro_x=int(xy[j, 0]), giro_y=int(xy[j, 1]),
                           giro_t=int(tv[j]), giro_dist_euclid=float(np.sqrt(r2)),
                           giro_dist_cheb=int(max(abs(gx), abs(gy))), viaje_con_forrajeo=con)
            r.update(giro_x=int(xy[j, 0]), giro_y=int(xy[j, 1]), giro_t=int(tv[j]), giro_dist_euclid=float(np.sqrt(r2)),
                     giro_dist_cheb=int(max(abs(gx), abs(gy))), r2_coincide_registro=bool(r2 == int(v.max_r2)),
                     max_cheb_registro=int(v.max_cheb), viaje_con_forrajeo=con,
                     forrajeo_t=int(v.t_forage), forrajeo_x=int(v.forage_x) if con else pd.NA,
                     forrajeo_y=int(v.forage_y) if con else pd.NA, pasos_foraging=int(v.n_foraging_steps),
                     descubrimiento=str(v.descubrimiento))
            assert con == (v.result == "recolecta"), (k, v.result)
        assert fr.estado.iloc[0] == v.start_state and (fr.x.iloc[0], fr.y.iloc[0]) == nido
        filas.append(fr)
        resumen.append(r)
    frag, res = pd.concat(filas, ignore_index=True), pd.DataFrame(resumen)
    log(f"\n[fragmento {clave}] {escenario}, réplica {REPLICA}: abeja {bee} (sorteo SeedSequence([{SEMILLA}, {uso}]) "
        f"entre {N}); [t0, t1) = [{cortes[0][0]}, {cortes[-1][1]}) ({len(frag)} filas, {n_ciclos} ciclos)")
    log(res.to_string(index=False))
    return bee, cortes, frag, res


def main():
    out = paths.output_dir(DATASET, "agregacion/fig1")
    script = Path(__file__).resolve()
    git = lambda *a: subprocess.run(["git", *a], cwd=paths.ROOT, capture_output=True, text=True).stdout.strip()
    sucio = git("status", "--porcelain", "--", str(script.relative_to(paths.ROOT)))
    L = [f"Figura 1: fragmentos de trayectorias de producción v2.1 ({pd.Timestamp.now():%Y-%m-%d}); Python "
         f"{sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}",
         f"script studies/fig1_datos.py (sha256 {sha256(script)[:16]}…), commit {git('rev-parse', 'HEAD')}"
         + (" (script con cambios sin commit)" if sucio else "")]
    log = L.append
    proc = {}
    datos = {}
    for clave, (esc, _, _) in FRAGMENTOS.items():
        t = tarea(esc)
        npz = paths.dataset_dir(DATASET) / t["ruta"]
        pq = npz.with_name(npz.stem + "_ciclos.parquet")
        d = leer_npz(npz)
        assert str(d["foraging_mode"]) == "instant" and int(d["n_bees"]) == 1000
        datos[clave] = (d, pd.read_parquet(pq))
        proc[clave] = dict(escenario=esc, carpeta=str(npz.parent.relative_to(paths.ROOT)), replica=REPLICA,
                           semilla_replica=int(d["seed"]), semilla_manifiesto=int(t["seed"]),
                           model_version=str(d["model_version"]), git_commit_npz=str(d["git_commit"]),
                           sha256_npz=sha256(npz), sha256_ciclos=sha256(pq), max_steps=int(d["max_steps"]))
        assert proc[clave]["semilla_replica"] == proc[clave]["semilla_manifiesto"]
        log(f"[{clave}] {proc[clave]}")

    # Geometría (la de I1; idéntica en I0)
    dA, dB = datos["A"][0], datos["B"][0]
    assert np.array_equal(dA["cell_list"], dB["cell_list"]) and np.array_equal(dA["patches_centers"], dB["patches_centers"])
    centros = [tuple(int(v) for v in c) for c in dA["patches_centers"]]
    cel = np.asarray(dA["cell_list"], int)
    geo = pd.DataFrame({"tipo": "parche", "parche": [parche_de_celda(x, y, centros) for x, y in cel],
                        "x": cel[:, 0], "y": cel[:, 1]})
    for i, (cx, cy) in enumerate(centros):
        g = geo[geo.parche == i]
        assert len(g) == 64 and set(g.x.abs()) == set(range(6, 14)) and set(g.y.abs()) == set(range(6, 14))
    hp = [int(v) for v in dA["hive_position"]]
    geo = pd.concat([pd.DataFrame([{"tipo": "nido", "parche": -1, "x": hp[0], "y": hp[1]}]), geo], ignore_index=True)
    log(f"\n[geometría] nido {tuple(hp)}; 4 parches × 64 celdas en {{6..13}}² por cuadrante; centros {centros}")

    res = {}
    for clave in FRAGMENTOS:
        d, c = datos[clave]
        res[clave] = fragmento(clave, d, c, centros, log)

    bA, cA, fA, rA = res["A"]
    bB, cB, fB, rB = res["B"]
    log("\n[verificación A] T = 2d + 6 en los 4 ciclos: "
        + ("OK" if rA.cumple_2d_mas_6.all() else "NO SE CUMPLE en los ciclos "
           + ", ".join(f"{r.ciclo} (T = {r.T}, 2d + 6 = {r.T_esperado})" for r in rA.itertuples() if not r.cumple_2d_mas_6))
        + f"; forrajeo en la celda de destino: {bool(rA.forrajeo_en_destino.all())}; "
          f"parche del registro = cuadrante: {bool(rA.parche_coincide_cuadrante.all())}")
    n_forr = int(rB.viaje_con_forrajeo.sum())
    log(f"[verificación B] r² del punto de giro = max_r2 del registro: {bool(rB.r2_coincide_registro.all())}; "
        f"viajes con forrajeo: {n_forr} de {len(rB)}"
        + (f" (ciclos {rB.ciclo[rB.viaje_con_forrajeo].tolist()})" if n_forr else ""))

    fA.to_csv(out / "fragmento_A_I1.csv", index=False)
    fB.to_csv(out / "fragmento_B_I0.csv", index=False)
    rA.to_csv(out / "ciclos_A.csv", index=False)
    rB.to_csv(out / "ciclos_B.csv", index=False)
    geo.to_csv(out / "geometria.csv", index=False)
    (out / "log.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "README.md").write_text(readme(proc, (bA, cA, rA), (bB, cB, rB)), encoding="utf-8")
    print("\n".join(L))


def readme(proc, A, B):
    bA, cA, rA = A
    bB, cB, rB = B
    forr = rB[rB.viaje_con_forrajeo]
    aviso = ("**Ninguno de los 3 viajes de B termina en forrajeo**: los tres son búsquedas fallidas."
             if forr.empty else
             "**Atención (pie de figura): " + "; ".join(
                 f"el viaje del ciclo {r.ciclo} de B terminó en un descubrimiento y la abeja forrajeó "
                 f"({r.pasos_foraging} paso(s) en `foraging` desde t = {r.forrajeo_t}, en ({r.forrajeo_x}, {r.forrajeo_y}); "
                 f"resultado `{r.resultado}`, descubrimiento `{r.descubrimiento}`)" for r in forr.itertuples())
             + ".** No se cambió de abeja ni se filtró el viaje (plan aprobado); está marcado en `viaje_con_forrajeo`.")
    pa, pb = proc["A"], proc["B"]
    return f"""# Figura 1: fragmentos de trayectorias (producción v2.1)

Pedido de la sesión de manuscrito (artículo 1, figura 1, esquema del modelo); plan aprobado el 2026-10-10.
Generado por `studies/fig1_datos.py` (commit y versiones en `log.txt`). **Sin simulación ni cálculo nuevo:**
se leen las posiciones (`pasos-v1`, decodificadas sin pérdida con `analysis.io.leer_npz`), los estados y el
registro de viajes de producción.

## Procedencia

| | Fragmento A (memoria privada) | Fragmento B (sin memoria) |
|---|---|---|
| Escenario | R∞-I1 (`{pa['escenario']}`) | R∞-I0 (`{pb['escenario']}`) |
| Carpeta | `{pa['carpeta']}` | `{pb['carpeta']}` |
| Modo, N, réplica | instant, 1000, {pa['replica']} | instant, 1000, {pb['replica']} |
| Semilla de la réplica | {pa['semilla_replica']} | {pb['semilla_replica']} |
| `model_version`, `git_commit` del .npz | {pa['model_version']}, `{pa['git_commit_npz'][:12]}` | {pb['model_version']}, `{pb['git_commit_npz'][:12]}` |
| sha256 del .npz | `{pa['sha256_npz']}` | `{pb['sha256_npz']}` |
| sha256 de `replica_000_ciclos.parquet` | `{pa['sha256_ciclos']}` | `{pb['sha256_ciclos']}` |
| Abeja (sorteo uniforme entre 1000) | **{bA}** (`SeedSequence([{SEMILLA}, 1])`) | **{bB}** (`SeedSequence([{SEMILLA}, 2])`) |
| Intervalo [t₀, t₁) | **[{cA[0][0]}, {cA[-1][1]})** | **[{cB[0][0]}, {cB[-1][1]})** |
| Ciclos | 4 | 3 |

## Definiciones

- **Fila t:** estado y posición de la abeja tras el paso t (convención del `.npz`). Coordenadas enteras de la
  retícula de 8 vecinos; nido en (0, 0).
- **Ciclo k:** filas [start_k, start_{{k+1}}) del registro de viajes, de salida del nido a salida del nido: el
  viaje (start_k → end_k, la fila en que entra en `resting` al volver) y la fase en el nido. La fila de la
  salida siguiente no se incluye. **Inicio:** la primera salida con t ≥ 20 000 (ventana estacionaria).
- **Destino (A):** `target_x`, `target_y` del registro de viajes, fijados por el modelo al elegir el destino
  del viaje informado (memoria propia, destino disperso: una celda del parche).
- **Punto de giro (B):** la posición de distancia euclidiana máxima al nido en el viaje (filas start..end); si
  hay empate, la primera.

## Columnas

`fragmento_A_I1.csv`: `t`, `x`, `y`, `estado` (nombres de `state_names` del modelo), `ciclo` (0–3), `viaje`
(índice del viaje de la abeja en el registro), `destino_x`, `destino_y`, `destino_cheb` (distancia de
Chebyshev d al nido), `parche_destino` (0–3, orden de `patches_centers`).

`fragmento_B_I0.csv`: `t`, `x`, `y`, `estado`, `ciclo` (0–2), `viaje`, `destino_x`, `destino_y` (vacías: los
viajes de búsqueda no tienen destino), `giro_x`, `giro_y`, `giro_t`, `giro_dist_euclid`, `giro_dist_cheb`
(del punto de giro del viaje del ciclo), `viaje_con_forrajeo` (el viaje entró en `foraging`: `t_forage` ≥ 0).

`ciclos_A.csv`, `ciclos_B.csv`: una fila por ciclo (start, end, start_siguiente, T, duración del viaje, estado
de salida, origen y resultado del registro; en A, el destino, d, T esperado = 2d + 6 y si se cumple; en B, el
punto de giro, `max_cheb` del registro y los datos del forrajeo si lo hubo).

`geometria.csv`: `tipo` (`nido` o `parche`), `parche` (−1 para el nido; 0–3), `x`, `y`: el nido y las 256
celdas de los cuatro parches (`cell_list` del .npz; 8 × 8 en {{6..13}}² por cuadrante).

## Verificación

- A: T = 2d + 6 (modo instant, MODEL_SPEC §4): {"se cumple en los 4 ciclos" if rA.cumple_2d_mas_6.all() else "**no se cumple en todos los ciclos** (ver `ciclos_A.csv` y `log.txt`)"} (T = {", ".join(str(t) for t in rA['T'])}; d = {", ".join(str(t) for t in rA['d'])}).
- B: la distancia del punto de giro coincide con `max_r2` del registro: {bool(rB.r2_coincide_registro.all())}.
- {aviso}
"""


if __name__ == "__main__":
    main()
