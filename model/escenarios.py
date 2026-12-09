"""
escenarios.py — configuración base v2.1 y escenarios. Solo arma objetos `SimulationConfig`: no cambia la
dinámica ni los valores por defecto de `SimulationConfig`, que siguen reproduciendo model-v2.0 (`legacy`).

**Reglas v2.1** (todas activas a la vez): geometría simétrica, destino disperso (R1), orden de actualización
aleatorio con doble búfer, pizarra de anuncios vigentes, presupuesto de búsqueda estricto, sin heterogeneidad
fija (σ_B = 0, o₀ = 0). El nivel de información (R2), n_insp (R3), K y el control de destino (R4) dependen
del escenario (`ESCENARIOS`).

**Registro v2.1** (no cambia la dinámica): tabla de viajes y de eventos, posiciones en int16 y estados en
uint8.

**Parámetros de producción:** N = 1000, T = 100 000, nido en el origen, centros (±10, ±10) y lado 8 (celdas
[6, 13] y reflejos), colmena 1e8, presupuesto 30, carga 15, α = 1; recursos por parche 1.5·10⁶ en instant y
5.5·10⁵ en incremental; K = 1000.

**Recursos con N:** con N ≠ 1000, los recursos por parche se escalan con N (`recursos_parche(modo, N)`:
375 000 y 137 500 con N = 250), para conservar la escala temporal del agotamiento.

**Semillas:** rangos disjuntos por uso (`SEMILLAS`, `semilla`): piloto [1 000 000, 2 000 000), producción
v2.1 [2 000 000, 3 000 000); semilla = inicio del rango + 1000·k + réplica, con k el índice de la
configuración en su plan. Las semillas se asignaron dentro de un plan mayor: el índice k de cada
configuración es el original, y los huecos de la secuencia corresponden a corridas que este artículo no
reporta. Las pruebas usan semillas fuera de [1 000 000, 3 000 000).

Claves ASCII de los escenarios: `Rinf` = R∞ (recursos infinitos), `Rf` = finitos sin reactivación, `Rk` =
finitos con reactivación K; `C-a`, `C-b` y `C-b-E` con base R∞-I1.
"""

from dataclasses import replace

from model.config import SimulationConfig

REGLAS_V21 = dict(geometria_parches="simetrica", destino_informado="disperso",
                  orden_actualizacion="aleatorio", pizarra="vigente", presupuesto_busqueda="estricto",
                  sigma_B=0.0, desfase_o0=0)
REGISTRO_V21 = dict(registro_ciclos=True, registro_eventos=True, posiciones_dtype="int16",
                    estados_formato="codigos")
PRODUCCION = dict(max_steps=100_000, n_bees=1000, hive_position=(0, 0),
                  patches_centers=[(10, 10), (10, -10), (-10, 10), (-10, -10)], patch_side=8,
                  hive_initial_resources=1e8, max_search_steps=30, max_gather=15, alpha=1.0)
MODOS = ("instant", "incremental")
RECURSOS_PARCHE = {"instant": 1_500_000.0, "incremental": 550_000.0}
K_BASE = 1000

_INF = dict(food_mode="infinite", reactivation_period=0)
_RF = dict(food_mode="finite", reactivation_period=0)
_RK = dict(food_mode="finite", reactivation_period=K_BASE)

# escenario → (recursos, nivel de información, control de destino); n_insp = 0 en todos
# (la inspección es el bloque `inspeccion`, `bloque_inspeccion`)
ESCENARIOS = {
    **{f"{r}-{i}": (res, i, "ninguno") for r, res in (("Rinf", _INF), ("Rf", _RF), ("Rk", _RK))
       for i in ("I0", "I1", "I2")},
    "C-a": (_INF, "I1", "aleatorio_parche"),
    "C-b": (_INF, "I1", "aleatorio_distancia"),
    "C-b-E": (_INF, "I1", "aleatorio_distancia_euclidiana"),
}


SEMILLAS = {"piloto": range(1_000_000, 2_000_000), "produccion": range(2_000_000, 3_000_000)}


def recursos_parche(modo: str, n_bees: int = 1000) -> float:
    """Recursos por parche de producción, escalados con N."""
    return RECURSOS_PARCHE[modo] * n_bees / 1000


def semilla(uso: str, i_config: int, replica: int) -> int:
    """Semilla explícita de la réplica `replica` de la configuración `i_config` de un plan
    (`uso` ∈ {piloto, produccion}); los rangos de `SEMILLAS` son disjuntos."""
    if not (0 <= i_config < 1000 and 0 <= replica < 1000):
        raise ValueError("i_config y replica deben estar en [0, 1000)")
    s = SEMILLAS[uso].start + 1000 * i_config + replica
    assert s in SEMILLAS[uso]
    return s


def config_v21(escenario: str, modo: str, **cambios) -> SimulationConfig:
    """`SimulationConfig` del escenario con las reglas, el registro y los parámetros de
    producción v2.1 en el modo dado (`instant` o `incremental`: los tres modos de E/S
    iguales). `cambios` reemplaza cualquier campo (p. ej. n_bees, max_steps, n_insp,
    reactivation_period, patch_resources, posiciones_submuestra). Si cambia n_bees y no se
    da patch_resources, los recursos por parche se escalan con N (`recursos_parche`)."""
    if escenario not in ESCENARIOS:
        raise ValueError(f"escenario desconocido: {escenario!r} (usar {list(ESCENARIOS)})")
    if modo not in MODOS:
        raise ValueError(f"modo inválido: {modo!r} (usar {MODOS})")
    res, info, ctrl = ESCENARIOS[escenario]
    base = SimulationConfig(**PRODUCCION, **REGLAS_V21, **REGISTRO_V21, **res,
                            patch_resources=recursos_parche(modo), nivel_informacion=info,
                            control_destino=ctrl, n_insp=0, foraging_mode=modo, resting_mode=modo,
                            unload_mode=modo)
    if "n_bees" in cambios and "patch_resources" not in cambios:
        cambios = {**cambios, "patch_resources": recursos_parche(modo, cambios["n_bees"])}
    return replace(base, **cambios) if cambios else base


def bloque_inspeccion(modo: str, nivel: str, n_insp: int, K: int, **cambios) -> SimulationConfig:
    """Bloque de inspección: Rk-I1 o Rk-I2 con n_insp ∈ {0, 3, 6, 12} y
    K ∈ {100, 220, 1000}, más la celda de frontera K = 300, n_insp = 12."""
    return config_v21(f"Rk-{nivel}", modo, n_insp=n_insp, reactivation_period=K, **cambios)


# --- Plan del piloto -------------------------------------------------------------------------
# (k, escenario, modo, N): k es el índice de la configuración en el plan del piloto y fija su semilla
# (`semilla("piloto", k, r)`); los huecos de k corresponden a corridas que este artículo no reporta.
# 16 configuraciones × 5 réplicas = 80 corridas.
PILOTO_DATASET = "pilot_v2.1"
PILOTO_REPLICAS = 5
PILOTO = tuple(
    [(k, e, m, 1000) for k, (m, e) in enumerate((m, e) for m in MODOS for e in ("Rinf-I2", "Rk-I2", "Rinf-I0"))]
    + [(12 + j, e, m, 1000) for j, (m, e) in enumerate((m, e) for m in MODOS for e in ("Rinf-I1", "C-a"))]
    + [(16 + j, e, m, 1000) for j, (m, e) in enumerate((m, e) for m in MODOS for e in ("C-b", "C-b-E"))]
    + [(20 + j, "Rk-I1", m, 1000) for j, m in enumerate(MODOS)]
)


def grupo(modo: str, n_bees: int) -> str:
    """Subcarpeta del dataset del piloto: '<modo>_N<N>'."""
    return f"{modo}_N{n_bees}"


def plan_piloto(max_steps: int = PRODUCCION["max_steps"], replicas: int = PILOTO_REPLICAS,
                n_bees: int = None) -> list:
    """Tareas del piloto: dicts {k, escenario, modo, n_bees, grupo, replica, seed, config}.
    `max_steps`, `replicas` y `n_bees` (fija N en todas, conservando el grupo nominal) solo se
    cambian para pruebas; la semilla depende de (k, réplica), no de esos cambios."""
    tareas = []
    for k, e, m, n in PILOTO:
        cfg = config_v21(e, m, n_bees=n if n_bees is None else n_bees, max_steps=max_steps)
        for r in range(replicas):
            tareas.append({"k": k, "escenario": e, "modo": m, "n_bees": n, "grupo": grupo(m, n),
                           "replica": r, "seed": semilla("piloto", k, r), "config": cfg})
    return tareas


# --- Plan de producción v2.1 ------------------------------------------------------------------
# El índice k de cada configuración fija su semilla (`semilla("produccion", k, r)`). k es explícito
# (`K_INICIO` + posición dentro del bloque): las semillas se asignaron dentro de un plan mayor y los huecos
# de k corresponden a corridas que este artículo no reporta.
PRODUCCION_DATASET = "prod_v2.1"
PRODUCCION_T = 50_000
SUBMUESTRA_BARRIDOS = 0                     # 0 = posiciones completas
SIGMA_B = {"instant": (1.098, 4.531), "incremental": (1.641, 6.658)}   # s₁, s₂ con redondeo
O0_SIGMA_B = {"instant": 14, "incremental": 20}                        # o₀ = ⌈3·s₂⌉ por modo
ALFA_ROBUSTEZ = 0.5                         # α < 1 de la robustez de R∞-I0
CENTROS_DISTANCIA = (8, 15, 20)             # c = 10 es la matriz base
K_INSPECCION = (100, 220, 1000)
N_INSP = (0, 3, 6, 12)
SIGMA_B_REPLICAS = 10
CODIFICACION_PRODUCCION = "pasos-v1"        # posiciones sin pérdida (model/posiciones.py)

# réplicas de la matriz base: cota del 80 % de s del piloto, piso de 10, múltiplo de 5 superior; sin
# piloto, la configuración análoga (Rf como Rk del mismo nivel, Rk-I0 como Rk-I1); 20 en Rf y Rk con I1 e I2
INSPECCION_REPLICAS = 10                    # sin piloto; lo completa la regla de complemento
REPLICAS_BASE = {
    "instant": {"Rinf-I0": 10, "Rinf-I1": 25, "Rinf-I2": 10, "Rf-I0": 10, "Rf-I1": 20, "Rf-I2": 20,
                "Rk-I0": 10, "Rk-I1": 20, "Rk-I2": 20, "C-a": 10, "C-b": 10, "C-b-E": 10},
    "incremental": {"Rinf-I0": 10, "Rinf-I1": 20, "Rinf-I2": 10, "Rf-I0": 10, "Rf-I1": 20, "Rf-I2": 20,
                    "Rk-I0": 10, "Rk-I1": 20, "Rk-I2": 20, "C-a": 10, "C-b": 10, "C-b-E": 10},
}
# ventana de análisis W: W = máx(W del bloque,
# 600, ⌈16·T̄⌉), con W del bloque 600 / 3000 en R∞ y 2400 / 3000 en Rk y Rf
W_ANALISIS = {"estacionario": {"instant": 600, "incremental": 3000},
              "finito": {"instant": 2400, "incremental": 3000}}
# T̄ previsto (nido → nido) para la regla de W: piloto (base) y corridas cortas (N = 200,
# T = 6000); en distancia, el máximo entre lo medido y el ciclo informado
# 2⟨d⟩ + 6 (con c = 20 casi no hay descubrimientos en la corrida corta)
TBAR_BASE = {"instant": {"Rinf-I0": 36.7}, "incremental": {"Rinf-I0": 73.4}}
TBAR_DEF = {"instant": 27.6, "incremental": 75.2}
TBAR_DISTANCIA = {8: 23.6, 15: 38.3, 20: 47.6}
TBAR_SIGMA_B = {"instant": 41.7, "incremental": 95.3}


def w_regla(W_bloque: int, tbar: float) -> int:
    """W = máx(W del bloque, 600, ⌈16·T̄⌉) (lags hasta 4T̄ ≤ W/4)."""
    import math
    return int(max(W_bloque, 600, math.ceil(16 * tbar)))


def _centros(c: int) -> list:
    return [(c, c), (c, -c), (-c, c), (-c, -c)]


K_INICIO = {"base": 0, "controles": 18, "inspeccion": 24, "distancia": 48, "sigma_B": 58, "alfa": 64}


def _prod_entries() -> list:
    """Configuraciones del plan de producción, por bloque. Cada una: k, bloque, escenario, modo, réplicas,
    sufijo del grupo, cambios sobre `config_v21` y W de análisis; k = `K_INICIO[bloque]` + posición."""
    E = []

    def add(bloque, esc, modo, rep, cambios=None, sufijo="", tbar=None, n=1000):
        fin = esc.startswith(("Rk", "Rf"))
        tbar = tbar or TBAR_BASE[modo].get(esc, TBAR_DEF[modo])
        W = w_regla(W_ANALISIS["finito" if fin else "estacionario"][modo], tbar)
        k = K_INICIO[bloque] + sum(e["bloque"] == bloque for e in E)
        E.append({"k": k, "bloque": bloque, "escenario": esc, "modo": modo, "replicas": rep, "sufijo": sufijo,
                  "cambios": dict(cambios or {}), "W": W, "Tbar_previsto": tbar, "n_bees": n})

    for modo in MODOS:                                                   # matriz base (18)
        for r in ("Rinf", "Rf", "Rk"):
            for i in ("I0", "I1", "I2"):
                add("base", f"{r}-{i}", modo, REPLICAS_BASE[modo][f"{r}-{i}"])
    for modo in MODOS:                                                   # controles (6)
        for c in ("C-a", "C-b", "C-b-E"):
            add("controles", c, modo, REPLICAS_BASE[modo][c])
    sub = {"posiciones_submuestra": SUBMUESTRA_BARRIDOS} if SUBMUESTRA_BARRIDOS else {}
    for nivel in ("I1", "I2"):                                           # inspección (24, instant)
        rep = INSPECCION_REPLICAS
        for K in K_INSPECCION:
            for n in N_INSP:
                if (K, n) == (1000, 0):
                    continue                                             # = Rk base
                add("inspeccion", f"Rk-{nivel}", "instant", rep, {"reactivation_period": K, "n_insp": n, **sub},
                    sufijo=f"_K{K}_n{n}")
        add("inspeccion", f"Rk-{nivel}", "instant", rep, {"reactivation_period": 300, "n_insp": 12, **sub},
            sufijo="_K300_n12")                                              # celda de frontera
    for nivel in ("I1", "I2"):                                           # distancia (6, instant)
        for c in CENTROS_DISTANCIA:
            add("distancia", f"Rinf-{nivel}", "instant", REPLICAS_BASE["instant"][f"Rinf-{nivel}"],
                {"patches_centers": _centros(c), **sub}, sufijo=f"_c{c}", tbar=TBAR_DISTANCIA[c])
    for modo in MODOS:                                                   # σ_B (6)
        for j, s in enumerate((0.0,) + SIGMA_B[modo]):
            add("sigma_B", "Rinf-I1", modo, SIGMA_B_REPLICAS,
                {"sigma_B": s, "desfase_o0": O0_SIGMA_B[modo]}, sufijo=f"_sigB{j}", tbar=TBAR_SIGMA_B[modo])
    add("alfa", "Rinf-I0", "instant", REPLICAS_BASE["instant"]["Rinf-I0"], {"alpha": ALFA_ROBUSTEZ},
        sufijo=f"_alfa{ALFA_ROBUSTEZ:g}")
    return E


PLAN_PRODUCCION = tuple(_prod_entries())
PRODUCCION_N = PRODUCCION["n_bees"]
BLOQUES = ("base", "controles", "inspeccion", "distancia", "sigma_B", "alfa")
# tandas de una noche (≤ 8 h de reloj con la simulación, 6 procesos, y el análisis por réplica, 4 procesos):
# (bloques, modo o None, escenario o None)
TANDAS = {
    1: (("base", "controles"), None, None),
    2: (("inspeccion",), None, None),
    3: (("distancia", "sigma_B", "alfa"), None, None),
}


def tanda_de(e: dict) -> int:
    for n, (bloques, modo, esc) in TANDAS.items():
        if e["bloque"] in bloques and (modo is None or e["modo"] == modo) and (esc is None or e["escenario"] == esc):
            return n
    raise ValueError(f"configuración sin tanda: {e}")


def plan_produccion(max_steps: int = PRODUCCION_T, replicas: int = None, n_bees: int = None) -> list:
    """Tareas del plan de producción: dicts {k, bloque, tanda, escenario, modo, n_bees, grupo,
    replica, seed, W, config}. Grupo = '<modo>_N<N>' + sufijo del bloque (la inspección, la distancia,
    σ_B y α no comparten carpeta con la matriz base). `max_steps`, `replicas` (tope) y
    `n_bees` solo se cambian para pruebas; la semilla depende de (k, réplica)."""
    tareas = []
    for e in PLAN_PRODUCCION:
        k = e["k"]
        cambios = {"posiciones_codificacion": CODIFICACION_PRODUCCION, **e["cambios"]}
        n = e["n_bees"] if n_bees is None else n_bees
        if "posiciones_submuestra" in cambios:
            cambios["posiciones_submuestra"] = min(cambios["posiciones_submuestra"], n)
        cfg = config_v21(e["escenario"], e["modo"], n_bees=n, max_steps=max_steps, **cambios)
        R = e["replicas"] if replicas is None else min(replicas, e["replicas"])
        for r in range(R):
            tareas.append({"k": k, "bloque": e["bloque"], "tanda": tanda_de(e), "escenario": e["escenario"],
                           "modo": e["modo"], "n_bees": e["n_bees"], "grupo": grupo(e["modo"], e["n_bees"]) + e["sufijo"],
                           "replica": r, "seed": semilla("produccion", k, r), "W": e["W"], "config": cfg})
    return tareas
