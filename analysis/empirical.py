"""
empirical.py — datos publicados (texto literal en
docs/DECISIONES_LITERATURA_ETAPA_D.md §4). No dependen del modelo.

**Mosqueiro et al. 2017** (`paths.MOSQUEIRO`; una fila por abeja × experimento × día ×
alimentador). `Persistence` es un real: en las 586 filas, `returnTrips / Persistence` es un
entero n_r ∈ {1..5} y `TotalObs − returnTrips ≥ n_r − 1`, así que se lee como el **largo
medio de las rachas** de retornos (n_r rachas que suman `returnTrips`, separadas por
observaciones sin retorno). **Confirmado en la ficha** `2017_Mosqueiro_site-fidelity`
(lectura autorizada, 2026-09-29): "the average number of repeated visits it performs to
each particular resource" (p. PDF 2). Los días 133–141 no están en los
metadatos: censura desconocida (se reportan los ajustes con y sin esas filas).
- `mosqueiro_streaks`: tabla por fila con n_r (`n_rachas`) y S (`retornos`);
- `persistence_reconciliation`: interpretaciones alternativas de la persistencia media para
  conciliar con el 6.1 ± 0.3 del artículo (IC 90 %; ficha, p. PDF 6) y dos estimadores
  alternativos de r;
- `retention_models`: retención por viaje r, con rachas L ≥ 1 y P(L = l) = (1 − r) r^{l−1};
  por fila, S − n_r es la suma de n_r variables. Tres modelos por máxima verosimilitud:
  geométrico (S − n_r ~ NB(n_r, 1 − r), 1 parámetro), binomial negativo (L − 1 ~ NB(k, p),
  así que S − n_r ~ NB(n_r·k, p), 2 parámetros; k = 1 es el geométrico) y beta-geométrico
  (r_fila ~ Beta(a, b): heterogeneidad entre filas, S − n_r ~ BetaNB(n_r, b, a), 2
  parámetros). AIC = 2k − 2 ln L. Las rachas en curso en `LastObs` están censuradas por la
  derecha (se ven más cortas): r̂ es una cota inferior. λ no es identificable (se desconoce
  el ángulo entre alimentadores).

**Woodgate et al. 2016** (`paths.WOODGATE`, S1 Dataset; *Bombus*, 4 abejas; I1).
- `woodgate_flights`: tabla por vuelo con la hora de salida (`t`, s desde medianoche);
- `woodgate_cycles`: ciclo = intervalo entre salidas consecutivas del **mismo día** con los
  dos vuelos Exp = 1; se excluyen los que cruzan de día. Los intervalos largos (encierro por
  mal tiempo) se excluyen con un umbral relativo, `max_rel` × la mediana de la abeja
  (principal: 2), o absoluto, `max_interval` (s), ambos como sensibilidad. Un umbral
  absoluto de 1 h elimina a la abeja 3, cuyos ciclos duran ≈ 1.8 h;
- `cycle_table`: por abeja, T̄_i, CV_W intraindividual, número de ciclos, CV de la duración
  del vuelo, y σ_B entre abejas (ANOVA de analysis/cycles.py);
- `site_changes`: la distancia máxima por vuelo como proxy del destino; hay cambio de sitio
  entre vuelos Exp consecutivos del mismo día si el cociente de distancias máximas supera
  `ratio`; retención por viaje = 1 − fracción de cambios.
"""

from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from analysis.cycles import anova_components

# ================================================================== Mosqueiro

MOSQUEIRO_DATA = "Behavioral data collected Feb 2016.xlsx"
MOSQUEIRO_META = "Behavioral metadata collected Feb 2016.xlsx"


def mosqueiro_streaks(data: pd.DataFrame) -> pd.DataFrame:
    """Agrega n_rachas = returnTrips / Persistence (entero; error si no lo es) y retornos = S."""
    d = data.copy()
    k = d.returnTrips / d.Persistence
    if not np.allclose(k, np.round(k)):
        raise ValueError("returnTrips / Persistence no es entero: revisar la definición de Persistence")
    d["n_rachas"] = np.round(k).astype(int)
    d["retornos"] = d.returnTrips.astype(int)
    return d


def persistence_reconciliation(d: pd.DataFrame) -> pd.DataFrame:
    """Tabla (grupo, cantidad, valor) con la tabla de `mosqueiro_streaks` (L = largo de
    racha ≥ 1; S = retornos, n = rachas y T = TotalObs por fila). (a) medias de la
    persistencia; (b) r̂ con L ≥ 1: 1 − Σn/ΣS = 1 − 1/⟨L⟩ (el MLE geométrico, estimador
    principal), ΣL/Σ(L+1) por racha (MLE si L contara repeticiones desde 0) y la media por
    fila de L_i/(L_i+1) con L_i = Persistence; (c) otras lecturas del 6.1, entre ellas la media
    por racha sesgada por tamaño ⟨L²⟩/⟨L⟩ (los largos individuales no están en los datos: con
    n_r > 1 rachas en una fila solo se acota, entre rachas iguales y una racha larga más
    n_r − 1 de largo 1)."""
    S, n, P, T = d.retornos, d.n_rachas, d.Persistence, d.TotalObs
    bee, bd = d.groupby("beeID"), d.groupby(["beeID", "Day", "expID"])
    days = d.groupby("beeID").Day.nunique()
    m = d[d.beeID.isin(days[days > 1].index)]
    t2 = d[T >= 2]
    rows = [
        ("a", "media de Persistence por fila", P.mean()),
        ("a", "media ponderada por racha, ΣS/Σn", S.sum() / n.sum()),
        ("b", "r̂ = 1 − Σn/ΣS = 1 − 1/⟨L⟩ (principal)", 1 - n.sum() / S.sum()),
        ("b", "r̂ = ΣL/Σ(L+1) por racha", S.sum() / (S.sum() + n.sum())),
        ("b", "r̂ = media por fila de L_i/(L_i+1)", float(np.mean(P / (P + 1)))),
        ("c", "por abeja (alimentadores y días agregados): media de ΣS/Σn", (bee.retornos.sum() / bee.n_rachas.sum()).mean()),
        ("c", "por abeja: media de Σ returnTrips", bee.retornos.sum().mean()),
        ("c", "por abeja × día (alimentadores agregados): media de ΣS/Σn", (bd.retornos.sum() / bd.n_rachas.sum()).mean()),
        ("c", "por abeja × día: media de Σ returnTrips", bd.retornos.sum().mean()),
        ("c", f"abejas de más de un día ({int((days > 1).sum())}): media de Persistence", m.Persistence.mean()),
        ("c", "abejas de más de un día: ΣS/Σn", m.retornos.sum() / m.n_rachas.sum()),
        ("c", f"filas con TotalObs ≥ 2 ({len(t2)}): media de Persistence", t2.Persistence.mean()),
        ("c", "filas con TotalObs ≥ 2: ΣS/Σn", t2.retornos.sum() / t2.n_rachas.sum()),
        ("c", "media de TotalObs por fila", T.mean()),
        ("c", "TotalObs ponderada por visitas, ΣT²/ΣT", (T ** 2).sum() / T.sum()),
        ("c", "Persistence ponderada por visitas, ΣP·T/ΣT", (P * T).sum() / T.sum()),
        ("c", "Persistence ponderada por retornos, ΣP·S/ΣS", (P * S).sum() / S.sum()),
        ("c", "returnTrips ponderada por retornos, ΣS²/ΣS", (S ** 2).sum() / S.sum()),
        ("c", "⟨L²⟩/⟨L⟩ por racha, rachas iguales en cada fila (cota inferior)", (n * P ** 2).sum() / S.sum()),
        ("c", "⟨L²⟩/⟨L⟩ por racha, una racha larga por fila (cota superior)",
         ((S - n + 1) ** 2 + n - 1).sum() / S.sum()),
    ]
    out = pd.DataFrame(rows, columns=["grupo", "cantidad", "valor"])
    out["en_IC_6.1±0.3"] = (out.grupo != "b") & out.valor.between(5.8, 6.4)
    return out


def _fit(nll, x0, bounds):
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    return res.x, float(res.fun), bool(res.success)


def retention_models(n_rachas, retornos) -> dict:
    """Máxima verosimilitud de los tres modelos de rachas (ver el docstring del módulo).
    Devuelve, por modelo, parámetros, ln L, AIC y la retención media implícita."""
    n = np.asarray(n_rachas, float)
    y = np.asarray(retornos, float) - n                  # fallos (retornos más allá del primero de cada racha)
    if (y < 0).any():
        raise ValueError("retornos < n_rachas")
    out = {"n_filas": int(n.size), "n_rachas": int(n.sum()), "retornos": int((y + n).sum())}

    # geométrico: forma cerrada, r̂ = Σ(S − n)/ΣS
    r = y.sum() / (y + n).sum()
    ll = float(stats.nbinom.logpmf(y, n, 1 - r).sum())
    out["geometrico"] = {"r": float(r), "lnL": ll, "AIC": 2 - 2 * ll, "k_par": 1}

    # binomial negativo: L − 1 ~ NB(k, p) → y ~ NB(n·k, p); r efectiva = 1 − 1/⟨L⟩
    def nll_nb(t):
        k, p = np.exp(t[0]), 1 / (1 + np.exp(-t[1]))
        return -stats.nbinom.logpmf(y, n * k, p).sum()
    (tk, tp), f, ok = _fit(nll_nb, [0.0, np.log((1 - r) / r)], [(-8, 8), (-12, 12)])
    k, p = np.exp(tk), 1 / (1 + np.exp(-tp))
    mean_L = 1 + k * (1 - p) / p
    out["binomial_negativo"] = {"k": float(k), "p": float(p), "media_L": float(mean_L),
                                "r_efectiva": float(1 - 1 / mean_L), "lnL": -f, "AIC": 4 + 2 * f,
                                "k_par": 2, "convergio": ok}

    # beta-geométrico: r_fila ~ Beta(a, b) → y ~ BetaNB(n, b, a) (éxito = terminar la racha, prob 1 − r)
    def nll_bg(t):
        a, b = np.exp(t)
        return -stats.betanbinom.logpmf(y, n, b, a).sum()
    (ta, tb), f, ok = _fit(nll_bg, [np.log(r / (1 - r)) + 1.0, 1.0], [(-8, 8), (-8, 8)])
    a, b = np.exp(ta), np.exp(tb)
    out["beta_geometrico"] = {"a": float(a), "b": float(b), "r_media": float(a / (a + b)),
                              "sd_r": float(np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))),
                              "lnL": -f, "AIC": 4 + 2 * f, "k_par": 2, "convergio": ok}
    return out


# ================================================================== Woodgate

WOODGATE_FILE = "pone.0160333.s001.xlsx"
WOODGATE_COLUMNS = {"Bee": "bee", "Flight no": "flight", "Date": "date", "Time": "time",
                    "Flight duration": "flight_duration", "Time in flight": "time_in_flight",
                    "Flight distance": "flight_distance", "Maximum distance": "max_distance",
                    "Digressiveness": "digressiveness", "Exp": "exp"}


def woodgate_flights(raw: pd.DataFrame) -> pd.DataFrame:
    """Renombra columnas y agrega `day` (fecha) y `t` (salida, s desde medianoche)."""
    d = raw.rename(columns=WOODGATE_COLUMNS)[list(WOODGATE_COLUMNS.values())].copy()
    d["day"] = pd.to_datetime(d.date).dt.date
    tt = pd.to_datetime(d.time.astype(str), format="%H:%M:%S")
    d["t"] = tt.dt.hour * 3600 + tt.dt.minute * 60 + tt.dt.second
    return d.sort_values(["bee", "day", "t"]).reset_index(drop=True)


def woodgate_cycles(flights: pd.DataFrame, max_interval: Optional[float] = None,
                    max_rel: Optional[float] = None) -> pd.DataFrame:
    """Intervalos entre salidas consecutivas de la misma abeja y el mismo día, con los dos
    vuelos Exp = 1 (`cycle`, s). Se descartan los intervalos mayores que `max_interval` (s)
    o que `max_rel` × la mediana de la abeja (mediana sin filtrar)."""
    f = flights.sort_values(["bee", "day", "t"])
    nxt = f.groupby(["bee", "day"]).shift(-1)
    c = f.assign(cycle=nxt.t - f.t, exp_next=nxt.exp, max_distance_next=nxt.max_distance)
    c = c[c.cycle.notna() & (c.exp == 1) & (c.exp_next == 1)]
    if max_interval is not None:
        c = c[c.cycle <= max_interval]
    if max_rel is not None:
        c = c[c.cycle <= max_rel * c.groupby("bee").cycle.transform("median")]
    return c.reset_index(drop=True)


def cycle_table(cycles: pd.DataFrame, flights: pd.DataFrame) -> dict:
    """Por abeja: n ciclos, T̄_i, CV_W = sd/T̄_i (ddof = 1), CV de la duración de los vuelos
    Exp = 1. Colonia: ANOVA (σ_W², σ_B²) y CV_B = σ_B/T̄."""
    g = cycles.groupby("bee").cycle
    tab = pd.DataFrame({"n_ciclos": g.size(), "T_media_s": g.mean(), "sd_s": g.std(ddof=1)})
    tab["CV_W"] = tab.sd_s / tab.T_media_s
    fe = flights[flights.exp == 1].groupby("bee").flight_duration
    tab["n_vuelos_exp"] = fe.size()
    tab["CV_duracion_vuelo"] = fe.std(ddof=1) / fe.mean()
    a = anova_components(cycles.cycle, cycles.bee) if cycles.bee.nunique() > 1 else {}
    col = {}
    if a:
        col = {"T_media_s": a["T_mean"], "sigma_W_s": float(np.sqrt(a["sigma_W2"])),
               "sigma_B_s": float(np.sqrt(a["sigma_B2"])), "CV_W_colonia": float(np.sqrt(a["sigma_W2"]) / a["T_mean"]),
               "CV_B": float(np.sqrt(a["sigma_B2"]) / a["T_mean"]), "n_ciclos": a["N"], "n_abejas": a["k"]}
    return {"por_abeja": tab, "colonia": col}


def site_changes(flights: pd.DataFrame, ratio: float = 1.5) -> pd.DataFrame:
    """Pares de vuelos Exp = 1 consecutivos (misma abeja y día; ver `woodgate_cycles` sin
    filtro de intervalo): cambio de sitio si max(d₁, d₂)/min(d₁, d₂) > ratio, con d la
    distancia máxima del vuelo. Por abeja: pares, cambios y retención = 1 − cambios/pares."""
    c = woodgate_cycles(flights)
    lo = np.minimum(c.max_distance, c.max_distance_next)
    hi = np.maximum(c.max_distance, c.max_distance_next)
    c = c.assign(cambio=(hi / lo) > ratio)
    g = c.groupby("bee").cambio
    tab = pd.DataFrame({"pares": g.size(), "cambios": g.sum().astype(int)})
    tab.loc["todas"] = tab.sum()
    tab["retencion"] = 1 - tab.cambios / tab.pares
    tab["ratio"] = ratio
    return tab
