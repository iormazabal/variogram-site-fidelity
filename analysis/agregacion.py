"""
agregacion.py — estadística entre réplicas de la producción v2.1. Funciones puras sobre los resúmenes por
corrida; la carga de la caché y las tablas van en `studies/agregacion_produccion.py`.

Reglas: la unidad de replicación es la corrida; α = 0.05 bilateral; Holm sobre
los dos modos en el contraste principal de cada hipótesis; secundarios confirmatorios jerárquicos
(solo si el principal se rechazó en ese modo, con Holm dentro de la familia); exploratorios sin
corrección; Mann–Whitney exacta cuando un grupo tiene varianza nula (Welch de respaldo);
log-Welch para los cocientes.

- `ic_media`, `cota80`, `criterio_semianchura`, `n_necesario`: criterio de precisión de la
  la regla de precisión (semianchura del IC 95 % < 5 % de la media, o < 0.05 en los índices acotados, con
  la cota del 80 % de s) y réplicas que faltarían;
- `criterio_cociente`: lo mismo para un cociente con grupos independientes (escala logarítmica);
- `welch`, `log_welch`, `t_una`, `mann_whitney`, `tost_una`, `tost_dos`: pruebas;
- `holm`, `jerarquico`: corrección por comparaciones múltiples;
- `cruce_bloques`: t_q de una serie por bloques de viajes (`studies/wp9_transicion.py`).
"""

from math import comb

import numpy as np
from scipy import stats

ALFA = 0.05
EPS_REL = 0.05          # criterio de semianchura: 5 % de |media|
EPS_ABS = 0.05          # ídem en los índices acotados en [0, 1]


def _x(v):
    v = np.asarray(v, float)
    return v[np.isfinite(v)]


# ------------------------------------------------------------------------------- precisión

def ic_media(v, nivel=0.95):
    """Media, sd (ddof = 1), n y semianchura t_{(1+nivel)/2, n−1}·s/√n."""
    x = _x(v)
    n = x.size
    if n < 2:
        return {"media": float(x.mean()) if n else np.nan, "sd": np.nan, "n": n, "semiancho": np.nan}
    s = float(x.std(ddof=1))
    return {"media": float(x.mean()), "sd": s, "n": n,
            "semiancho": float(stats.t.ppf(0.5 + nivel / 2, n - 1) * s / np.sqrt(n))}


def cota80(s, n):
    """Cota superior unilateral del 80 % de σ dado s con n − 1 g.l.: s·√((n − 1)/χ²_{0.20, n−1})."""
    return float(s * np.sqrt((n - 1) / stats.chi2.ppf(0.20, n - 1)))


def n_necesario(s, eps, n_max=100_000):
    """Menor n ≥ 2 con t_{0.975, n−1}·s/√n ≤ eps (s fijo)."""
    if not np.isfinite(s) or not np.isfinite(eps) or eps <= 0:
        return np.nan
    if s == 0:
        return 2
    for n in range(2, n_max + 1):
        if stats.t.ppf(0.975, n - 1) * s / np.sqrt(n) <= eps:
            return n
    return np.inf


def criterio_semianchura(v, acotada):
    """Regla de precisión: con s₈₀ = cota80(s, n), semianchura h₈₀ = t_{0.975, n−1}·s₈₀/√n frente a
    ε = 0.05 (acotada) o 0.05·|media|. `faltan` = n necesario con s₈₀ fijo menos n (≥ 0)."""
    r = ic_media(v)
    n, s = r["n"], r["sd"]
    eps = EPS_ABS if acotada else EPS_REL * abs(r["media"])
    if n < 2 or not np.isfinite(s):
        return {**r, "eps": eps, "s80": np.nan, "semiancho80": np.nan, "cumple": False, "n_necesario": np.nan,
                "faltan": np.nan}
    s80 = cota80(s, n)
    h80 = float(stats.t.ppf(0.975, n - 1) * s80 / np.sqrt(n))
    nn = n_necesario(s80, eps)
    return {**r, "eps": eps, "s80": s80, "semiancho80": h80, "cumple": bool(h80 < eps), "n_necesario": nn,
            "faltan": int(max(0, nn - n)) if np.isfinite(nn) else np.inf}


def _se_gl(s1, n1, s2, n2):
    a, b = s1 ** 2 / n1, s2 ** 2 / n2
    den = (a ** 2 / (n1 - 1) if a else 0.0) + (b ** 2 / (n2 - 1) if b else 0.0)
    return float(np.sqrt(a + b)), (float((a + b) ** 2 / den) if den else np.inf)


def criterio_cociente(num, den, eps=EPS_REL, crecer="num"):
    """Semianchura relativa del cociente de medias geométricas num/den (log-Welch) con la cota
    del 80 % de s en cada grupo: (sup − inf)/(2·cociente) frente a eps. `faltan`: réplicas a
    agregar al grupo `crecer` (el otro queda fijo) para cumplirlo."""
    ln1, ln2 = np.log(_x(num)), np.log(_x(den))
    n1, n2 = ln1.size, ln2.size
    s1, s2 = cota80(ln1.std(ddof=1), n1), cota80(ln2.std(ddof=1), n2)
    q = float(np.exp(ln1.mean() - ln2.mean()))

    def rel(m1, m2):
        se, gl = _se_gl(s1, m1, s2, m2)
        h = stats.t.ppf(0.975, min(gl, 1e7)) * se
        return float((np.exp(h) - np.exp(-h)) / 2)

    r0 = rel(n1, n2)
    falt = 0
    if r0 >= eps:
        for k in range(1, 100_000):
            if rel(n1 + k, n2) < eps if crecer == "num" else rel(n1, n2 + k) < eps:
                falt = k
                break
        else:
            falt = np.inf
    return {"cociente": q, "n_num": n1, "n_den": n2, "semiancho_rel80": r0, "eps": eps, "cumple": bool(r0 < eps),
            "faltan": falt, "grupo_a_crecer": crecer}


# ------------------------------------------------------------------------------- pruebas

def welch(a, b):
    """Diferencia de medias a − b, IC 95 % y p bilateral con t de Welch. Con las dos varianzas
    nulas, t no está definido (p = NaN)."""
    x, y = _x(a), _x(b)
    d = float(x.mean() - y.mean())
    se, gl = _se_gl(x.std(ddof=1), x.size, y.std(ddof=1), y.size)
    if se == 0:
        return {"estadistico": d, "ic_inf": d, "ic_sup": d, "t": np.nan, "gl": np.nan, "p": np.nan}
    t = d / se
    gl_ = min(gl, 1e7)
    h = stats.t.ppf(0.975, gl_) * se
    return {"estadistico": d, "ic_inf": d - h, "ic_sup": d + h, "t": float(t), "gl": float(gl),
            "p": float(2 * stats.t.sf(abs(t), gl_))}


def log_welch(num, den):
    """Cociente de medias geométricas num/den, IC 95 % (exponencial del IC de Welch de la
    diferencia de medias de ln x) y p bilateral de H₀: cociente = 1."""
    r = welch(np.log(_x(num)), np.log(_x(den)))
    return {"estadistico": float(np.exp(r["estadistico"])), "ic_inf": float(np.exp(r["ic_inf"])),
            "ic_sup": float(np.exp(r["ic_sup"])), "t": r["t"], "gl": r["gl"], "p": r["p"],
            "dif_log": r["estadistico"]}


def t_una(v, mu0=0.0):
    """Media − mu0, IC 95 % y p bilateral (t de una muestra)."""
    x = _x(v)
    n = x.size
    d = float(x.mean() - mu0)
    s = float(x.std(ddof=1))
    if s == 0:
        return {"estadistico": d, "ic_inf": d, "ic_sup": d, "t": np.nan, "gl": n - 1, "p": np.nan}
    se = s / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    return {"estadistico": d, "ic_inf": d - h, "ic_sup": d + h, "t": d / se, "gl": n - 1,
            "p": float(2 * stats.t.sf(abs(d / se), n - 1))}


def mann_whitney(a, b):
    """Mann–Whitney bilateral. Separación completa (todos los a por encima, o por debajo, de
    todos los b): p exacto = 2/C(n₁ + n₂, n₁), válido aunque haya empates dentro de un grupo
    (la partición extrema es única). Sin empates: distribución exacta de scipy. Con empates
    entre grupos y sin separación: aproximación normal con corrección por empates. Con empates
    dentro del grupo extremo, la partición opuesta no es alcanzable y el p exacto por
    permutación es 1/C: el 2/C de la versión anterior es conservador."""
    x, y = _x(a), _x(b)
    n1, n2 = x.size, y.size
    U = float(stats.mannwhitneyu(x, y, method="asymptotic").statistic)
    if x.min() > y.max() or x.max() < y.min():
        return {"U": U, "p": float(min(1.0, 2 / comb(n1 + n2, n1))), "metodo": "exacta (separación completa)"}
    allv = np.r_[x, y]
    if np.unique(allv).size == allv.size:
        return {"U": U, "p": float(stats.mannwhitneyu(x, y, method="exact").pvalue), "metodo": "exacta"}
    return {"U": U, "p": float(stats.mannwhitneyu(x, y, method="asymptotic").pvalue),
            "metodo": "asintótica con empates"}


def _tost(d, se, gl, margen):
    """TOST: p = máx de las dos pruebas unilaterales; IC 90 %. Con se = 0, p = 0 si |d| < margen."""
    if se == 0:
        p = 0.0 if abs(d) < margen else 1.0
        return {"estadistico": d, "ic90_inf": d, "ic90_sup": d, "p": p, "gl": gl}
    gl_ = min(gl, 1e7)
    p1 = stats.t.sf((d + margen) / se, gl_)          # H₀: d ≤ −margen
    p2 = stats.t.cdf((d - margen) / se, gl_)         # H₀: d ≥ +margen
    h = stats.t.ppf(0.95, gl_) * se
    return {"estadistico": d, "ic90_inf": d - h, "ic90_sup": d + h, "p": float(max(p1, p2)), "gl": float(gl)}


def tost_una(v, margen, centro=0.0):
    """Equivalencia de la media con `centro` dentro de ±margen (TOST de una muestra)."""
    x = _x(v)
    n = x.size
    r = _tost(float(x.mean() - centro), float(x.std(ddof=1) / np.sqrt(n)), n - 1, margen)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    r.update({"ic_inf": r["estadistico"] - h, "ic_sup": r["estadistico"] + h, "margen": margen})
    return r


def tost_dos(a, b, margen):
    """Equivalencia de la diferencia de medias a − b dentro de ±margen (TOST de Welch)."""
    x, y = _x(a), _x(b)
    se, gl = _se_gl(x.std(ddof=1), x.size, y.std(ddof=1), y.size)
    r = _tost(float(x.mean() - y.mean()), se, gl, margen)
    h = stats.t.ppf(0.975, min(gl, 1e7)) * se
    r.update({"ic_inf": r["estadistico"] - h, "ic_sup": r["estadistico"] + h, "margen": margen})
    return r


# ------------------------------------------------------------------------------- multiplicidad

def holm(p):
    """p ajustados de Holm (Holm 1979), con la monotonía impuesta; NaN se ignora."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = ok.size
    if not m:
        return out
    o = ok[np.argsort(p[ok], kind="stable")]
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out[o] = adj
    return out


def jerarquico(p_secundarios, principal_rechazado):
    """Secundarios confirmatorios (gatekeeping): Holm dentro de la familia solo si el principal
    se rechazó; si no, no se prueban (p ajustado = NaN, decisión 'no probado')."""
    p = np.asarray(p_secundarios, float)
    if not principal_rechazado:
        return np.full(p.shape, np.nan)
    return holm(p)


# ------------------------------------------------------------------------------- transición

def cruce_bloques(tc, v, final, q):
    """Primer centro de bloque en que la medida recorre una fracción q del camino entre el
    primer bloque y el valor final (= `studies/wp9_transicion._cruce`, la definición del
    piloto con la que se fijó el margen de la ventaja de la pizarra en t₅₀)."""
    tc, v = np.asarray(tc, float), np.asarray(v, float)
    v0 = v[0]
    meta = v0 + q * (final - v0)
    i = np.flatnonzero((v - meta) * np.sign(final - v0) >= 0)
    return float(tc[i[0]]) if i.size else np.nan
