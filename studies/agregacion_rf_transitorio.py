"""
agregacion_rf_transitorio.py — análisis transitorio de Rf: desde t = 0 hasta el agotamiento total, con `analysis/transitorio.py`. Todas las
cifras de Rf son **descriptivas**: medias con IC 95 % de t entre réplicas y, entre
niveles, diferencias (Welch) o cocientes (log-Welch) con su IC, sin prueba de hipótesis.

Lee en solo lectura, por réplica de Rf (tanda 1): `_ciclos.parquet`, `_eventos.parquet` y, del
`.npz`, `memoria_por_paso` y `entregado_acumulado` (no decodifica las posiciones).

Salida (outputs/<dataset>/agregacion/): `rf_transitorio_por_replica.csv`, `rf_transitorio_resumen.csv`,
`rf_transitorio_comparaciones.csv`, `rf_transitorio_fases.csv`, `rf_transitorio_bloques.csv`,
`rf_transitorio_log.txt` y `fig_rf_transitorio.png`.

Uso:  python studies/agregacion_rf_transitorio.py --dataset prod_v2.1 [--workers 6]
"""

import argparse
import json
import sys
from multiprocessing import get_context

# procesos con "spawn" en todas las plataformas: el método con que se produjeron los resultados (macOS) y sin el
# riesgo de bloqueo de "fork" en un proceso con varios hilos (Linux)
Pool = get_context("spawn").Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paths  # noqa: E402
from analysis import agregacion as ag  # noqa: E402
from analysis.transitorio import resumen_rf  # noqa: E402

ESC = ("Rf-I0", "Rf-I1", "Rf-I2")
MODOS = ("instant", "incremental")
COLS = ["bee", "start", "end", "result", "start_state", "target_patch", "forage_patch", "load"]
B = 250
MET = ["t_agot_total", "t_agot_1", "t_agot_2", "t_agot_3", "t_agot_4", "separacion_agot", "hueco_1_2", "hueco_max",
       "frac_separacion", "primero_descubierto_primero_agotado", "spearman_desc_agot",
       "memoria_max_frac", "entregado_t1", "entregado_total", "frac_stock_entregado",
       "frac_informados_transitorio", "q_mismo_parche_transitorio", "lambda_P_transitorio",
       "frac_con_parche_transitorio",
       *[f"{m}_fase{j}" for j in range(4) for m in ("frac_informados", "q_mismo_parche", "lambda_P")],
       "n_bloques"]


def tareas(dataset):
    man = json.loads((paths.dataset_dir(dataset) / f"plan_{dataset}.json").read_text())["tareas"]
    return [t for t in man if t["escenario"] in ESC]


def una(job):
    raw, cache, t = job
    r = raw / t["ruta"]
    trips = pd.read_parquet(r.with_name(r.stem + "_ciclos.parquet"), columns=COLS)
    ev = pd.read_parquet(r.with_name(r.stem + "_eventos.parquet"))
    with np.load(r) as z:
        mem, ent = z["memoria_por_paso"], z["entregado_acumulado"]
        centros = [tuple(map(int, c)) for c in z["patches_centers"]]
    out = resumen_rf(trips, ev, mem, ent, centros, t["n_bees"], t["config"]["patch_resources"], B)
    key = f"{t['grupo']}__{t['escenario']}__r{t['replica']}"
    row = {"key": key, "modo": t["modo"], "esc": t["escenario"], "rep": t["replica"], "seed": t["seed"],
           **{k: v for k, v in out.items() if k not in ("bloques", "fases")},
           "n_bloques": len(out["bloques"])}
    bl = out["bloques"].assign(key=key, modo=t["modo"], esc=t["escenario"], rep=t["replica"])
    fa = out["fases"].assign(key=key, modo=t["modo"], esc=t["escenario"], rep=t["replica"])
    return row, bl, fa


def resumen(rep):
    rows = []
    for (modo, e), g in rep.groupby(["modo", "esc"], sort=False):
        for m in MET:
            if m not in g:
                continue
            r = ag.ic_media(g[m].astype(float))
            rows.append({"modo": modo, "esc": e, "metrica": m, **r, "ic95_inf": r["media"] - r["semiancho"],
                         "ic95_sup": r["media"] + r["semiancho"], "min": float(g[m].astype(float).min()),
                         "max": float(g[m].astype(float).max())})
    return pd.DataFrame(rows)


COCIENTES = ("t_agot_total", "t_agot_1", "separacion_agot")
DIFERENCIAS = ("frac_stock_entregado", "q_mismo_parche_transitorio", "lambda_P_transitorio",
               "frac_informados_transitorio", "frac_separacion")


def comparaciones(rep):
    rows = []
    for modo in MODOS:
        for a, b in (("Rf-I2", "Rf-I1"), ("Rf-I1", "Rf-I0"), ("Rf-I2", "Rf-I0")):
            x = rep[(rep.modo == modo) & (rep.esc == a)]
            y = rep[(rep.modo == modo) & (rep.esc == b)]
            for m in COCIENTES:
                r = ag.log_welch(x[m], y[m])
                rows.append({"modo": modo, "comparacion": f"{a} / {b}", "metrica": m, "tipo": "cociente (log-Welch)",
                             "estimacion": r["estadistico"], "ic95_inf": r["ic_inf"], "ic95_sup": r["ic_sup"],
                             "n": f"{len(x)} y {len(y)}", "rol": "descriptivo (decisión 25 b)"})
            for m in DIFERENCIAS:
                r = ag.welch(x[m], y[m])
                rows.append({"modo": modo, "comparacion": f"{a} − {b}", "metrica": m, "tipo": "diferencia (Welch)",
                             "estimacion": r["estadistico"], "ic95_inf": r["ic_inf"], "ic95_sup": r["ic_sup"],
                             "n": f"{len(x)} y {len(y)}", "rol": "descriptivo (decisión 25 b)"})
    return pd.DataFrame(rows)


def figura(rep, bl, out):
    from studies.agregacion_produccion import C_MODO, _plt
    plt = _plt()
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(2, 2, figsize=(8, 6.4))
    for i, modo in enumerate(MODOS):
        ax = axs[i, 0]
        for e, ls in (("Rf-I1", "-"), ("Rf-I2", "--")):
            for m, col in (("q_mismo_parche", C_MODO[modo]), ("frac_informados", "#1baf7a"), ("lambda_P", "#52514e")):
                g = bl[(bl.modo == modo) & (bl.esc == e)]
                grid = np.arange(0, 7001, 50)
                cur = [np.interp(grid, h.t_centro, h[m], right=np.nan) for _, h in g.groupby("key")]
                ax.plot(grid, np.nanmean(cur, axis=0), ls=ls, color=col, lw=1.4,
                        label=f"{ {'q_mismo_parche': 'q', 'frac_informados': 'informados', 'lambda_P': 'λ_P'}[m]}, {e}")
        ax.set_xlabel("t (centro del bloque de 250 viajes)")
        ax.set_title(f"Bloques de viajes hasta el agotamiento total, {modo}", fontsize=8.5)
        ax.set_ylim(-0.1, 1.05)
        if i == 0:
            ax.legend(fontsize=6.5, frameon=False, ncol=2)
        ax = axs[i, 1]
        for k, e in enumerate(("Rf-I1", "Rf-I2")):
            g = rep[(rep.modo == modo) & (rep.esc == e)]
            for j in range(1, 5):
                x = j + (k - 0.5) * 0.3 + rng.uniform(-0.06, 0.06, len(g))
                ax.plot(x, g[f"t_agot_{j}"], "o", ms=3, color=C_MODO[modo] if e == "Rf-I2" else "#1baf7a", alpha=0.8,
                        label=e if j == 1 else None)
        ax.set_xticks(range(1, 5), ["1.º", "2.º", "3.º", "4.º"])
        ax.set_xlabel("orden de agotamiento")
        ax.set_ylabel("t de agotamiento")
        ax.set_title(f"Cascada de agotamientos, {modo}", fontsize=8.5)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Rf, fase transitoria (t = 0 hasta el agotamiento total; tanda 1). Todas las cifras son descriptivas",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_rf_transitorio.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prod_v2.1")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    raw = paths.dataset_dir(a.dataset)
    cache = paths.output_dir(a.dataset, "analisis") / "por_replica"
    out = paths.output_dir(a.dataset, "agregacion")
    with Pool(a.workers) as pool:
        res = pool.map(una, [(raw, cache, t) for t in tareas(a.dataset)])
    rep = pd.DataFrame([r[0] for r in res])
    bl = pd.concat([r[1] for r in res], ignore_index=True)
    fa = pd.concat([r[2] for r in res], ignore_index=True)
    rep.to_csv(out / "rf_transitorio_por_replica.csv", index=False)
    bl.to_csv(out / "rf_transitorio_bloques.csv", index=False)
    fa.to_csv(out / "rf_transitorio_fases.csv", index=False)
    rs = resumen(rep)
    rs.to_csv(out / "rf_transitorio_resumen.csv", index=False)
    cm = comparaciones(rep)
    cm.to_csv(out / "rf_transitorio_comparaciones.csv", index=False)
    figura(rep, bl, out)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    chk = [f"réplicas: {len(rep)}; todos los parches agotados: {int(rep.todos_agotados.sum())}/{len(rep)}; "
           f"un solo agotamiento por parche: {int((rep.n_agot_max_parche == 1).sum())}/{len(rep)}"]
    piv = rs.pivot_table(index="metrica", columns=["modo", "esc"], values="media", sort=False)
    log = [f"Rf transitorio ({a.dataset}, tanda 1). Descriptivo (decisión 25).", *chk, "",
           "Medias entre réplicas:", piv.round(4).to_string(), "", "Resumen con IC 95 %:",
           rs.round(4).to_string(index=False), "", "Comparaciones entre niveles (descriptivas):",
           cm.round(4).to_string(index=False)]
    (out / "rf_transitorio_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(chk))
    print(f"tablas y figura en {out}")


if __name__ == "__main__":
    main()
