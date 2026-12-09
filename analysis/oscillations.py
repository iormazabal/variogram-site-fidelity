"""
oscillations.py

Análisis espectral (FFT) de la señal del MSD, adaptado directamente de
`get_advanced_metrics()` en `Analisis_msd_onthefly_FFT_mejorado.py` (el script
que el usuario compartió). Calcula:

- la amplitud de las oscilaciones al inicio y al final del tramo oscilatorio
  del MSD, y su decaimiento porcentual;
- la frecuencia dominante (pico más alto del espectro) y la frecuencia
  promedio (ponderada por amplitud entre todos los picos detectados), junto
  con sus periodos asociados.

`compute_oscillation_metrics` corre sobre UNA réplica (recibe ya el tramo
oscilatorio del MSD, es decir, msd[t_break:]). `oscillation_metrics_ensemble`
la corre en cada réplica por separado, usando el t_break de ESA réplica (no un
t_break promedio), y promedia los resultados entre réplicas — misma lógica de
Categoría B que usamos para gamma1/gamma2.
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq
from scipy.signal import find_peaks

from .io import Replica
from .temporal_func import fixed_window_msd
from .aggregate import aggregate_scalars


def compute_oscillation_metrics(msd_signal: np.ndarray, dt: float = 1.0) -> dict:
    """
    Métricas espectrales de una señal de MSD ya recortada a su tramo
    oscilatorio (después de t_break). Ver docstring del módulo.
    """
    msd_signal = np.asarray(msd_signal, dtype=float)
    n = len(msd_signal)
    slice_size = n // 5

    seg_ini = msd_signal[:slice_size]
    seg_fin = msd_signal[-slice_size:]

    def calc_amp_avg_and_std(segment):
        pks, _ = find_peaks(segment)
        vls, _ = find_peaks(-segment)
        if len(pks) > 0 and len(vls) > 0:
            amp_media = np.mean(segment[pks]) - np.mean(segment[vls])
            amp_std = np.sqrt(np.var(segment[pks]) + np.var(segment[vls]))
            return amp_media, amp_std
        # Sin picos/valles claros: estimación teórica de amplitud (proceso
        # oscilatorio ~ senoidal con ruido: A = sqrt(2)*std)
        amp_teorica = np.sqrt(2) * np.std(segment)
        return amp_teorica, np.std(segment) * 0.1

    amp_ini, amp_ini_std = calc_amp_avg_and_std(seg_ini)
    amp_fin, amp_fin_std = calc_amp_avg_and_std(seg_fin)

    decaimiento = (1 - amp_fin / amp_ini) * 100 if amp_ini > 0 else 0.0

    sig_detrend = msd_signal - np.mean(msd_signal)
    yf = fft(sig_detrend)
    xf = fftfreq(n, dt)[: n // 2]

    amplitude_spectrum = 2.0 / n * np.abs(yf[: n // 2])

    umbral = 0.3 * np.max(amplitude_spectrum) if np.max(amplitude_spectrum) > 0 else 0
    picos_f, _ = find_peaks(amplitude_spectrum, height=umbral)

    if len(picos_f) > 0:
        f_dom = xf[picos_f[np.argmax(amplitude_spectrum[picos_f])]]
        f_prom = np.average(xf[picos_f], weights=amplitude_spectrum[picos_f])
        f_std = np.sqrt(
            np.average((xf[picos_f] - f_prom) ** 2, weights=amplitude_spectrum[picos_f])
        )
    else:
        f_dom = xf[np.argmax(amplitude_spectrum)] if len(amplitude_spectrum) > 0 else 0.0
        f_prom = f_dom
        f_std = 0.0

    T_prom = 1 / f_prom if f_prom > 0 else np.nan
    T_std = f_std / (f_prom**2) if f_prom > 0 else np.nan

    return {
        "f_dom": float(f_dom),
        "f_prom": float(f_prom),
        "f_std": float(f_std),
        "T_prom": float(T_prom),
        "T_std": float(T_std),
        "amp_ini": float(amp_ini),
        "amp_ini_std": float(amp_ini_std),
        "amp_fin": float(amp_fin),
        "amp_fin_std": float(amp_fin_std),
        "decaimiento": float(decaimiento),
        "xf": xf,
        "powers": amplitude_spectrum,
        "n_points": n,
    }


def oscillation_metrics_ensemble(
    replicas: List[Replica],
    msd_result: dict,
    window: int,
    max_steps: int,
    min_points: int = 10,
) -> dict:
    """
    Para cada réplica, recorta el MSD en su propio tramo oscilatorio (usando
    el t_break DE ESA réplica, calculado en `msd_ensemble_analysis`) y corre
    `compute_oscillation_metrics` -- SOLO para las réplicas donde el ajuste
    previo (`fit_msd_regimes_with_fallback`) efectivamente detectó una
    oscilación (`used_oscillation_detection=True`). Las réplicas que cayeron
    al ajuste de respaldo (sin oscilación detectada) se excluyen del
    promedio: incluirlas mezclaría espectros de una oscilación real con
    "espectros" calculados sobre una señal que nunca tuvo un ciclo que medir,
    lo que puede producir estadísticas sin sentido (ej. decaimientos de
    amplitud absurdos, de cientos o miles de %).
    """
    per_replica_fits = msd_result["per_replica_fits"]
    per_replica_metrics = []
    per_replica_spectra = {}
    n_skipped = 0
    n_no_oscillation = 0

    for rep, fit in zip(replicas, per_replica_fits):
        if not fit.get("used_oscillation_detection", False):
            n_no_oscillation += 1
            continue

        msd = fixed_window_msd(rep.all_positions, window=window, max_steps=max_steps, bee=None)[1:]
        t_break = int(round(fit["t_break"]))
        msd_osc = msd[t_break:]

        if len(msd_osc) < min_points:
            n_skipped += 1
            continue

        metrics = compute_oscillation_metrics(msd_osc)
        # xf/powers son el espectro completo (arreglos largos): se guardan
        # aparte, indexados por réplica, para no inflar la tabla resumen
        # (que debe poder guardarse como .csv sin arrastrar arreglos enteros
        # dentro de una celda).
        per_replica_spectra[rep.replica_id] = {
            "xf": metrics.pop("xf"),
            "powers": metrics.pop("powers"),
        }
        metrics["replica_id"] = rep.replica_id
        per_replica_metrics.append(metrics)

    if not per_replica_metrics:
        return {
            "n_replicas_used": 0,
            "n_replicas_skipped": n_skipped,
            "n_no_oscillation": n_no_oscillation,
            "per_replica": pd.DataFrame(),
            "per_replica_spectra": per_replica_spectra,
            "aggregated": None,
        }

    df = pd.DataFrame(per_replica_metrics)
    aggregated = {
        col: aggregate_scalars(df[col].to_numpy())
        for col in ["f_dom", "f_prom", "T_prom", "amp_ini", "amp_fin", "decaimiento"]
    }

    return {
        "n_replicas_used": len(per_replica_metrics),
        "n_replicas_skipped": n_skipped,
        "n_no_oscillation": n_no_oscillation,
        "per_replica": df,
        "per_replica_spectra": per_replica_spectra,
        "aggregated": aggregated,
    }


def plot_oscillation_spectrum(osc_metrics: dict, save_path=None):
    """
    Periodograma (espectro de amplitud) del tramo oscilatorio del MSD de UNA
    réplica, con la frecuencia dominante marcada.
    """
    import matplotlib.pyplot as plt
    from pathlib import Path as _Path

    xf = osc_metrics["xf"]
    powers = osc_metrics["powers"]
    f_dom = osc_metrics["f_dom"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xf, powers, lw=1.3, color="C0")
    ax.axvline(f_dom, color="C1", linestyle="--", lw=1.5, label=rf"$f_{{\mathrm{{dom}}}}={f_dom:.4f}$")
    ax.set_xlabel("Frecuencia")
    ax.set_ylabel("Amplitud")
    ax.set_title("Periodograma del MSD (tramo oscilatorio, réplica ilustrativa)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    if save_path is not None:
        save_path = _Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
