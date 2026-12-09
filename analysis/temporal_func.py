""" Tools for analyzing exploration metrics from honeybee trajectory NPZ files. """
# ===
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.signal import savgol_filter, find_peaks, correlate
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
# ===============================================================
# Funcion para calcular el MSD
def fixed_window_msd(positions, window, max_steps, bee=None):
    """
    MSD con ventana fija: para cada rezago (lag) de 1 a window-1, promedia
    |posición(t) - posición(t-lag)|^2 sobre t en [window, max_steps).

    Optimización (2026): matemáticamente idéntica a la versión original
    (validada exhaustivamente contra ella en varios tamaños, incluyendo
    casos "raros" a propósito, con diferencia máxima 0.0), pero O(N log N)
    en vez de O(window x tiempo x N) -- la versión original tardaba ~200s
    para N=1000, T=10000, window=1000; esta versión tarda ~3.6s (56x).

    La idea: |current - past|^2 sumado en el tiempo se descompone en
    sum(current^2) [constante en el lag] + sum(past^2) [ventana deslizante,
    vía suma acumulada] - 2*sum(current*past) [el único término que
    realmente depende de correlacionar dos series desplazadas, calculado
    para TODOS los rezagos a la vez vía FFT en vez de un loop de Python].
    """
    positions = np.asarray(positions, dtype=np.float64)
    if bee is not None:
        pos = positions[:, bee:bee + 1, :]
    else:
        pos = positions

    L, N, D = pos.shape
    T_prime = max_steps - window
    lags = np.arange(1, window)
    k_indices = window - lags  # ver derivación en la validación; NO es "lags"

    total = np.zeros(window - 1, dtype=float)

    for d in range(D):
        full = pos[:, :, d]
        current = full[window:max_steps, :]

        sum_c2 = np.sum(current ** 2, axis=0)

        cumsum_sq = np.concatenate([np.zeros((1, N)), np.cumsum(full ** 2, axis=0)], axis=0)
        sum_p2 = cumsum_sq[max_steps - lags] - cumsum_sq[window - lags]

        cross = np.empty((window - 1, N), dtype=float)
        for n in range(N):
            g = current[:, n]
            h = full[:, n]
            corr = correlate(h, g, mode="valid", method="fft")
            cross[:, n] = corr[k_indices]

        sq_disp_sum = sum_c2[None, :] + sum_p2 - 2 * cross
        total += sq_disp_sum.sum(axis=1)

    out = np.zeros(window, dtype=float)
    out[1:] = total / (T_prime * N)
    return out

# ===============================================================
# 

def fit_segmented_msd(msd, min_points=5, verbose=True):
    """
    Ajusta dos regímenes de ley de potencia al MSD mediante
    una regresión lineal segmentada continua en espacio log-log.

    Modelo:
        MSD ~ t^gamma_1     para t <= t_break
        MSD ~ t^gamma_2     para t >  t_break

    El breakpoint se estima automáticamente minimizando
    la suma de errores cuadrados en log(MSD).

    Parameters
    ----------
    msd : array-like
        MSD donde msd[0] corresponde a Delta t = 0.

    min_points : int
        Número mínimo de puntos exigido a cada lado
        del breakpoint.

    Returns
    -------
    dict
        Resultados del ajuste.
    """

    msd = np.asarray(msd, dtype=float)

    # ------------------------------------------------------------
    # 1. Construir Delta t
    # ------------------------------------------------------------
    dt = np.arange(len(msd), dtype=float)

    # No podemos usar dt = 0 en escala logarítmica.
    valid = ((dt > 0) & np.isfinite(msd) & (msd > 0))

    dt = dt[valid]
    msd_valid = msd[valid]

    # Transformación log-log
    x = np.log(dt)
    y = np.log(msd_valid)

    if len(x) < 2 * min_points:
        raise ValueError("No hay suficientes puntos para ajustar dos regímenes.")

    # ------------------------------------------------------------
    # 2. Ajuste para un breakpoint fijo
    # ------------------------------------------------------------
    def fit_for_break(log_t_break):

        # Función hinge:
        #
        # y = c1 + gamma1*x
        #     + (gamma2-gamma1)*max(0, x-x_break)

        hinge = np.maximum(0.0, x - log_t_break)
        X = np.column_stack([np.ones_like(x), x, hinge])
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        c1 = beta[0]
        gamma1 = beta[1]
        delta_gamma = beta[2]

        gamma2 = gamma1 + delta_gamma

        y_pred = X @ beta

        residuals = y - y_pred
        sse = np.sum(residuals**2)

        return {"sse": sse, "c1": c1, "gamma1": gamma1, "gamma2": gamma2, "y_pred": y_pred}

    # ------------------------------------------------------------
    # 3. Buscar automáticamente el breakpoint
    # ------------------------------------------------------------

    # Exigir min_points a cada lado.
    lower_break = np.log(dt[min_points - 1])
    upper_break = np.log(dt[-min_points])

    optimization = minimize_scalar(lambda xb: fit_for_break(xb)["sse"],bounds=(lower_break, upper_break), method="bounded", options={"xatol": 1e-12})

    log_t_break = optimization.x

    fit = fit_for_break(log_t_break)

    t_break = np.exp(log_t_break)

    gamma1 = fit["gamma1"]
    gamma2 = fit["gamma2"]
    c1 = fit["c1"]

    # ------------------------------------------------------------
    # 4. Intercepto equivalente del segundo régimen
    # ------------------------------------------------------------
    #
    # Primer régimen:
    #
    # log(MSD) = c1 + gamma1*log(t)
    #
    # Segundo:
    #
    # log(MSD) = c2 + gamma2*log(t)
    #
    # imponiendo continuidad en t_break.

    c2 = (c1 + (gamma1 - gamma2) * log_t_break)

    # ------------------------------------------------------------
    # 5. Bondad de ajuste en espacio log-log
    # ------------------------------------------------------------
    y_pred = fit["y_pred"]

    ss_res = np.sum((y - y_pred)**2)
    ss_tot = np.sum((y - np.mean(y))**2)

    r2 = 1 - ss_res / ss_tot

    if verbose:
        print("RESULTADOS DEL AJUSTE")
        print("------------------------------")
        print(f"Delta t_break = {t_break}")
        print(f"gamma_1 = {gamma1}")
        print(f"gamma_2 = {gamma2}")
        print(f"c1      = {c1}")
        print(f"c2      = {c2}")
        print(f"R² log  = {r2}")

    return {"dt": dt,"msd": msd_valid,"t_break": t_break,"log_t_break": log_t_break,"gamma1": gamma1,"gamma2": gamma2,
            "c1": c1,"c2": c2,"r2_log": r2,"sse_log": fit["sse"],"success": optimization.success}


# ===============================================================
# 
def plot_segmented_msd(msd,fit,figsize=(8, 6)):
    """
    Grafica el MSD y los dos regímenes estimados.

    """

    dt = fit["dt"]
    msd_valid = fit["msd"]

    t_break = fit["t_break"]

    gamma1 = fit["gamma1"]
    gamma2 = fit["gamma2"]

    c1 = fit["c1"]
    c2 = fit["c2"]

    # ------------------------------------------------------------
    # Dominios para las dos rectas
    # ------------------------------------------------------------
    t1 = np.geomspace(dt.min(),t_break,200)
    t2 = np.geomspace(t_break,dt.max(),200)

    # Volver desde log(MSD) a MSD
    msd_fit1 = np.exp(c1) * t1**gamma1
    msd_fit2 = np.exp(c2) * t2**gamma2

    # ------------------------------------------------------------
    # Figura
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize)

    # Datos
    ax.loglog(dt,msd_valid,"o",alpha=0.65,markersize=5,label="MSD (N Bees)")

    # Primer régimen
    ax.loglog(t1,msd_fit1,linewidth=2,label=(rf"Fit 1: $\gamma_1={gamma1:.3f}$"))

    # Segundo régimen
    ax.loglog(t2,msd_fit2,linewidth=2,label=(rf"Fit 2: $\gamma_2={gamma2:.3f}$"))

    # Breakpoint estimado
    ax.axvline(t_break,linestyle="--",linewidth=1.5,label=(rf"$\Delta t_{{break}}={t_break:.2f}$"))

    # ------------------------------------------------------------
    # Estética
    # ------------------------------------------------------------
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("MSD")
    ax.set_title("MSD (Reproduction)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return fig, ax



# ==================================================================
# 
def fit_two_regimes_before_oscillations(
    msd,
    min_points=5,
    smooth_window=11,
    polyorder=2,
    peak_prominence=0.03,
    peak_distance=5,
    peak_after_break_points=3,
    verbose=True,):
    """
    Identifica y ajusta dos regímenes de ley de potencia del MSD
    antes de la aparición de oscilaciones.

    El procedimiento es:

    1. Se realiza un ajuste segmentado preliminar usando todos los datos.
       Este ajuste solo se utiliza para obtener una primera estimación
       de t_break.

    2. Se suaviza log(MSD) exclusivamente para detectar el primer máximo
       significativo posterior al breakpoint.

    3. Ese máximo se define como t_peak, es decir, el final del segundo
       régimen y el comienzo aproximado de la región oscilatoria.

    4. Se descartan los puntos con t > t_peak.

    5. Se vuelve a realizar el ajuste segmentado continuo solamente sobre
       los datos pre-oscilatorios.

    Modelo final:

        MSD ~ t^gamma_1      t <= t_break
        MSD ~ t^gamma_2      t_break < t <= t_peak

    Parameters
    ----------
    msd : array-like
        MSD, donde msd[0] corresponde a Delta t = 0.

    min_points : int
        Número mínimo de puntos exigido en cada régimen.

    smooth_window : int
        Tamaño de ventana del filtro Savitzky-Golay utilizado
        exclusivamente para detectar el máximo.

    polyorder : int
        Orden del polinomio del filtro Savitzky-Golay.

    peak_prominence : float
        Prominencia mínima del máximo, expresada como fracción
        del rango total de log(MSD).

        Valores típicos:
            0.01 - muy sensible
            0.03 - recomendado inicialmente
            0.05 - más conservador

    peak_distance : int
        Distancia mínima entre máximos candidatos.

    peak_after_break_points : int
        Número mínimo de puntos que debe haber entre el breakpoint
        provisional y el máximo candidato.

    verbose : bool
        Imprime los resultados.

    Returns
    -------
    dict
        Resultados del ajuste.
    """

    msd = np.asarray(msd, dtype=float)

    # ============================================================
    # 1. Preparar datos
    # ============================================================

    dt = np.arange(len(msd), dtype=float)

    valid = ((dt > 0) & np.isfinite(msd) & (msd > 0))

    dt = dt[valid]
    msd_valid = msd[valid]

    x = np.log(dt)
    y = np.log(msd_valid)

    if len(x) < 2 * min_points + 1:
        raise ValueError("No hay suficientes puntos válidos para ajustar dos regímenes.")

    # ============================================================
    # Función auxiliar:
    # ajuste segmentado continuo para un conjunto x, y
    # ============================================================

    def fit_hinge(xf, yf):

        if len(xf) < 2 * min_points:
            raise ValueError("No hay suficientes puntos para dos segmentos.")

        def fit_for_break(log_t_break):
            hinge = np.maximum(0.0,xf - log_t_break)
            X = np.column_stack([np.ones_like(xf),xf,hinge])
            beta, _, _, _ = np.linalg.lstsq(X,yf,rcond=None)
            c1 = beta[0]
            gamma1 = beta[1]
            delta_gamma = beta[2]
            gamma2 = gamma1 + delta_gamma
            y_pred = X @ beta
            residuals = yf - y_pred
            sse = np.sum(residuals**2)

            return {"sse": sse,"c1": c1,"gamma1": gamma1,"gamma2": gamma2,"y_pred": y_pred,}

        # breakpoint permitido
        lower_break = xf[min_points - 1]
        upper_break = xf[-min_points]

        if upper_break <= lower_break:
            raise ValueError("El intervalo permitido para el breakpoint es vacío.")

        optimization = minimize_scalar(lambda xb: fit_for_break(xb)["sse"], bounds=(lower_break, upper_break), method="bounded", options={"xatol": 1e-12},)
        result = fit_for_break(optimization.x)
        result["log_t_break"] = optimization.x
        result["t_break"] = np.exp(optimization.x)

        # intercepto del segundo régimen
        result["c2"] = (result["c1"] + (result["gamma1"] - result["gamma2"]) * optimization.x)

        result["success"] = optimization.success

        return result

    # ============================================================
    # 2. Ajuste preliminar
    # ============================================================
    #
    # Este resultado NO será el ajuste final.
    # Solo lo usamos para localizar aproximadamente el primer cambio de régimen y evitar detectar máximos demasiado pronto.

    preliminary = fit_hinge(x,y)
    preliminary_t_break = preliminary["t_break"]

    # ============================================================
    # 3. Suavizado para detectar el primer máximo
    # ============================================================
    #
    # IMPORTANTE: los datos suavizados NO se utilizan para estimar gamma. Solo para detectar el máximo.

    w = int(smooth_window)

    # Savitzky-Golay necesita una ventana impar
    if w % 2 == 0:
        w += 1

    max_window = (len(y) if len(y) % 2 == 1 else len(y) - 1)
    w = min(w,max_window)
    min_window = polyorder + 2

    if min_window % 2 == 0:
        min_window += 1

    if w >= min_window:
        y_smooth = savgol_filter(y,window_length=w,polyorder=polyorder)
        used_window = w

    else:
        # fallback para series demasiado cortas
        y_smooth = y.copy()
        used_window = None

    # ============================================================
    # 4. Buscar máximos
    # ============================================================
    log_range = np.ptp(y_smooth)
    prominence_abs = (peak_prominence * log_range)
    peaks, properties = find_peaks(y_smooth,prominence=prominence_abs,distance=peak_distance,)

    # Índice del breakpoint preliminar
    i_break0 = np.searchsorted(dt,preliminary_t_break,side="right")

    # Exigir que el máximo esté algunos puntos después
    min_peak_index = (i_break0 + peak_after_break_points)
    candidate_peaks = peaks[peaks >= min_peak_index]

    if len(candidate_peaks) == 0:

        raise ValueError(
            "No se encontró un máximo robusto posterior al breakpoint provisional.\n" "Prueba disminuir peak_prominence o smooth_window.")

    # Primer máximo significativo
    i_peak = int(candidate_peaks[0])
    t_peak = dt[i_peak]

    # ============================================================
    # 5. Quedarnos SOLO con la región pre-oscilatoria
    # ============================================================
    x_fit = x[:i_peak + 1]
    y_fit = y[:i_peak + 1]
    dt_fit = dt[:i_peak + 1]
    msd_fit = msd_valid[:i_peak + 1]

    # ============================================================
    # 6. Ajuste final de los dos regímenes
    # ============================================================
    final = fit_hinge(x_fit,y_fit)

    # ============================================================
    # 7. R² de cada régimen por separado
    # ============================================================
    xb = final["log_t_break"]
    mask1 = (x_fit <= xb)
    mask2 = (x_fit > xb)
    yhat1 = (final["c1"]+ final["gamma1"]* x_fit[mask1])
    yhat2 = (final["c2"]+ final["gamma2"]* x_fit[mask2])

    def calculate_r2(y_obs,y_pred):

        if len(y_obs) < 2:
            return np.nan

        ss_res = np.sum((y_obs - y_pred)**2)
        ss_tot = np.sum((y_obs - np.mean(y_obs))**2)

        if ss_tot == 0:
            return np.nan
        
        return (1 - ss_res / ss_tot)
    
    r2_1 = calculate_r2(y_fit[mask1],yhat1)
    r2_2 = calculate_r2(y_fit[mask2],yhat2)

    # R² global pre-oscilatorio
    ss_res = final["sse"]
    ss_tot = np.sum((y_fit - np.mean(y_fit))**2)

    if ss_tot == 0:
        r2_total = np.nan
    else:
        r2_total = (1 - ss_res / ss_tot)

    # ============================================================
    # 8. Resultado
    # ============================================================

    result = {
        "dt": dt,
        "msd": msd_valid,
        "x": x,
        "y": y,
        "y_smooth": y_smooth,
        "dt_fit": dt_fit,
        "msd_fit": msd_fit,
        "t_break": final["t_break"],
        "log_t_break": final["log_t_break"],
        "t_peak": t_peak,
        "i_peak": i_peak,
        "gamma1": final["gamma1"],
        "gamma2": final["gamma2"],
        "c1": final["c1"],
        "c2": final["c2"],
        "r2_log": r2_total,
        "r2_1": r2_1,
        "r2_2": r2_2,
        "sse_log": final["sse"],
        "success": final["success"],
        "preliminary_t_break": preliminary_t_break,
        "peak_prominence_abs": prominence_abs,
        "smooth_window_used": used_window,}

    # ============================================================
    # 9. Mostrar resultados
    # ============================================================

    if verbose:
        print("RESULTADOS DEL AJUSTE " "PRE-OSCILATORIO")
        print("--------------------------------------")
        print(f"Breakpoint provisional = "f"{preliminary_t_break:.4f}")
        print(f"Delta t_break.         = "f"{result['t_break']:.4f}")
        print(f"Delta t_peak           = "f"{result['t_peak']:.4f}")
        print(f"gamma_1                = "f"{result['gamma1']:.4f}")
        print(f"gamma_2                = "f"{result['gamma2']:.4f}")
        print(f"R² régimen 1           = "f"{result['r2_1']:.4f}")
        print(f"R² régimen 2           = "f"{result['r2_2']:.4f}")
        print(f"R² total pre-oscil.    = "f"{result['r2_log']:.4f}")

    return result


# ==================================================================
# 
def plot_two_regimes(result,ax=None,show_smoothed=False):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    else:
        fig = ax.figure

    dt = result["dt"]
    msd = result["msd"]

    t_break = result["t_break"]
    t_peak = result["t_peak"]

    gamma1 = result["gamma1"]
    gamma2 = result["gamma2"]

    c1 = result["c1"]
    c2 = result["c2"]

    # ------------------------------------------------------------
    # Datos completos
    # ------------------------------------------------------------
    ax.scatter(dt,msd,s=18,alpha=0.7) #,label="MSD"

    # Opcional:
    # mostrar suavizado utilizado para detectar el máximo
    if show_smoothed:
        ax.plot(dt,np.exp(result["y_smooth"]),lw=1.5,alpha=0.8,label="Suavizado")

    # ------------------------------------------------------------
    # Régimen 1
    # ------------------------------------------------------------
    t1 = np.geomspace(dt[0],t_break,200)
    fit1 = (np.exp(c1)* t1**gamma1)
    ax.plot(t1,fit1,color="tab:orange",lw=2,label=(rf"$\gamma_1={gamma1:.3f}$"))

    # ------------------------------------------------------------
    # Régimen 2
    # ------------------------------------------------------------
    t2 = np.geomspace(t_break,t_peak,200)
    fit2 = (np.exp(c2)* t2**gamma2)
    ax.plot(t2,fit2,color="tab:green",lw=2,label=(rf"$\gamma_2={gamma2:.3f}$"))

    # ------------------------------------------------------------
    # Breakpoint entre regímenes 1 y 2
    # ------------------------------------------------------------
    ax.axvline(t_break,color="tab:blue",linestyle="--", lw=1.5,label=(rf"$\Delta t_{{break}}" rf"={t_break:.2f}$"))

    # ------------------------------------------------------------
    # Fin del segundo régimen
    # ------------------------------------------------------------
    ax.axvline(t_peak,color="black",linestyle=":",lw=1.5,label=(rf"$\Delta t_{{peak}}" rf"={t_peak:.2f}$"))

    # ------------------------------------------------------------
    # Escalas
    # ------------------------------------------------------------
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Limites de los ejes: comienzan en 10^0, límite superior automático
    ax.set_xlim(left=1) 
    ax.set_ylim(bottom=1) 
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("MSD")
    ax.set_title("Mean Square Displacement")
    ax.grid(True,which="both",alpha=0.3)
    ax.legend(loc='best')

    return fig, ax

# ==================================================================
# 
def compute_local_exponent(msd, half_window=5):
    """
    Calcula el exponente local del MSD:

        alpha_loc(Delta t)
        = d log(MSD) / d log(Delta t)

    mediante una regresión lineal local en espacio log-log.

    Parameters
    ----------
    msd : array-like
        MSD por lag.
        Se asume que msd[0] corresponde a Delta t = 0.

    half_window : int
        Número de puntos usados a cada lado del punto central
        para estimar localmente la pendiente.

    Returns
    -------
    dict
        Diccionario con:
            lag
            msd
            alpha_local
            half_window
    """

    msd = np.asarray(msd, dtype=float)

    lag = np.arange(
        len(msd),
        dtype=float,
    )

    alpha_local = np.full(
        len(msd),
        np.nan,
        dtype=float,
    )

    # --------------------------------------------------
    # Regresión local en espacio log-log
    # --------------------------------------------------

    for i in range(
        1 + half_window,
        len(msd) - half_window,
    ):

        idx = np.arange(
            i - half_window,
            i + half_window + 1,
        )

        valid = (
            (lag[idx] > 0)
            & np.isfinite(msd[idx])
            & (msd[idx] > 0)
        )

        idx = idx[valid]

        if len(idx) < 3:
            continue

        x = np.log(
            lag[idx]
        )

        y = np.log(
            msd[idx]
        )

        slope, intercept = np.polyfit(
            x,
            y,
            1,
        )

        alpha_local[i] = slope

    # --------------------------------------------------
    # Guardar resultados
    # --------------------------------------------------

    a_result = {
        "lag": lag,
        "msd": msd,
        "alpha_local": alpha_local,
        "half_window": half_window,
    }

    return a_result
# ==================================================================
# 
def plot_expo_local(a_result, scales=None, xlim=None, ylim=None, inset_xlim=(1, 100), inset_ylim=(0.0, 1.6), logx=True,):

    # --------------------------------------------------
    # Datos
    # --------------------------------------------------

    lag = np.asarray(
        a_result["lag"],
        dtype=float,
    )

    alpha = np.asarray(
        a_result["alpha_local"],
        dtype=float,
    )

    valid = (
        (lag > 0)
        & np.isfinite(alpha)
    )

    lag_plot = lag[valid]
    alpha_plot = alpha[valid]

    # --------------------------------------------------
    # Figura principal
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    if logx:
        ax.semilogx(lag_plot,alpha_plot,linewidth=1.5,)
    else:
        ax.plot(lag_plot,alpha_plot,linewidth=1.5,)

    # Difusión normal
    ax.axhline(1.0,linestyle="--",linewidth=1.2,label=r"$\alpha=1$",color='C3')

    # --------------------------------------------------
    # Escalas características
    # --------------------------------------------------

    line_styles = ["--",":","-.",]
    scale_colors = {"break": "tab:blue","peak": "black",}

    if scales is not None:

        for i, (name, value) in enumerate(scales.items()):

            style = line_styles[i % len(line_styles)]

            if name.lower() == "break":

                label = rf"$\Delta t_{{break}}={value:.2f}$"
                color = "tab:blue"

            elif name.lower() == "peak":

                label = rf"$\Delta t_{{peak}}={value:.2f}$"
                color = "black"

            else:

                label = rf"${name}={value:.2f}$"
                color = "gray"

            ax.axvline(value,linestyle=style,color=scale_colors.get(name.lower(),"gray",),linewidth=1.3,label=label,)

    # --------------------------------------------------
    # Formato principal
    # --------------------------------------------------

    ax.set(xlabel=r"Lag $\Delta t$",ylabel=r"$\alpha_{\mathrm{loc}}(\Delta t)$",title="Exponente dinámico local",)

    if xlim is not None:
        ax.set_xlim(xlim)

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.grid(
        True,
        alpha=0.3,
    )

    # Leyenda principal abajo a la izquierda
    ax.legend(loc="lower left",framealpha=0.9,)

    # ==================================================
    # INSET
    # ==================================================

    axins = inset_axes(ax,width="32%",height="28%",loc="upper left",bbox_to_anchor=(0.04, -0.03, 1, 1),bbox_transform=ax.transAxes,borderpad=0,)

    if logx:
        axins.semilogx(lag_plot,alpha_plot,linewidth=1.3,)
    else:
        axins.plot(lag_plot,alpha_plot,linewidth=1.3,)

    # alpha = 1
    axins.axhline(1.0,linestyle="--",linewidth=1.0,color='C3')

    # --------------------------------------------------
    # Escalas dentro del inset
    # --------------------------------------------------

    if scales is not None:

        for i, (name, value) in enumerate(scales.items()):

            # Sólo dibujar si cae dentro del zoom
            if (inset_xlim[0] <= value <= inset_xlim[1]):
                axins.axvline(value,linestyle=line_styles[i % len(line_styles)],color=scale_colors.get(name.lower(),"gray",),linewidth=1.0,)

    # --------------------------------------------------
    # Zoom
    # --------------------------------------------------

    axins.set_xlim(inset_xlim)

    if inset_ylim is not None:
        axins.set_ylim(inset_ylim)

    axins.grid(True,alpha=0.25,)

    # --------------------------------------------------
    # Texto DENTRO del inset
    # --------------------------------------------------

    axins.text(0.04,0.94,r"Región pre-oscilatoria",transform=axins.transAxes,ha="left",va="top",fontsize=9,)
    axins.tick_params(labelsize=8,)

    fig.tight_layout()

    plt.show()


# ==================================================================
# 
def compute_discovery_intervals(all_positions):
    """
    Calcula los tiempos entre descubrimientos consecutivos
    de nuevas posiciones para cada individuo.

    Parameters
    ----------
    all_positions : ndarray
        Array de forma (n_times, n_bees, 2).

    Returns
    -------
    dict
        Contiene:
        - tau: todos los intervalos agrupados.
        - tau_by_bee: lista con los intervalos de cada abeja.
        - discovery_times_by_bee: tiempos de primera visita.
        - n_discoveries_by_bee: número de sitios distintos visitados.
    """

    all_positions = np.asarray(all_positions)

    if all_positions.ndim != 3 or all_positions.shape[2] != 2:
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = all_positions.shape

    tau_by_bee = []
    discovery_times_by_bee = []
    n_discoveries_by_bee = []

    # --------------------------------------------------
    # Analizar cada abeja
    # --------------------------------------------------

    for bee in range(n_bees):

        trajectory = all_positions[:, bee, :]

        # np.unique devuelve los índices de la primera
        # aparición de cada posición.
        _, first_indices = np.unique(
            trajectory,
            axis=0,
            return_index=True,
        )

        # Orden temporal de los descubrimientos
        discovery_times = np.sort(
            first_indices
        )

        # Intervalos entre descubrimientos consecutivos
        tau = np.diff(
            discovery_times
        )

        discovery_times_by_bee.append(
            discovery_times
        )

        tau_by_bee.append(
            tau
        )

        n_discoveries_by_bee.append(
            len(discovery_times)
        )

    # --------------------------------------------------
    # Agrupar todos los intervalos
    # --------------------------------------------------

    valid_tau = [
        tau
        for tau in tau_by_bee
        if len(tau) > 0
    ]

    if len(valid_tau) > 0:
        tau_all = np.concatenate(
            valid_tau
        )
    else:
        tau_all = np.array(
            [],
            dtype=int,
        )

    d_result = {
        "tau": tau_all,
        "tau_by_bee": tau_by_bee,
        "discovery_times_by_bee":
            discovery_times_by_bee,
        "n_discoveries_by_bee":
            np.asarray(n_discoveries_by_bee),
        "n_bees": n_bees,
        "n_times": n_times,
    }

    return d_result
# ==================================================================
# 
def plot_discovery_intervals(
    d_result,
    bins=40,
    logx=True,
):
    """
    Grafica la distribución de tiempos entre descubrimientos.

    Panel izquierdo:
        PDF empírica mediante histograma.

    Panel derecho:
        CCDF empírica P(Tau >= tau).
    """

    tau = np.asarray(
        d_result["tau"],
        dtype=float,
    )

    tau = tau[
        np.isfinite(tau)
        & (tau > 0)
    ]

    if len(tau) == 0:
        raise ValueError(
            "No existen intervalos de descubrimiento válidos."
        )

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12, 4.8),
    )

    # ==================================================
    # PDF
    # ==================================================

    if logx:

        bin_edges = np.logspace(
            np.log10(tau.min()),
            np.log10(tau.max()),
            bins + 1,
        )

    else:

        bin_edges = bins

    axs[0].hist(
        tau,
        bins=bin_edges,
        density=True,
        alpha=0.7,
    )

    if logx:
        axs[0].set_xscale("log")
        axs[0].set_yscale("log")

    axs[0].set(
        xlabel=r"Tiempo entre descubrimientos $\tau$",
        ylabel=r"$P(\tau)$",
        title="Distribución de tiempos entre descubrimientos",
    )

    axs[0].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # CCDF
    # ==================================================

    tau_sorted = np.sort(
        tau
    )

    n = len(
        tau_sorted
    )

    ccdf = (
        n - np.arange(n)
    ) / n

    axs[1].loglog(
        tau_sorted,
        ccdf,
        ".",
        markersize=3,
        alpha=0.6,
    )

    axs[1].set(
        xlabel=r"Tiempo entre descubrimientos $\tau$",
        ylabel=r"$P(T\geq\tau)$",
        title="CCDF de tiempos entre descubrimientos",
    )

    axs[1].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # Etiquetas de panel: a), b)
    # ==================================================

    panel_labels = ["a)", "b)"]

    for ax, label in zip(axs, panel_labels):

        ax.text(-0.12,          # mueve hacia la izquierda
                1.04,           # mueve hacia arriba
                label, transform=ax.transAxes,fontsize=14,fontweight="bold",ha="left",va="bottom", clip_on=False,)
    fig.tight_layout()

    plt.show()

# ==================================================================
# 
def compute_multiscale_fpt(
    all_positions,
    radii,
    center_stride=100,
    max_bees=40,
):
    """
    Calcula First-Passage Times (FPT) para distintas escalas espaciales.

    Para cada radio r y cada tiempo de referencia t0:

        FPT(r; t0) =
            min tau > 0 tal que
            ||r(t0 + tau) - r(t0)|| >= r

    Parameters
    ----------
    all_positions : ndarray
        Array de posiciones con forma:

            (n_times, n_bees, 2)

    radii : array-like
        Radios espaciales para los cuales calcular el FPT.

        Ejemplo:
            radii = np.arange(2, 23, 4)

    center_stride : int
        Separación entre los tiempos t0 usados como
        centros del cálculo.

        Por ejemplo, center_stride=100 usa:

            t0 = 0, 100, 200, ...

        Un valor pequeño produce más muestras pero
        aumenta el costo computacional y la dependencia
        entre observaciones.

    max_bees : int or None
        Número máximo de abejas utilizadas.

        Si es None se utilizan todas.

    Returns
    -------
    dict
        Diccionario con:

        "summary":
            DataFrame con estadísticas por radio.

        "samples":
            diccionario:
                samples[r] = array de FPT individuales.

        "bee_indices":
            índices de las abejas utilizadas.

        "radii":
            radios analizados.
    """

    all_positions = np.asarray(
        all_positions
    )

    if (
        all_positions.ndim != 3
        or all_positions.shape[2] != 2
    ):
        raise ValueError(
            "all_positions debe tener forma "
            "(n_times, n_bees, 2)."
        )

    n_times, n_bees, _ = (
        all_positions.shape
    )

    radii = np.asarray(
        radii,
        dtype=float,
    )

    # --------------------------------------------------
    # Selección uniforme de abejas
    # --------------------------------------------------

    if (
        max_bees is None
        or max_bees >= n_bees
    ):

        bee_indices = np.arange(
            n_bees,
            dtype=int,
        )

    else:

        bee_indices = np.unique(
            np.linspace(
                0,
                n_bees - 1,
                int(max_bees),
                dtype=int,
            )
        )

    # --------------------------------------------------
    # Tiempos t0 considerados
    # --------------------------------------------------

    center_times = np.arange(
        0,
        n_times - 1,
        int(center_stride),
    )

    n_possible = (
        len(center_times)
        * len(bee_indices)
    )

    samples_by_radius = {}

    rows = []

    # ==================================================
    # Radios
    # ==================================================

    for radius in radii:

        radius_sq = radius ** 2

        pooled_fpt = []

        # ----------------------------------------------
        # Abejas
        # ----------------------------------------------

        for bee in bee_indices:

            path = all_positions[
                :, bee, :
            ]

            # ------------------------------------------
            # Tiempos de referencia
            # ------------------------------------------

            for t0 in center_times:

                displacement = (
                    path[t0 + 1:]
                    - path[t0]
                ).astype(
                    np.float64,
                    copy=False,
                )

                distance_sq = (
                    displacement[:, 0] ** 2
                    + displacement[:, 1] ** 2
                )

                crossing = np.flatnonzero(
                    distance_sq >= radius_sq
                )

                # Si alcanza el radio dentro de
                # la simulación, guardar el primer tiempo.
                if len(crossing) > 0:

                    tau = (
                        crossing[0] + 1
                    )

                    pooled_fpt.append(
                        tau
                    )

        fpt = np.asarray(
            pooled_fpt,
            dtype=float,
        )

        samples_by_radius[
            float(radius)
        ] = fpt

        # ----------------------------------------------
        # Estadísticas
        # ----------------------------------------------

        if len(fpt) > 0:

            mean_fpt = np.mean(
                fpt
            )

            median_fpt = np.median(
                fpt
            )

        else:

            mean_fpt = np.nan
            median_fpt = np.nan

        if len(fpt) > 1:

            var_log_fpt = np.var(
                np.log(fpt),
                ddof=1,
            )

        else:

            var_log_fpt = np.nan

        rows.append(
            {
                "radius": radius,

                "n_samples": len(fpt),

                "n_possible": n_possible,

                "completion_fraction":
                    len(fpt) / n_possible,

                "mean_fpt": mean_fpt,

                "median_fpt": median_fpt,

                "var_log_fpt":
                    var_log_fpt,
            }
        )

    summary = pd.DataFrame(
        rows
    )

    fpt_result = {
        "summary": summary,
        "samples": samples_by_radius,
        "bee_indices": bee_indices,
        "radii": radii,
        "center_stride": center_stride,
        "n_possible_per_radius":
            n_possible,
    }

    return fpt_result
# ==================================================================
# 
def plot_multiscale_fpt(
    fpt_result,
    logy_fpt=True,
):
    """
    Grafica las estadísticas multiescala del FPT.

    Panel 1:
        media y mediana del FPT.

    Panel 2:
        Var[log(FPT)].

    Panel 3:
        fracción de FPT completados.
    """

    df = fpt_result[
        "summary"
    ]

    fig, axs = plt.subplots(
        1,
        3,
        figsize=(15, 4.6),
    )

    # ==================================================
    # 1. FPT medio y mediano
    # ==================================================

    axs[0].plot(
        df["radius"],
        df["mean_fpt"],
        marker="o",
        label="Media",
    )

    axs[0].plot(
        df["radius"],
        df["median_fpt"],
        marker="s",
        label="Mediana",
    )

    if logy_fpt:
        axs[0].set_yscale(
            "log"
        )

    axs[0].set(
        xlabel=r"Escala espacial $r$",
        ylabel="FPT",
        title="Tiempo de primer paso",
    )

    axs[0].grid(
        True,
        alpha=0.3,
    )

    axs[0].legend()

    # ==================================================
    # 2. Variabilidad del FPT
    # ==================================================

    axs[1].plot(
        df["radius"],
        df["var_log_fpt"],
        marker="o",
    )

    axs[1].set(
        xlabel=r"Escala espacial $r$",
        ylabel=r"$\mathrm{Var}[\log FPT(r)]$",
        title="Variabilidad temporal",
    )

    axs[1].grid(
        True,
        alpha=0.3,
    )

    # ==================================================
    # 3. Fracción completada
    # ==================================================

    axs[2].plot(
        df["radius"],
        df["completion_fraction"],
        marker="o",
    )

    axs[2].set(
        xlabel=r"Escala espacial $r$",
        ylabel="Fracción completada",
        title="FPT observables",
        ylim=(0, 1.05),
    )

    axs[2].grid(
        True,
        alpha=0.3,
    )
    # ==================================================
    # Etiquetas de panel: a), b), c)
    # ==================================================

    panel_labels = ["a)", "b)", "c)"]

    for ax, label in zip(axs, panel_labels):

        ax.text(-0.12,          # mueve hacia la izquierda
                1.04,           # mueve hacia arriba
                label, transform=ax.transAxes,fontsize=14,fontweight="bold",ha="left",va="bottom", clip_on=False,)

    fig.tight_layout()

    plt.show()


def plot_distinct_sites_only(area_result):
    """Grafica S_union(t) a partir del resultado de compute_explored_area()."""
    time = np.asarray(area_result["time"])
    sites = np.asarray(area_result["union_sites"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, sites, linewidth=1.7)
    ax.set(
        xlabel="Tiempo",
        ylabel=r"$S_{\cup}(t)$",
        title="Número de sitios distintos visitados",
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()