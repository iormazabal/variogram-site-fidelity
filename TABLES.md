# Where each figure, table and number of the article comes from

Files are relative to the package root. "Produced by" is the script that writes them (full path of the README).
The aggregates of the production runs (`outputs/prod_v2.1/agregacion/`) come from the 760 replicates of the plan
(`data/raw/prod_v2.1/plan_prod_v2.1.json`); every number reported in the article and in the supplement is in these
tables. In free-text cells (notes, corrections), references to internal working notes were removed.

## Figures

| Figure | Data | Produced by | Script |
|---|---|---|---|
| 1 Trajectories and cycle | `outputs/prod_v2.1/agregacion/fig1/` (`fragmento_A_I1.csv`, `fragmento_B_I0.csv`, `ciclos_A.csv`, `ciclos_B.csv`, `geometria.csv`); replicates #1 and #2 of `reproduce/reference_hashes.json` | `studies/fig1_datos.py` | `figures/scripts/fig1.py` |
| 2 Prediction of the oscillatory contrast | `outputs/teoria/fosc_cv.csv`, `outputs/teoria/coef_fourier.csv`, `outputs/detectability/profiles/perfiles.csv` | `studies/teoria_fosc_cv.py`, `studies/e1b_fosc.py` | `figures/scripts/fig2.py` |
| 3 Signatures in the model | `outputs/prod_v2.1/agregacion/fig3/` (occupation maps, variograms, periods), `metricas_por_replica.csv`, `contrastes_produccion.csv` | `studies/fig3_datos.py`, `studies/agregacion_produccion.py` | `figures/scripts/fig3.py` |
| 4 Heterogeneity of periods | `t3_sigma_B.csv`, `t3_sigma_B_por_replica.csv`, `t3_o47_envolvente.csv`, `tanda3_cache/*_sigB*.json` | `studies/agregacion_tanda3.py` | `figures/scripts/fig4.py` |
| 5 Finite resources | `metricas_por_replica.csv`, `rk_i2_phi_r1.csv`, `h4_fidelidad.csv` | `studies/agregacion_produccion.py`, `studies/agregacion_h4.py` | `figures/scripts/fig5.py` |
| 6 Detectability in published data | `outputs/empirico/paso2/` (`fronteras.csv`, `entradas.csv`, `necesario_stentiford.csv`, `votier_reproductores.csv`), `outputs/empirico/klein/detectabilidad_por_abeja.csv` | `studies/empirico_paso2_detectabilidad.py`, `studies/empirico_klein_cv.py` | `figures/scripts/fig6.py` |
| S1 State transitions of a forager during one cycle (`figS1_estados`) | none (drawn from the rules of the model) | | `figures/scripts/figS1_estados.py` |
| S2 Flight debt and load during an informed cycle (`figS1_deuda`) | none (drawn from the rules of the model) | | `figures/scripts/figS1_estados.py` |
| S3 Decision at the nest (`figS1_decision`) | none (drawn from the rules of the model) | | `figures/scripts/figS1_estados.py` |
| S4 Oscillatory contrast versus the CV of the cycle duration (`figS4_fosc`) | `outputs/teoria/fosc_cv.csv` | `studies/teoria_fosc_cv.py` | `figures/scripts/figS4_fosc.py` |
| S5 Figure 3 with incremental loading (`figS8_fig3_incremental`) | the same data as figure 3 | | `figures/scripts/fig3.py incremental` |
| S6 Figure 4 with incremental loading (`figS8_fig4_incremental`) | the same data as figure 4 | | `figures/scripts/fig4.py incremental` |

The prefixes of the file names of the supplementary figures (`figS1_`, `figS4_`, `figS8_`) follow the section of the
supplement where each figure was first drawn, not the number of the figure: for example, figures S5 and S6 are the
files `figS8_*` because they appear in section S8, "Supplementary figures".

Reference versions of the 12 figures (PNG and PDF): `figures/`. Running the scripts of `figures/scripts/` on the
packaged tables regenerates them identically, pixel by pixel (see the README).

## Tables and numbers of the supplement

| Item | Source |
|---|---|
| Replicates per configuration and window width (Table S11), seeds | `data/raw/prod_v2.1/plan_prod_v2.1.json`; `outputs/prod_v2.1/agregacion/complemento.csv`, `t3_complemento.csv`, `h4_complemento.csv` (precision of the replicate numbers) |
| Primary and secondary tests (Table S12) | `outputs/prod_v2.1/agregacion/contrastes_produccion.csv` (31 of its rows), `h4_contrastes.csv` |
| Exploratory analyses (Table S13): cycle duration as a function of distance, heterogeneity of periods, persistent search | `t3_Td.csv`, `t3_sigma_B.csv`, `t3_o47_envolvente.csv`, `t3_alfa.csv`, `contrastes_produccion.csv`, `t3_contrastes.csv` |
| Thresholds of the exchangeable-individual null (95th percentile of its distribution in the same replicate and window) and fractions above them (section 3.3) | `umbrales_fracciones_rinf.csv`, `variabilidad.csv`, `sin_destino.csv` |
| Sensitivity to the quantile of the null | `sensibilidad_cuantiles.csv` |
| Emergence of corridors and fidelity (timing) | `h3a_distribucion.csv`, `contrastes_produccion.csv` (rows `H3a-*`) |
| Stationary window: end of the transient with unlimited resources (S5.1, step 5 326) | `memory_onset.csv` (`studies/memory_onset.py`) |
| Inspection design (section S6, Tables S14 and S15) | `h4_frontera.csv`, `h4_ciclos.csv`, `h4_ciclos_indice.csv`, `h4_fidelidad.csv`, `h4_por_replica.csv`, `h4_eventos_fidelidad.csv`, `outputs/model_checks/inspection_frontier/` |
| Non-renewing resources (section S6.4, Table S16) | `rf_transitorio_resumen.csv`, `rf_transitorio_fases.csv`, `rf_transitorio_bloques.csv`, `rf_transitorio_por_replica.csv`, `rf_transitorio_comparaciones.csv` |
| Derivations: numerical checks, angular floor, static signature | `outputs/teoria/`, `outputs/detectability/profiles/`, `outputs/model_checks/floor_and_peak/`, `outputs/empirico/firma_n_corto/potencia.csv`, `outputs/pilot_v2.1/analisis/o32.csv` |
| Detectability: model profiles, frontiers, power | `outputs/detectability/power_grid/`, `outputs/detectability/profiles/`, `outputs/empirico/paso2/` |
| Published data: inventory, precision, power | `outputs/empirico/paso2/` (`precision_stentiford.csv`, `potencia_votier.csv`, `fosc.csv`, `fronteras.csv`, `mapa.csv`), `outputs/empirico/klein/` |
| Klein et al. 2019: CV from exit to exit | `outputs/empirico/klein/` (`cv_por_abeja.csv`, `cv_resumen.csv`, `detectabilidad*.csv`, `chi_*.csv`, `bootstrap.csv`, `series_resumen.csv`, `zona_horaria.csv`) |
| Mosqueiro et al. 2017, Woodgate et al. 2016 | `outputs/external/wp8a_mosqueiro/`, `outputs/external/wp8b_woodgate/` |
| Pilot: choice of the window width, thresholds, replicate numbers, heterogeneity | `outputs/pilot_v2.1/analisis/` (`eleccion_W.csv`, `umbrales*.csv`, `replicas_necesarias.csv`, `truncado.csv`, `conclusiones_por_T.csv`, `sigma_B.csv`), `outputs/pilot_v2.1/formato/` |

Tables that are not derived from the data (parameters, durations of the phases, state variables) are computed
from the rules of the model (`model/`).

`outputs/detectability/profiles/frontera_resumen.csv` and `colapso.csv` (summary of the frontier and collapse) were
written by `python -m studies.e1b_frontera --figuras`, which reads the saved `frontera.csv` and `perfiles.csv`; run it
after `python -m studies.e1b_frontera`. Computed in memory by the first call, the same tables differ in the last digits.
