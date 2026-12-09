# Data of figure 3: variograms per forager and occupation maps (production runs)

Semivariograms per forager and occupation maps of the unlimited-resources scenarios (`Rinf-I0`, `Rinf-I1`, `Rinf-I2`)
and of the controls (`C-a`, `C-b`, `C-b-E`), 145 replicates (N = 1 000, both handling modes). Written by
`studies/fig3_datos.py` from the stored positions (no new simulation); the per-replicate computation was checked
against the production analysis: all 145 replicates exact (maximum absolute difference 0). Command:
`python studies/fig3_datos.py --workers 4`.

Common columns: `modo` (`instant`/`incremental`), `esc` (scenario key), `rep` (replicate index of the plan), `seed`.
All times are in steps.

- **Stationary windows:** those of the production analysis, shifted by W/2, inside [20 000, 50 000): instant W = 600
  (98 windows), incremental W = 3 000 (18 windows).
- **Semivariogram:** gamma_i(D) = delta_i^2(D)/2 in cells^2, with delta_i^2 the time-averaged MSD inside the window
  (`analysis.msd_lag.tamsd`), over r = (x, y) (`vectorial`) or over rho = |r| (`radial`). Normalised per forager and
  window by <|r_i|^2> (vectorial) or Var_i(rho) (radial). Positions outside the nest: rho > 2 (Euclidean). The lag grid
  is common per mode: L = 147 (instant) and L = 325 (incremental).
- `variogramas_resumen.parquet`: one row per replicate x type x lag: `tipo`, `lag`, `media`, `mediana`, `q25`, `q75`
  (statistic across foragers in each window, averaged over windows), `n_ventanas`, `abejas_validas`.
- `periodos.csv`: one row per replicate: `W`, `L`, `n_ventanas`, `t0_primera`, `t0_ultima`, `T_medio` (mean nest-to-nest
  period of the long window) and `cuatro_T_medio`, `T_colonia_ventanas`, `T_i_mediana`, `T_i_q25`, `T_i_q75`.
- `ocupacion_colonia.parquet`: `modo`, `esc`, `x`, `y`, `count` (forager-steps in the cell summed over the replicates of
  the scenario; only cells outside the nest); `ocupacion_colonia_meta.csv`: `n_replicas`, `abeja_pasos_fuera`,
  `abeja_pasos_total`, to normalise the maps (private memory has 25 and 20 replicates against 10 in the controls).
- `ocupacion_individual.parquet`: `modo`, `esc`, `rep` (= 0), `bee`, `x`, `y`, `count`: three foragers of replicate 0 of
  `Rinf-I1` and of `C-a`, per mode.
- `r4_por_replica.csv`: `R4` of the aggregate table, `R4_mapa` recomputed from the map of the colony, and their difference.

R4 measures corridors, not fidelity: the random-patch control `C-a` uses the four corridors although no forager is
faithful, so the maps of the colony look alike (432 cells in both scenarios) and the difference is in the individual maps
(each forager of `C-a` occupies the four patches, each forager of `Rinf-I1` occupies 108 cells: one patch and its corridor).
The random-direction controls matched by Chebyshev and Euclidean distance (`C-b` and `C-b-E`) are the comparisons for
the corridor statistics R4 and S4 (supplement, section S5.3); the random-patch control (`C-a`) is the comparison for the
individual signatures. None of them is the exchangeable-individual null, which is built from the simulated trajectories
(main text, section 2.3); when the trips of the colony are spread uniformly among the patches, that null uses the same
patch probabilities as `C-a`.
