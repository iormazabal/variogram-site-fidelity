# Terminology: names in the files and in the article

The code and the tables keep the working names of their keys; the article uses English names. This file
translates them. The keys are **functional**: scripts, figures and tables read them, so they were not renamed.

## Scenarios (`esc`, `escenario`, `config`)

| Key | Resources | Information |
|---|---|---|
| `Rinf-I0`, `Rinf-I1`, `Rinf-I2` | unlimited (`R∞`) | no memory / private memory / recruitment |
| `Rk-I0`, `Rk-I1`, `Rk-I2` | finite, renewing after `K` steps | same |
| `Rf-I0`, `Rf-I1`, `Rf-I2` | finite, non-renewing | same |
| `C-a` | random-patch control (each trip to a random patch) | |
| `C-b` | random-direction control, matched in Chebyshev distance | |
| `C-b-E` | random-direction control, matched in Euclidean distance | |

`instant` / `incremental`: handling mode at the patch, instantaneous loading (the whole load at once) or incremental loading (one unit per step).

## Blocks of the production plan (`bloque`) and suffixes of the folders

| Block | Folder suffix | In this article |
|---|---|---|
| `base` | none | yes (main design, N = 1000) |
| `controles` | none | yes (controls `C-a`, `C-b`, `C-b-E`) |
| `inspeccion` | `_K<K>_n<n>` | yes (inspection trips: renewal period `K`, `n` trips) |
| `distancia` | `_c<c>` | yes, only the cycle duration as a function of distance (centres at (±c, ±c)) |
| `sigma_B` | `_sigB<j>` | yes (heterogeneity of periods, j = 0, 1, 2) |
| `alfa` | `_alfa0.5` | yes (persistent search, reorientation probability 0.5) |

The plan contains only the runs of this article. Seeds were assigned within a larger run plan; gaps in the sequence
correspond to runs not reported in this article. The index `k` of each configuration (which fixes its seeds,
2 000 000 + 1000·k + replicate) is the original one: `k` = 0–53 and 58–64 in the production plan, and 0–5 and 12–21
in the pilot plan.

## Prefixes of file names

`t3_*`, `h4_*`, `rf_transitorio_*`: tables of the sweeps and controls (`t3`), of the inspection design (`h4`) and of
the non-renewing resources (`rf`). They are historical names of the aggregation scripts, kept because the scripts and
the figures use them as keys. `fig1/`, `fig3/`: data of figures 1 and 3.

## Folders of the exploratory runs (`outputs/`)

| Folder | Contents |
|---|---|
| `detectability/power_grid/` | power of Ψ_i against the uniform random-destination null and detectability frontier on a grid of synthetic cycle profiles |
| `detectability/profiles/` | cycle profiles of the model and of the field, F_osc, frontiers, static signature, model check |
| `model_checks/inspection_frontier/` | short runs for the frontier of the inspection design |
| `model_checks/floor_and_peak/` | angular floor of the dispersed destination and peak-to-background ratio of the recursion periodogram |

## Columns that appear often

| Key | Meaning in the article |
|---|---|
| `D_*` (also `Psi`) | temporal fidelity index Ψ_i (depth of the trough of the variogram at the cycle period); `D_frac` = fraction of foragers above the null threshold, `D_mediana` = median |
| `Phi_*` | static fidelity index Φ_i = \|⟨r_i⟩\|²/⟨\|r_i\|²⟩, computed with positions at ρ_i > 2 (excluding the nest and its immediate surroundings); with all positions it would equal F∞, the relative reduction in the asymptote (lowered asymptote) |
| `R1_*` | mean resultant length of the bearings, R_{1,i} |
| `R4`, `S4` | fourfold angular moment of the colony and its sign (corridors) |
| `A95`, `eH`, `dS_M10` | occupancy: cells holding 95 % of the occupancy, effective number of cells, new cells by the tenth trip |
| `T_medio`, `CV`, `sigma_W2`, `sigma_B2` | mean nest-to-nest period, within-forager CV, variance components |
| `tau_c_*` | coherence time of the variogram (renewal, shape fit, spectral) |
| `meseta`, `meseta_rel` | asymptote of the mean squared displacement, δ²(∞) = 2⟨γ_i(∞)⟩ (twice the asymptote of the variogram), and its ratio to twice the positional variance, `meseta_rel` = ⟨γ_i(∞)⟩/⟨Var_i(r)⟩; the relative excess of the asymptote over the positional variance Var_i(r) (main text, section 3.3) is `meseta_rel` − 1 |
| `*_frac_informados` | fraction of informed trips; `t10_`, `t50_`, `t90_` prefixes: times of 10, 50 and 90 % of the rise (timing of corridors, section S5.6 and Table S12; tests `H3a-*` of `contrastes_produccion.csv`) |
| `lambda_P`, `Lambda_abs`, `q_mismo_parche` | patch-to-patch persistence (λ_P = Re Λ), modulus of Λ, probability of returning to the same patch |
| `K`, `n_insp` | renewal period and number of inspection trips |

## Notes on the tables derived from the plan

Identifiers of tests (`H1-P`, `H2-C2`, `H3a-P`, `H4-C1`, `H5-P`, ...) are the keys of `contrastes_produccion.csv`;
Table S12 (section S5.3) lists the tests that the article reports. The values `rol`, `clase` and `familia` describe the role of each test (principal, secundario,
exploratorio, descriptivo) and the family used for the multiplicity correction.
