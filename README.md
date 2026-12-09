# variogram-site-fidelity

Code, plan of the simulations, tables of results and figures that accompany the article

> **When does the variogram reveal site fidelity? Directional coherence and detectability in central-place
> foragers** (under review).

The code accompanies the article. The package will be archived on Zenodo with a DOI.

It contains: the agent-based model of collective foraging of honeybees on a two-dimensional lattice (`model/`);
the analysis of trajectories (`analysis/`) and the scripts that produce each table of the article (`studies/`);
the production plan with all the seeds (`data/raw/prod_v2.1/`); the aggregated results that the article reports
(`outputs/`); the scripts and the reference versions of the 12 figures (`figures/`); and the sha256 fingerprints of
17 production replicates with the script that compares them (`reproduce/`). It does **not** contain the raw
simulation output (about 42 GB: it is regenerated from the seeds) nor the datasets of other authors (downloaded from
their DOIs, see `THIRD_PARTY_DATA.md`).

## The model code and the seeds

The model code is execution-identical to the code used for the production runs. Comments referring to internal
notes and the run plans not reported in this article were removed. Re-simulating the reference replicates from their
seeds reproduces the published sha256 fingerprints of the production outputs (see `reproduce/verify_crossplatform.py`).

Files of `model/` that differ from the production code:

| File | Change |
|---|---|
| `model/escenarios.py` | the run blocks not reported in this article were removed from the production and pilot plans; the index `k` of each configuration (which fixes its seeds) is now explicit; comments referring to internal notes were removed |
| `model/bee.py`, `model/config.py`, `model/flower_patch.py`, `model/hive.py`, `model/recorder.py`, `model/simulation.py`, `model/states.py` | comments and docstrings referring to internal notes were removed |

Every file except `model/escenarios.py` has the same executable code as the production file (the same abstract
syntax tree without docstrings and the same code tokens). `model/escenarios.py` is not AST-identical, because the run
blocks not reported in this article were removed; its guarantee is that the reduced plans generate exactly the same tasks of
this article (configuration and seed) as the original plans. `MODEL_IDENTITY.txt` gives the details.

Seeds were assigned within a larger run plan; gaps in the sequence correspond to runs not reported in this article.

## Requirements

Python 3.12 with the packages of `requirements.txt`, or the conda environment of `environment.yml`, and, for the
figures, a LaTeX installation (they use `text.usetex`). All commands are run from the root of the package.

```
python -m pip install -r requirements.txt
```

Bit-for-bit identity of the simulations depends on the pseudorandom generator and on the NumPy version: it was
established with NumPy 1.26.4 on Python 3.12.

## Quick path (no downloads, no production data; about 5 minutes)

1. **Check the files.** Every file of the package against its sha256:

   ```
   shasum -a 256 -c MANIFEST.sha256 --quiet && echo "all files OK"
   ```

2. **Compare the sha256 fingerprints of the model.** Three production replicates are re-simulated from their seeds
   (1–3 min each) and every array and event table is hashed and compared with `reproduce/reference_hashes.json`,
   computed on the authors' machine, where the re-simulations were identical to the files of the production runs:

   ```
   python reproduce/verify_crossplatform.py
   ```

   The last line is `CROSS-PLATFORM CHECK PASSED: 3/3 replicates identical bit for bit`. With `--set full` it checks
   the 17 reference replicates, which cover every family of scenarios of the article in both handling modes (about
   9.5 min with `--workers 4` on an Apple M3 Pro).

3. **Regenerate the figures from the packaged tables**, in a copy of the scripts, so that the reference figures of
   `figures/` are not overwritten:

   ```
   mkdir -p /tmp/figcheck/figures && cp -r figures/scripts /tmp/figcheck/figures/
   export BEES_RAIZ=$PWD
   for s in fig1 fig2 fig3 fig4 fig5 fig6 figS1_estados figS4_fosc; do python /tmp/figcheck/figures/scripts/$s.py; done
   python /tmp/figcheck/figures/scripts/fig3.py incremental
   python /tmp/figcheck/figures/scripts/fig4.py incremental
   ```

   The figures are written to `/tmp/figcheck/figures/`. To compare them with the reference versions:

   ```
   python - <<'EOF'
   import glob, os, numpy as np, matplotlib.image as im
   from matplotlib.testing.compare import calculate_rms
   for f in sorted(glob.glob("figures/*.png")):
       a, b = im.imread(f), im.imread("/tmp/figcheck/figures/" + os.path.basename(f))
       if a.shape != b.shape:
           print(os.path.basename(f), "DIFFERS (size)"); continue
       a, b = (np.round(np.atleast_3d(x) * 255).astype(np.int16) for x in (a, b))
       rms, frac = calculate_rms(a[..., :3], b[..., :3]), (a != b).any(axis=-1).mean()
       ok = "identical" if rms == 0 and frac == 0 else ("equivalent" if rms <= 1.0 and frac <= 0.001 else "DIFFERS")
       print(f"{os.path.basename(f)}: {ok} (RMS {rms:.2f}, {100 * frac:.3f} % of the pixels different)")
   EOF
   ```

   On the platform of the reference figures (macOS arm64) every figure is identical. On another platform a figure
   may be equivalent: RMS difference at most 1.0 (0–255 scale) and at most 0.1 % of its pixels different (see "Known
   differences").

4. **The end of the transient quoted in the supplement** (S5.1: with unlimited resources, every forager with
   private memory has a patch in memory by step 5 326):

   ```
   python -c "import pandas as pd; t = pd.read_csv('outputs/prod_v2.1/agregacion/memory_onset.csv'); print(t[t.scenario == 'Rinf-I1'].step_all_with_memory.max())"
   ```

## Full path: regenerate the results from the seeds

The 760 replicates of the plan (3 batches) are regenerated with the plan of `data/raw/prod_v2.1/plan_prod_v2.1.json`.
Disk: about 42 GB. Time on an Apple M3 Pro (36 GB) with 6 processes: about 2.2 h (batch 1), 1.8 h (batch 2) and
1.4 h (batch 3) of simulation, and 0.6–0.8 h of analysis per batch with 4 processes.

1. **Simulate and analyse each batch.** The replicates are written to `data/raw/prod_v2.1/`; an interrupted batch is
   resumed with `--reanudar` (never with `--overwrite`):

   ```
   for N in 1 2 3; do
     python -u run_parallel_ensemble.py --plan prod_v2.1 --dataset prod_v2.1 --tanda $N --workers 6
     python -u run_analysis.py          --dataset prod_v2.1 --tanda $N --workers 4
   done
   ```

   The batch manifests (`data/raw/prod_v2.1/manifiestos/`) list the sha256 of the production files. The `.npz` files
   also store the commit of the code that wrote them, so a regenerated `.npz` differs from the production file in that
   field; the simulated arrays are those compared in step 2 of the quick path.

2. **Aggregate** into a separate folder, so that the regenerated tables do not mix with the packaged ones:

   ```
   export BEES_OUTPUTS=$PWD/outputs_regen
   python -m studies.agregacion_produccion --dataset prod_v2.1 --tanda 1
   python -m studies.agregacion_produccion --dataset prod_v2.1 --tanda 2
   python -m studies.agregacion_produccion --dataset prod_v2.1 --tanda 3
   python -m studies.umbrales_fracciones_rinf --dataset prod_v2.1
   python -m studies.fig3_datos --workers 4
   python -m studies.fig1_datos
   python -m studies.memory_onset
   python -m studies.teoria_fosc_cv
   ```

   Batch 1 also writes the transient of non-renewing resources, batch 2 the inspection design, and batch 3 the
   distance, heterogeneity and alpha analyses and the table of tests (`contrastes_produccion.csv`).

3. **Compare** each regenerated table of `outputs_regen/` with the table of the same name in `outputs/`: rows, columns
   and numbers are identical, except for the known differences listed below ("Known differences"). In free-text cells (notes, corrections), the packaged tables had their references to
   internal working notes removed; those cells differ only in that text.

4. **Figures** from the regenerated tables: as in step 3 of the quick path, with `BEES_OUTPUTS` set.

The exploratory runs (`outputs/detectability/`, `outputs/model_checks/`) are regenerated with
`studies/e1_detectabilidad.py`, `studies/e1b_fosc.py`, `studies/e1b_frontera.py`, `studies/e1b_modelo.py`,
`studies/etapa_d_frontera_h4.py`, `studies/wp9_piso_disperso.py` and `studies/wp9_pico_fondo.py` (each with
`python -m studies.<name>`; after `studies.e1b_frontera`, also `python -m studies.e1b_frontera --figuras`, which writes
the summary of the frontier from the saved tables, as for the published ones), and the pilot with `run_parallel_ensemble.py --plan pilot_v2.1 --dataset pilot_v2.1`,
`run_analysis.py --dataset pilot_v2.1` and `python -m studies.wp9_piloto --resumen`. The analyses of published data
(`studies/empirico_*.py`, `studies/e0_wp8.py`) need the datasets of `THIRD_PARTY_DATA.md`. `TABLES.md` says which
script writes each table and figure.

## Known differences

- **Last digits.** A few computations use OpenBLAS (least-squares fits, matrix products), whose last bits can depend
  on the number of BLAS threads. A regenerated table can therefore differ from the packaged one in its last digits
  (relative differences below 10⁻¹²); no number reported in the article changes. One BLAS thread per process (`export
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`) makes repeated runs on one machine identical and avoids
  oversubscription with several processes, but it does not by itself guarantee bit-for-bit equality with the packaged
  tables, which were computed with the default settings.
- **Run time.** Columns that record wall-clock time (`segundos`, `t_verificacion_s`, `t_total_s` and their means)
  differ in every run.
- **`bloques_max_dif_cache`** (`metricas_por_replica.csv`). An internal check of the aggregation: the largest
  difference between the transition blocks of a replicate recomputed up to step 30 000 and those of its
  per-replicate cache. The packaged value of one replicate (`instant_N1000__Rinf-I1__r15`) is 2.2 × 10⁻¹⁶ because
  the block file cached in production differs from a recomputation in the last bit of R₄; a regeneration writes
  0.0. No number of the article depends on this column.
- **Figures on another platform.** The reference figures of `figures/` were made on macOS 26 on arm64 (Apple M3 Pro) with Python 3.12.2, NumPy 1.26.4, Matplotlib 3.10.8 and TeX Live 2026. Figures
  regenerated on another platform can differ from them in a few pixels (for example, how the end of some lines is
  drawn), because of numerical differences when drawing; the data are identical, as the sha256 fingerprints verify.
  On Ubuntu x86_64, one of the 12 figures differed in 0.017 % of its pixels (RMS 0.29 on a 0–255 scale).
- **`tau_c_espectral_degenerado`.** This flag was added to the per-replicate analysis after batches 1 and 3 had been
  analysed, so it is empty in `t3_por_replica.csv`; a new analysis writes `False` (none of these fits is degenerate).
- Compare tables reading numbers exactly (`pandas.read_csv(..., float_precision="round_trip")`): the default CSV
  parser of pandas can change the last digit.

## Contents of the root

| Item | Description |
|---|---|
| `README.md`, `LICENSE`, `LICENSE-DATA`, `THIRD_PARTY_DATA.md`, `CITATION.cff` | description, licenses (MIT for the code, CC BY 4.0 for data and results), third-party datasets, how to cite |
| `TERMINOLOGY.md`, `DATA_FORMAT.md`, `TABLES.md` | names of the keys, format of the simulation data, origin of each figure and table |
| `MANIFEST.sha256`, `MODEL_IDENTITY.txt` | sha256 of all the files; identity of `model/` with the production code |
| `environment.yml`, `requirements.txt`, `.gitignore` | environment, files not to version |
| `model/`, `analysis/`, `studies/`, `paths.py`, `run_parallel_ensemble.py`, `run_analysis.py`, `manifiesto_tanda.py` | code |
| `figures/` | scripts and reference versions of the figures |
| `reproduce/` | sha256 fingerprints of 17 production replicates and the script that compares them |
| `data/`, `outputs/` | production and pilot plans and batch manifests; aggregated results |

## License

Code: MIT (`LICENSE`). Data and results: CC BY 4.0 (`LICENSE-DATA`). Datasets of other authors: their own licenses
(`THIRD_PARTY_DATA.md`).
