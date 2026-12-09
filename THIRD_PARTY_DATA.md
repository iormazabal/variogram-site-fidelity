# Third-party data

The analyses of published data in the article (section 3.6 and supplement, sections S4 and S7) read
datasets of other authors. **They are not part of this package.** Their original licenses allow
redistribution, but the quick verification does not need them: the tables derived from them are in
`outputs/external/` and `outputs/empirico/`. To repeat those analyses, download each dataset from its
original DOI, put the files in the folder indicated (under `data/external/`, ignored by git) and check
them against `data/external/CHECKSUMS.sha256` (run `shasum -a 256 -c CHECKSUMS.sha256` inside
`data/external/`; files that you did not download are reported as missing).

| Dataset | Source and DOI | License | Folder | Used by |
|---|---|---|---|---|
| Honeybee flights between hive and feeder tracked with a drone (Stentiford et al. 2026) | Zenodo, doi:10.5281/zenodo.17792002 | CC BY 4.0 | `data/external/2026_Stentiford/` (the contents of `beeflightvariability.zip`) | `studies/empirico_paso1_inventario.py`, `studies/empirico_paso2_detectabilidad.py` |
| Honeybee trips recorded by RFID at the hive entrance (Klein et al. 2019), Dataset S1 | Scientific Reports 9:6778, doi:10.1038/s41598-019-42677-x; file `41598_2019_42677_MOESM2_ESM.csv` | Derived from Dataset S1 of Klein et al. 2019; the article is published under CC BY 4.0, which we take to cover its supplementary files | `data/external/2019_Klein/` | `studies/empirico_klein_*.py` |
| Gannet foraging trips (Votier et al. 2017) | Dryad, doi:10.5061/dryad.8m1nf; file `Tracking+data+for+submission.csv` | CC0 1.0 | `data/external/2017_Votier/` | `studies/empirico_paso1_inventario.py`, `studies/empirico_paso2_detectabilidad.py` |
| Ant exploration trajectories (Hunt et al. 2016), reanalysed by Lecheval et al. 2024 | Trajectories: Dryad, doi:10.5061/dryad.jk53j (CC0 1.0). R code of Lecheval et al.: figshare collection, doi:10.6084/m9.figshare.c.7302779.v1 (CC BY 4.0) | CC0 1.0 (trajectories); CC BY 4.0 (R code) | `data/external/2016_Hunt/` | `studies/empirico_paso1_inventario.py` |
| Bumblebee lifetime radar flights (Woodgate et al. 2016), S1 Dataset | PLOS ONE, doi:10.1371/journal.pone.0160333; file `pone.0160333.s001.xlsx` | CC BY 4.0 | `data/external/2016_Woodgate/` | `studies/e0_wp8.py` |
| Honeybee site fidelity, behavioural data (Mosqueiro et al. 2017) | figshare, doi:10.6084/m9.figshare.3619779; files `Behavioral data collected Feb 2016.xlsx` and `Behavioral metadata collected Feb 2016.xlsx` | CC BY 4.0 (checked in the DataCite record, 2026-10-10) | `data/external/2017_Mosqueiro_site-fidelity/` | `studies/e0_wp8.py` |

Please cite the original works when you use these data. The derived tables in this package (for example
`outputs/empirico/`) are distributed under the terms of the original licenses, with attribution to the
sources above.
