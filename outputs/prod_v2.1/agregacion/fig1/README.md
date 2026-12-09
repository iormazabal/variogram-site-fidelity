# Data of figure 1: fragments of trajectories (production runs)

Fragments of the trajectories of one forager of replicate 0 of two production configurations
(instantaneous loading, N = 1 000): **A**, private memory with unlimited resources (`Rinf-I1`, seed 2 001 000, forager
553, interval [20 015, 20 129), 4 cycles) and **B**, no memory (`Rinf-I0`, seed 2 000 000, forager 152, interval
[20 018, 20 134), 3 cycles). They are replicates #1 and #2 of `reproduce/reference_hashes.json`. Written by
`studies/fig1_datos.py`, which reads the positions, states and trip table of the production replicates (no new
simulation). The foragers were drawn uniformly with `SeedSequence([20261010, 1])` and `SeedSequence([20261010, 2])`.

- `fragmento_A_I1.csv`: `t`, `x`, `y` (lattice coordinates, nest at (0, 0)), `estado` (state name), `ciclo` (0-3), `viaje`
  (trip index of the forager in the trip table), `destino_x`, `destino_y`, `destino_cheb` (Chebyshev distance d from the
  nest to the target), `parche_destino` (0-3).
- `fragmento_B_I0.csv`: the same without a target (search trips have none), plus `giro_x`, `giro_y`, `giro_t`,
  `giro_dist_euclid`, `giro_dist_cheb` (turning point of the trip: the position of maximum Euclidean distance from the
  nest; the first one in a tie) and `viaje_con_forrajeo`.
- `ciclos_A.csv`, `ciclos_B.csv`: one row per cycle (nest departure to nest departure): `start`, `end`, `T`, duration of
  the trip, origin and result of the record; in A also the target, d, and the expected T = 2d + 6 (instantaneous loading).
- `geometria.csv`: `tipo` (`nido` or `parche`), `parche` (-1 for the nest; 0-3), `x`, `y`: the nest and the 256 cells of
  the four patches (8 x 8 cells in {6..13}^2 of each quadrant).

A cycle is the rows [start_k, start_{k+1}) of the trip table. Row t holds the state and position after step t.
Checks: in A, T = 2d + 6 holds in the 4 cycles (T = 30, 32, 24, 28); in B, the distance of the turning point equals
`max_r2` of the record, and none of the 3 trips ends in foraging.
