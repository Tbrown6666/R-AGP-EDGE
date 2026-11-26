# R-AGP-EDGE

Solves the Traveling Salesman Problem (TSP) with an edge-based QUBO and simulated annealing.
The cities are split into groups, each group is solved as a small TSP, and the group tours
are joined into one tour.

## Methods

All three methods take the same four steps: split the cities into groups, solve each group,
decide the order of the groups, and connect the group tours. They differ in steps 1 and 3.

| Method | Grouping | Order of the groups |
|---|---|---|
| **GP-EDGE** | Graph partitioning (GP): the cities are halved again and again, so the number of groups must be a power of two | QUBO on the cost of connecting each pair of groups |
| **AGP-EDGE** | Adaptive graph partitioning (AGP): any number of groups | Same as GP-EDGE |
| **R-AGP-EDGE** | AGP, as in AGP-EDGE | QUBO on the group centres, solved hierarchically when there are `tau` or more groups |

R-AGP-EDGE is the main method. GP-EDGE is the baseline. AGP-EDGE is GP-EDGE with only the
grouping changed to AGP.

## Setup

Python 3.12:

```bash
pip install -r requirements.txt
```

A modified copy of the tytan library is included in `tytan/` and is used automatically.
Do not install tytan with pip.

## Usage

Edit the top of `run.py`:

```python
METHOD = "R-AGP"         # "GP", "AGP" or "R-AGP"

tsp_file = "eil101.tsp"
repeats = 100
device = "CPU"
parallel = False
resume = True

b_test = [0.2]
w_test = [3000]
tau_test = [12]
grp_num_test = [31]
T_grp_test = [50]
T_stsp_test = [120]
T_con_test = [60]
```

and run:

```bash
python run.py
```

Variables deleted from `run.py` take the values in `RUN_CONFIG` at the top of the method's
file in `main_code/`.

The method files can also be run from the command line. Options given there override
`RUN_CONFIG`:

```bash
python main_code/R_AGP_EDGE.py --tsp eil101.tsp --w 3000 --tau 12 --grp-num 31
python main_code/GP_EDGE.py --tsp ch150.tsp --repeats 10
python main_code/AGP_EDGE.py --help
```

## Parameters

| In `run.py` | Command line | Meaning |
|---|---|---|
| `tsp_file` | `--tsp` | Instance file, looked up in `alltsp/` |
| `repeats` | `--repeats` | Number of runs for each parameter combination |
| `b_test` | `--b` | Graph-partitioning weight: keeps nearby cities in the same group and distant cities apart |
| `w_test` | `--w` | Weight of the constraint that each city has exactly two tour edges |
| `tau_test` | `--tau` | R-AGP-EDGE only. With `tau` or more groups, the group order is solved hierarchically |
| `grp_num_test` | `--grp-num` | Number of groups. GP-EDGE needs a power of two (4, 8, 16, 32, ...) |
| `T_grp_test` | `--T-grp` | Annealing steps for grouping |
| `T_stsp_test` | `--T-stsp` | Annealing steps for solving each group |
| `T_con_test` | `--T-con` | Annealing steps for ordering and connecting the groups |
| `device` | `--device` | `"CPU"` or `"GPU"` (GPU needs PyTorch with CUDA) |
| `parallel`, `max_workers` | `--parallel`, `--max-workers` | Run the repeats in parallel processes |
| `show` | `--show` | Plot the groups and tours |
| `resume` | `--no-resume` | Continue an unfinished run (on by default) |
| `shots` | `--shots` | Number of samples per annealing run |

To try several values, give a list, for example `w_test = [3000, 5000]` in `run.py` or
`--w 3000 5000` on the command line. Every combination is run.

## Parameters used in the paper

`sim_paras.txt` lists the parameters used in the paper for each instance and method, with
the best tour found (`best_config_chosen_edges`). To rerun one, copy its lines into
`run.py` and set `METHOD` and `tsp_file`.

- Some parameters were not recorded.
- Random seeds are not fixed, so results can differ from run to run.

## Output

Results are written to `output/R-AGP-EDGE/`, `output/AGP-EDGE/` and `output/GP-EDGE/`:

- `*_progress.txt`: one line per run (parameters, tour length, time, tour edges) and a summary
  for each parameter combination.
- `*_sol.txt`: average length, average time and the best tour.

If a run stops partway, run it again with the same settings and it continues where it
stopped. To start over, set `resume = False` (or use `--no-resume`). This overwrites the
old files.

## Files

```
run.py             Choose the method, instance and parameters here
sim_paras.txt      Parameters used in the paper
main_code/         GP_EDGE.py, AGP_EDGE.py, R_AGP_EDGE.py and their shared modules
tytan/             Modified tytan library (Apache 2.0), see tytan/README.md
alltsp/            TSPLIB instances
output/            Results
requirements.txt   Python packages
```

## Data

The instances in `alltsp/` and their optimal tours (`.opt.tour`) are from TSPLIB:

> G. Reinelt, "TSPLIB—A Traveling Salesman Problem Library," *ORSA Journal on Computing*,
> 3(4):376–384, 1991. http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/

Two small test instances are not from TSPLIB: `eil10_grp1.tsp` (10 cities taken from
eil76) and `octagon8.tsp` (a regular octagon).

## License

The code is released under the MIT License (see [LICENSE](LICENSE)), except `tytan/`,
which is a modified copy of tytan and stays under the Apache License 2.0
(see [tytan/LICENSE](tytan/LICENSE)).
