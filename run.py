"""
Minimal launcher: set the method, instance and parameters below, then run  python run.py
Variables deleted below take the values in RUN_CONFIG at the top of the method's file (in main_code/).
Results are written to output/<method>/.
For the command line, run a method file directly, e.g.  python main_code/R_AGP_EDGE.py --help
"""
import importlib
import sys
from pathlib import Path

METHOD = "R-AGP"         # "GP", "AGP" or "R-AGP"

tsp_file = "eil101.tsp"  # instance, looked up in alltsp/
repeats = 100            # runs per parameter combination
device = "CPU"           # "CPU" or "GPU"
parallel = False         # run in parallel processes
resume = True            # continue where the last run stopped; False starts over

# Each parameter is a list; with several values, every combination is run
b_test = [0.1]
w_test = [8000]
tau_test = [12]          # hierarchical threshold τ, used by R-AGP only
grp_num_test = [4]       # GP needs a power of two (4, 8, 16, 32, ...)
T_grp_test = [10]
T_stsp_test = [200]
T_con_test = [100]

# variable name in run.py -> key in the method file's RUN_CONFIG
SETTINGS = {
    "tsp_file": "tsp", "tsp_filename": "tsp", "repeats": "repeats", "device": "device",
    "parallel": "parallel", "max_workers": "max_workers", "show": "show", "resume": "resume", "shots": "shots",
    "b_test": "b", "w_test": "w", "tau_test": "tau", "grp_num_test": "grp_num",
    "T_grp_test": "T_grp", "T_stsp_test": "T_stsp", "T_con_test": "T_con",
}
MODULES = {"GP": "GP_EDGE", "AGP": "AGP_EDGE", "R-AGP": "R_AGP_EDGE"}


def main():
    if len(sys.argv) > 1:
        sys.exit("run.py takes no command-line arguments: edit the variables in the file, "
                 "or run a method file in main_code/ directly.")
    if METHOD.upper() not in MODULES:
        sys.exit(f"METHOD must be GP, AGP or R-AGP, not {METHOD!r}")
    unknown = [name for name in globals() if name.endswith("_test") and name not in SETTINGS]
    if unknown:
        sys.exit(f"Unknown parameters {unknown}. Available: {', '.join(n for n in SETTINGS if n.endswith('_test'))}")

    sys.path.insert(0, str(Path(__file__).resolve().parent / "main_code"))
    method = importlib.import_module(MODULES[METHOD.upper()])
    for name, key in SETTINGS.items():
        if name not in globals() or key not in method.RUN_CONFIG:  # deleted variable, or not used by this method (e.g. tau for GP)
            continue
        value = globals()[name]
        if isinstance(method.RUN_CONFIG[key], list):  # parameters: a single value becomes a list
            value = list(value) if isinstance(value, (list, tuple)) else [value]
        method.RUN_CONFIG[key] = value
    method.main([])  # empty list: ignore the command line and use the merged RUN_CONFIG


if __name__ == "__main__":
    main()
