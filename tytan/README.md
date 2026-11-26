# Bundled tytan (modified)

This folder is a modified copy of [tytan](https://github.com/tytansdk/tytan) 0.1.1,
taken from upstream commit `ae8ec83` (2024-08-23). tytan is licensed under the
Apache License 2.0; the license text is in [LICENSE](LICENSE).

The code in `main_code/` needs the changes below, so it imports this copy instead of
an installed tytan. `main_code/solve_qubo.py` puts the repository root at the
front of `sys.path`, so this folder takes precedence even when another tytan is
installed. You do not need to install tytan separately.

## Changes from upstream

`sampler.py`

- `SASampler.run(hobomix, init_state, dist_tensor_1dim, shots=100, T_num=2000, show=False)`
  - `init_state` and `dist_tensor_1dim` are new positional arguments. Pass `None` for
    both to get the upstream behaviour.
  - If `init_state` is given (a 0/1 vector of length N, in `index_map` order), every
    shot starts from it, with each bit flipped independently with probability 0.03.
    Otherwise the pool starts random, as upstream.
  - `dist_tensor_1dim` is accepted but not used by this sampler.
- `ArminSampler.run(hobomix, init_state, dist_tensor_1dim, shots=100, T_num=2000, show=False)`
  passes both new arguments on to `MIKASAmpler.run`.
- `MIKASAmpler.run(hobomix, init_state, dist_tensor_1dim, shots=100, T_num=2000, use_ttd=False, show=False)`
  - `init_state`: same warm start as above, with flip probability 0.05.
  - `dist_tensor_1dim`: optional 1-D torch tensor of edge lengths. Variable names must
    be a two-character prefix followed by an integer (for example `sp12`); the integer
    indexes this tensor. When given, the sampler also tracks the path length of each
    shot during annealing. The returned result is unchanged.
  - The `MODE:` / `DEVICE:` printout was removed, the score tensor is created on the
    selected device, and with `show=True` the plot is closed after display.

`compile.py`

- Three commented-out debug `print` lines removed. Behaviour is unchanged.

`__init__.py`, `_version.py`, `auto_array.py` and `symbol.py` are identical to upstream.

## Dependencies

numpy, pandas, scipy, sympy, symengine and requests. PyTorch is needed for
`ArminSampler` / `MIKASAmpler`; httpx and ulid-py only for the cloud samplers
(`ZekeSampler`, `NQSSampler`, `NQSLocalSampler`).

Note: as in upstream, `PieckCompile` and `PieckSampler` download code over the network
and execute it. This project does not use them.
