"""Solve an edge QUBO with the bundled tytan and decode the spins into edges.

Importing this module also makes ``import tytan`` load the modified copy bundled in
``<repo>/tytan`` (see ``tytan/README.md``): the repository root is put at the front of
``sys.path``, so the bundled copy takes precedence over any tytan installed in
site-packages. The Python environment itself is not changed. Import this module
before any ``from tytan import ...``.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_TYTAN = REPO_ROOT / "tytan"

if sys.path[0] != str(REPO_ROOT):
    sys.path.insert(0, str(REPO_ROOT))

_loaded = sys.modules.get("tytan")
if _loaded is not None:
    _loaded_dir = Path(getattr(_loaded, "__file__", "") or "").resolve().parent
    if _loaded_dir != LOCAL_TYTAN:
        raise ImportError(
            f"tytan was already imported from {_loaded_dir} before solve_qubo ran. "
            f"Import solve_qubo before tytan so the bundled copy in {LOCAL_TYTAN} is used."
        )

import numpy as np  # noqa: E402
from tytan import sampler  # noqa: E402


def spins_to_edges(sol, edges):
    # 按 sp0, sp1, ... 顺序取出 value
    M = len(edges)
    y = np.array([int(sol.get(f"sp{k}", 0)) for k in range(M)], dtype=int)
    chosen_edges = [e for yk, e in zip(y, edges) if yk == 1]
    spin_state = np.array(list(map(int, sol.values())), dtype=int)
    return chosen_edges, spin_state


def solve_qubo(edges, qubo, dist_tensor_1dim,device,shots, T_num, init_state):
    """
       如果init_state=None,随机初始化自旋状态
       如果init_state!=None,按照init_state初始化自旋
       dist_tensor_1dim是将对角矩阵的上半矩阵提取出来然后展平为以维度
    """
    # サンプラー選択
    if device == 'CPU':
        solver = sampler.SASampler(seed=None)
    else:
        solver = sampler.ArminSampler(seed=None, mode='GPU', device='cuda:0', verbose=1)
    # サンプリング
    result = solver.run(
        qubo,
        init_state,
        dist_tensor_1dim,
        shots=shots,
        T_num=T_num,  # 迭代次数
        show=False,
    )
    # 8. 取出现次数最多的最优解
    best = result[0]  # 已按能量从低到高、出现频率降序排序
    sol, energy, count = best
    chosen_edges, spin_state = spins_to_edges(sol, edges)
    return chosen_edges, spin_state
