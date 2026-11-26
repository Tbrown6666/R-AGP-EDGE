import os
import torch
import solve_qubo  # noqa: F401  # sets up the bundled tytan: must precede the tytan import
from tytan import Compile, sampler, symbols_list
from file_tool import read_tsp_coordinates


def dist_calculate(coords):
    coords_t = torch.as_tensor(coords, dtype=torch.float32)
    return torch.cdist(coords_t, coords_t, p=2)


def Graph_partitioning(labels, coords, a, b, T_num, device, shots):
    coords = torch.as_tensor(coords, dtype=torch.float32)
    dist = dist_calculate(coords)
    dist_min = dist[0, 1]
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i == j:
                continue
            if dist[i, j] < dist_min:
                dist_min = dist[i, j]

    x_min, y_min = coords.min(dim=0).values
    x_max, y_max = coords.max(dim=0).values
    d_th = torch.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2) / 4
    E_GP = (dist < d_th).int()
    E_GP2 = (dist > 2 * d_th).int()
    E_GP3 = (dist > 3 * d_th).int()
    s = symbols_list([len(labels)], "s{}")
    H_GP = 0
    H_GP += a * (sum(2 * s - 1)) ** 2

    for u in range(len(labels)):
        for v in range(len(labels)):
            if E_GP[u, v] == 1:
                H_GP += b * (s[u] - s[v]) ** 2
            if E_GP2[u, v] == 1:
                H_GP += b * (1 - s[u] - s[v]) ** 2
            if E_GP3[u, v] == 1:
                H_GP += b * (1 - s[u] - s[v]) ** 2

    qubo, offset = Compile(H_GP).get_qubo()

    if device == "CPU":
        solver = sampler.SASampler(seed=None)
    else:
        solver = sampler.ArminSampler(seed=None, mode="GPU", device="cuda:0", verbose=1)

    result = solver.run(
        qubo,
        init_state=None,
        dist_tensor_1dim=None,
        shots=shots,
        T_num=T_num,
        show=False,
    )

    best = result[0]
    sol, energy, count = best
    group1, group2 = [], []
    for key, value in sol.items():
        city_idx = int(key[1:])
        if value == 1:
            group1.append(city_idx)
        else:
            group2.append(city_idx)
    return group1, group2


def Graph_partitioning_v2(labels, coords, a, b, T_num, device, shots, target_count=None):
    coords = torch.as_tensor(coords, dtype=torch.float32)
    dist = dist_calculate(coords)
    dist_min = dist[0, 1]
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i == j:
                continue
            if dist[i, j] < dist_min:
                dist_min = dist[i, j]
                c1 = i
                c2 = j

    x_min, y_min = coords.min(dim=0).values
    x_max, y_max = coords.max(dim=0).values
    d_th = torch.sqrt((x_max - x_min) ** 2 + (y_max - y_min) ** 2) / 4
    E_GP = (dist < d_th).int()
    E_GP2 = (dist > 2 * d_th).int()
    E_GP3 = (dist > 3 * d_th).int()
    s = symbols_list([len(labels)], "s{}")
    if target_count is None:
        target_count = len(labels) // 2

    H_GP = 0
    H_GP += a * (sum(s) - float(target_count)) ** 2

    for u in range(len(labels)):
        for v in range(len(labels)):
            if E_GP[u, v] == 1:
                H_GP += b * (s[u] - s[v]) ** 2
            if E_GP2[u, v] == 1:
                H_GP += b * (1 - s[u] - s[v]) ** 2
            if E_GP3[u, v] == 1:
                H_GP += b * (1 - s[u] - s[v]) ** 2

    qubo, offset = Compile(H_GP).get_qubo()

    if device == "CPU":
        solver = sampler.SASampler(seed=None)
    else:
        solver = sampler.ArminSampler(seed=None, mode="GPU", device="cuda:0", verbose=1)

    result = solver.run(
        qubo,
        init_state=None,
        dist_tensor_1dim=None,
        shots=shots,
        T_num=T_num,
        show=False,
    )

    best = result[0]
    sol, energy, count = best
    group1, group2 = [], []
    for key, value in sol.items():
        city_idx = int(key[1:])
        if value == 1:
            group1.append(city_idx)
        else:
            group2.append(city_idx)
    return group1, group2


def main():
    from gp_tool import get_groups_v2  # imported here because gp_tool imports this module

    tsp_path = os.path.join(os.path.dirname(__file__), os.pardir, "alltsp", "bays29.tsp")
    labels, coords = read_tsp_coordinates(tsp_path)

    groups = get_groups_v2(labels, coords, p=2, a=1, b=1.5, T_num=100, device="CPU", shots=1)


if __name__ == "__main__":
    main()
