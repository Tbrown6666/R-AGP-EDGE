"""分组相关的函数（三个方法共用）：

- get_groups / get_groups_v2：用 QUBO 图划分把城市分组（GP / AGP）
- grp_seq：R-AGP-EDGE 的组访问顺序（按组质心求解，组多时分层）
- group_seq_by_edge_mapping：GP-EDGE / AGP-EDGE 的组访问顺序（按组间桥接代价求解）
- find_best_connection：按组的访问顺序把各组的路线桥接成一条完整路线
"""
import math

import numpy as np
import torch

from edge_tool import edge_solver, edge_to_path, find_bridge, merge_groups_with_bridge, tour_length_edge
from graph_partitioning import Graph_partitioning, Graph_partitioning_v2


def get_groups(labels, coords, power, a, b, T_num, device, shots):
    """
    递归二分，返回 2**power 个分组（组内元素是 0-based 下标，可直接用于 coords[idx]）。
    """
    N = len(labels)
    groups = [list(range(N))]
    target = 1 << int(power)

    while len(groups) < target:
        groups.sort(key=len, reverse=True)
        cur = groups.pop(0)
        if len(cur) <= 1:
            groups.insert(0, cur)
            break

        sub_labels = list(range(len(cur)))
        sub_coords = coords[cur]

        idx1, idx2 = Graph_partitioning(sub_labels, sub_coords, a, b, T_num, device, shots)

        if len(idx1) == 0 or len(idx2) == 0:
            groups.insert(0, cur)
            break

        g1 = [cur[i] for i in idx1]
        g2 = [cur[i] for i in idx2]
        groups.append(g1)
        groups.append(g2)

    return groups


def get_groups_v2(labels, coords, p, a, b, T_num, device, shots):
    """
    Recursively partition until reaching p groups.
    Returns groups as 0-based indices into coords.
    """
    p = int(p)
    if p < 1:
        raise ValueError("p must be >= 1")
    if p == 1:
        return [list(range(len(labels)))]

    def recurse(indices, group_count):
        if group_count == 1:
            return [indices]

        left_groups = group_count // 2
        right_groups = group_count - left_groups
        if left_groups == 0 or right_groups == 0:
            return [indices]

        size1 = int(round(len(indices) * (left_groups / group_count)))
        size1 = max(1, min(len(indices) - 1, size1))

        sub_labels = list(range(len(indices)))
        sub_coords = coords[indices]

        idx1, idx2 = Graph_partitioning_v2(
            sub_labels,
            sub_coords,
            a,
            b,
            T_num,
            device,
            shots,
            target_count=size1,
        )

        if len(idx1) == 0 or len(idx2) == 0:
            return [indices]

        g1 = [indices[i] for i in idx1]
        g2 = [indices[i] for i in idx2]

        return recurse(g1, left_groups) + recurse(g2, right_groups)

    return recurse(list(range(len(labels))), p)


def grp_seq(coords, groups, T_num1, T_num2, device, shots, w=100, tau=16):
    """
    根据 group 质心坐标，通过 QUBO 模型求出 group 的访问顺序。
    参数：
        coords : np.ndarray (N, 2)  所有城市坐标
        groups : list[list[int]]    各 group 的节点索引
        tau    : int                分层阈值 τ：group 数小于 τ 时直接求解，否则分层求解
    返回：
        group_order : list[int]     group 的访问顺序（最短路径顺序）
        total_length : float        路径总长度
    """
    def _path_to_cycle_edges(path):
        if len(path) <= 1:
            return []
        return [(path[i], path[(i + 1) % len(path)]) for i in range(len(path))]

    def _best_open_path_from_cycle(cycle_edges, n, starts):
        best = None
        for st in starts:
            try:
                p, rp = edge_to_path(cycle_edges, n, start=st, return_both=True)
            except Exception:
                continue
            if best is None:
                best = (p, rp)
                continue
            if st < starts[0]:
                best = (p, rp)
        if best is None:
            # fallback: 直接按自然顺序
            p = list(range(n))
            return p, p[::-1]
        return best

    def _choose_block_orientations(block_order, block_paths, points):
        """
        block_order: super-group 访问顺序（长度 K）
        block_paths: dict[sid] = (fwd_path, rev_path) ，元素是原 group id
        points: 原 group 的质心坐标 (M,2)
        返回：按 block_order 拼接后的全局 group 顺序（长度 M）
        """
        K = len(block_order)
        if K == 0:
            return []
        if K == 1:
            sid = block_order[0]
            fwd, rev = block_paths[sid]
            return fwd if len(fwd) >= len(rev) else rev

        def endpts(path):
            return path[0], path[-1]

        # 两种首块方向都试一遍，补上闭环代价，选更优
        best_cost = np.inf
        best_states = None
        for first_state in [0, 1]:  # 0=fwd, 1=rev
            dp = np.full((K, 2), np.inf, dtype=float)
            parent = np.full((K, 2), -1, dtype=int)
            dp[0, first_state] = 0.0

            for i in range(1, K):
                prev_sid = block_order[i - 1]
                cur_sid = block_order[i]
                prev_paths = block_paths[prev_sid]
                cur_paths = block_paths[cur_sid]

                for cur_state in [0, 1]:
                    cur_path = cur_paths[cur_state]
                    cur_start, _ = endpts(cur_path)
                    for prev_state in [0, 1]:
                        prev_path = prev_paths[prev_state]
                        _, prev_end = endpts(prev_path)
                        trans = np.linalg.norm(points[prev_end] - points[cur_start])
                        cand = dp[i - 1, prev_state] + trans
                        if cand < dp[i, cur_state]:
                            dp[i, cur_state] = cand
                            parent[i, cur_state] = prev_state

            first_sid = block_order[0]
            last_sid = block_order[-1]
            for last_state in [0, 1]:
                if not np.isfinite(dp[K - 1, last_state]):
                    continue
                first_path = block_paths[first_sid][first_state]
                last_path = block_paths[last_sid][last_state]
                first_start, _ = endpts(first_path)
                _, last_end = endpts(last_path)
                close_cost = np.linalg.norm(points[last_end] - points[first_start])
                total = dp[K - 1, last_state] + close_cost
                if total < best_cost:
                    best_cost = total
                    states = [0] * K
                    states[K - 1] = last_state
                    for i in range(K - 1, 0, -1):
                        states[i - 1] = int(parent[i, states[i]])
                    best_states = states

        if best_states is None:
            return [gid for sid in block_order for gid in block_paths[sid][0]]

        seq = []
        for i, sid in enumerate(block_order):
            state = best_states[i]
            seq.extend(block_paths[sid][state])
        return seq

    coords = np.asarray(coords)
    labels = list(range(len(groups)))
    centroids = np.array([coords[g].mean(axis=0) for g in groups], dtype=np.float32)
    M = len(labels)

    if M <= 2:
        return _path_to_cycle_edges(labels), centroids

    # 小规模保持原逻辑；大规模采用分层，降低 t_seq
    hierarchical_threshold = int(tau)
    if M < hierarchical_threshold:
        chosen_edges = edge_solver(
            labels,
            centroids,
            T_num1=T_num1,
            T_num2=T_num2,
            device=device,
            shots=shots,
            max_rounds=50,
            fixed_edge=None,
            w=w, fallback=True,
        )
        return chosen_edges, centroids

    # -------- 分层策略：先把 group 质心再次 graph partitioning --------
    top_k = int(round(np.sqrt(M)))
    top_k = max(2, min(M, top_k))
    top_groups = get_groups_v2(
        labels=list(range(M)),
        coords=torch.as_tensor(centroids, dtype=torch.float32),
        p=top_k,
        a=1,
        b=1.2,
        T_num=max(50, T_num1 // 2),
        device=device,
        shots=shots,
    )

    # top_groups: 每个 super-group 是若干原 group 的索引
    super_centroids = np.array([centroids[g].mean(axis=0) for g in top_groups], dtype=np.float32)
    super_labels = list(range(len(top_groups)))

    # 1) super-group 层顺序
    super_cycle_edges = edge_solver(
        super_labels,
        super_centroids,
        T_num1=max(50, T_num1 // 2),
        T_num2=max(30, T_num2 // 2),
        device=device,
        shots=shots,
        max_rounds=30,
        fixed_edge=None, fallback=True,
    )
    try:
        block_order, block_order_rev = edge_to_path(super_cycle_edges, len(top_groups), start=0, return_both=True)
        # 使用正向作为主序，内部方向由后续 DP 决定
        _ = block_order_rev
    except Exception:
        block_order = list(range(len(top_groups)))

    # 2) 每个 super-group 内顺序（记录正反两个开放路径）
    block_paths = {}
    for sid, members in enumerate(top_groups):
        if len(members) == 0:
            block_paths[sid] = ([], [])
            continue
        if len(members) == 1:
            block_paths[sid] = ([members[0]], [members[0]])
            continue

        local_centroids = centroids[members]
        local_cycle_edges = edge_solver(
            list(range(len(members))),
            local_centroids,
            T_num1=max(40, T_num1 // 3),
            T_num2=max(25, T_num2 // 3),
            device=device,
            shots=shots,
            max_rounds=20,
            fixed_edge=None,
            w=w, fallback=True,
        )
        try:
            local_path, local_path_rev = edge_to_path(local_cycle_edges, len(members), start=0, return_both=True)
        except Exception:
            local_path = list(range(len(members)))
            local_path_rev = local_path[::-1]

        fwd = [members[i] for i in local_path]
        rev = [members[i] for i in local_path_rev]
        block_paths[sid] = (fwd, rev)

    # 3) 方向联合选择并拼接为全局 group 顺序
    seq_global = _choose_block_orientations(block_order, block_paths, centroids)
    if len(seq_global) != M or len(set(seq_global)) != M:
        # 保险兜底：回退为原始扁平求解
        chosen_edges = edge_solver(
            labels,
            centroids,
            T_num1=T_num1,
            T_num2=T_num2,
            device=device,
            shots=shots,
            max_rounds=50,
            fixed_edge=None,
            w=w, fallback=True,
        )
        return chosen_edges, centroids

    chosen_edges = _path_to_cycle_edges(seq_global)
    return chosen_edges, centroids


def _dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _bridge_edge_cost(coords, bridge):
    return float(sum(_dist(coords[u], coords[v]) for (u, v) in bridge["new_edges"]))


def find_best_bridge_delta(coords, edges, seq_pair):
    """
    只选择“连接最优”的两条边（2-opt 最小 Δ）。

    参数
    ----
    coords : list[(x,y)]，坐标表，coords[i]=(xi, yi)
    edges  : list[list[(u,v)]], 每个子列表是一条环的边序列（(u,v) 是城市索引）
    seq_pair : (gA, gB) 指定在第 gA 与 gB 个 group 之间寻找

    返回
    ----
    dict:
      {
        'gA','gB',
        'edgeA': (uA, vA, idxA),   # A 组被切开的边（两端点及其在 A 边表中的索引）
        'edgeB': (uB, vB, idxB),   # B 组被切开的边 (两端点及其在B 边表中的索引)
        'mode' : 'noncross' 或 'cross',  # 采用的不交叉/交叉跨接
        'delta': float,            # 该方案的 Δ = 新连两边 - 被切两边
        'new_edges': ((x1,y1),(x2,y2))   # 连接后的两条新边（端点城市索引对）
      }
    """
    gA, gB = seq_pair
    EA, EB = edges[gA], edges[gB]
    best = None

    for ia, (a, a2) in enumerate(EA):
        pa, pa2 = coords[a], coords[a2]
        lenA = _dist(pa, pa2)

        for ib, (b, b2) in enumerate(EB):
            pb, pb2 = coords[b], coords[b2]
            lenB = _dist(pb, pb2)

            # 1) 不交叉： (a--b) + (a2--b2)
            new1 = _dist(pa, pb) + _dist(pa2, pb2)
            d1 = new1 - (lenA + lenB)

            # 2) 交叉：   (a--b2) + (a2--b)
            new2 = _dist(pa, pb2) + _dist(pa2, pb)
            d2 = new2 - (lenA + lenB)

            # 选这对边中更好的跨接
            if d1 <= d2:
                metric = d1
                mode = 'noncross'
                new_edges = ((a, b), (a2, b2))
            else:
                metric = d2
                mode = 'cross'
                new_edges = ((a, b2), (a2, b))

            cand = {
                'gA': gA, 'gB': gB,
                'edgeA': (a, a2),
                'edgeB': (b, b2),
                'mode': mode,
                'delta': float(metric),
                'new_edges': new_edges,
            }
            if (best is None) or (metric < best['delta']):
                best = cand
    return best


def group_seq_by_edge_mapping(groups, chosen_edge, coords, T_num1, T_num2, device, shots, w=100):
    """
    直接在 group 图上使用 edge mapping 求解访问顺序。
    group 间代价使用两组最优桥接方案对应的新连边总长度。
    """
    group_count = len(groups)
    labels = list(range(group_count))

    if group_count <= 1:
        return [], np.zeros((group_count, group_count), dtype=float)
    if group_count == 2:
        dist_groups = np.zeros((2, 2), dtype=float)
        bridge = find_best_bridge_delta(coords, chosen_edge, (0, 1))
        if bridge is None:
            raise RuntimeError("未能为两个 group 构造桥接代价。")
        cost = _bridge_edge_cost(coords, bridge)
        dist_groups[0, 1] = cost
        dist_groups[1, 0] = cost
        return [(0, 1)], dist_groups

    dist_groups = np.zeros((group_count, group_count), dtype=float)
    for i in range(group_count):
        for j in range(i + 1, group_count):
            bridge = find_best_bridge_delta(coords, chosen_edge, (i, j))
            if bridge is None:
                raise RuntimeError(f"未能为组对 {(i, j)} 构造桥接代价。")
            cost = _bridge_edge_cost(coords, bridge)
            dist_groups[i, j] = cost
            dist_groups[j, i] = cost

    chosen_edges = edge_solver(
        labels,
        None,
        T_num1=T_num1,
        T_num2=T_num2,
        device=device,
        shots=shots,
        max_rounds=50,
        fixed_edge=None,
        w=w, dist_matrix=dist_groups, fallback=False,
    )
    return chosen_edges, dist_groups


def reorder_edges_by_seq(chosen_edge, seq):
    # 检查索引是否越界
    if max(seq) >= len(chosen_edge) or min(seq) < 0:
        raise ValueError("seq 中存在无效组编号。")

    # 按顺序提取
    new_chosen_edge = [chosen_edge[g] for g in seq]
    return new_chosen_edge


def find_best_connection(groups,chosen_edge,seq_edge,dist):
    """
    :param groups: 输入分好的group
    :param chosen_edge: 输入计算好的每个group的TSP
    :param dist: 全局距离矩阵
    :return: 返回连接最优的chosen_edges和它的长度
    """
    seq_record = []
    total_length = dist.sum()
    chosen_edges_record = []
    # 存放“只有一条边”的小组，最后统一补回，避免在循环里重复追加
    one_edge = [edges[0] for edges in chosen_edge if len(edges) == 1]

    for t in range(len(groups)):
        try:
            seq, seq_rev = edge_to_path(seq_edge, len(groups), start=t, return_both=True)
        except ValueError:
            continue
        chosen_edge_seq = reorder_edges_by_seq(chosen_edge, seq)  # 将每个group的边按照seq排序
        chosen_edge_seq_rev = reorder_edges_by_seq(chosen_edge, seq_rev) # 将每个group的边按照seq_rev排序

        # 将每个group按照delta最小理论连接为1个完整的TSP
        for i in range(len(chosen_edge_seq) - 1):
            brg = find_bridge(dist, chosen_edge_seq[0], chosen_edge_seq[1])
            brg_rev=find_bridge(dist,chosen_edge_seq_rev[0], chosen_edge_seq_rev[1])
            chosen_edge_seq = merge_groups_with_bridge(chosen_edge_seq, brg)
            chosen_edge_seq_rev=merge_groups_with_bridge(chosen_edge_seq_rev, brg_rev)
        chosen_edges1 = chosen_edge_seq[0]  # [[]] -> []
        chosen_edges2 = chosen_edge_seq_rev[0] # [[]] -> []
        length1 = tour_length_edge(chosen_edges1, dist)
        length2 = tour_length_edge(chosen_edges2, dist)
        if length1<length2:
            seq_record=seq
            length=length1
            chosen_edges = chosen_edges1
        else:
            seq_record = seq_rev
            length=length2
            chosen_edges = chosen_edges2

        if length<=total_length:
            total_length = length
            chosen_edges_record=chosen_edges

    # 如果 seq_edge 全部起点都不合法，使用顺序兜底，避免整次实验中断
    if not chosen_edges_record and len(chosen_edge) > 0:
        seq_record = list(range(len(groups)))
        chosen_edge_seq = reorder_edges_by_seq(chosen_edge, seq_record)
        for _ in range(len(chosen_edge_seq) - 1):
            brg = find_bridge(dist, chosen_edge_seq[0], chosen_edge_seq[1])
            chosen_edge_seq = merge_groups_with_bridge(chosen_edge_seq, brg)
        chosen_edges_record = chosen_edge_seq[0]

    # 如果存在单独两个点组成的组，最后把那条边加回去（并去重）
    if one_edge:
        seen = set()
        merged = []
        for u, v in (chosen_edges_record + one_edge):
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in seen:
                seen.add((a, b))
                merged.append((u, v))
        chosen_edges_record = merged

    return chosen_edges_record,seq_record
