"""

此文件用于存放edge mapping（边映射）所需要的函数

"""
import numpy as np
import torch
import networkx as nx
from scipy.spatial.distance import cdist

from solve_qubo import solve_qubo  # also sets up the bundled tytan: must precede the tytan import
from tytan import Compile, symbols_list


def build_edge_index(N):
    """
    构造 N 个城市的边索引表:
    - idx[i][j] 给出边 (i,j) 在 sp 里的下标 (i<j)，否则 -1
    - edges: list，按顺序列出 (i,j) 对应 sp[k]
    """
    idx = -np.ones((N, N), dtype=int)
    edges = []
    k = 0
    for i in range(N):
        for j in range(i + 1, N):
            idx[i, j] = k
            edges.append((i, j))
            k += 1
    return idx, edges

def tour_length_edge(chosen_edges, dist):
    """ 简单相加：每条选中边的距离之和 """
    L = 0.0
    for i, j in chosen_edges:
        L += float(dist[i, j])
    return L

def get_dist_tensor(dist, device="CPU"):  #将距离矩阵变成一位数组的tensor形式
    # 只保留上三角（i < j）
    dist_upper = np.triu(dist, k=1)  # k=1 表示不含对角线
    # 提取非零上三角的元素
    dist_diagon = dist_upper[dist_upper > 0]
    # 只有 GPU 模式（ArminSampler）会用到这个张量；CPU 模式（SASampler）不使用它，放在 CPU 上，不去初始化 CUDA
    torch_device = 'cuda:0' if device != 'CPU' and torch.cuda.is_available() else 'cpu'
    dist_diagon_tensor = torch.tensor(dist_diagon, dtype=torch.float32, device=torch_device)
    return dist_diagon_tensor

def is_single_hamiltonian_cycle(G, N):
    """
    判定 G 是否为覆盖 N 个节点的单一哈密顿回路：
    - 连通（一个连通分量）
    - 覆盖所有 N 个节点
    - 每个节点度=2
    - 边数 = N
    """
    if G.number_of_nodes() != N:
        return False
    if len(list(nx.connected_components(G))) != 1:
        return False
    if any(deg != 2 for _, deg in G.degree()):
        return False
    if G.number_of_edges() != N:
        return False
    return True

def degree_detect(chosen_edges, N, required_degree=2):
    """
    无向图度约束检测
    ----------
    chosen_edges : list of (u,v)
        已选中的无向边 (允许 (u,v) 或 (v,u)，函数会规范化)
    N : int
        节点总数（必须传，否则孤立点会漏掉）
    required_degree : int, default=2
        每个节点期望的度数（TSP=2）

    Returns
    -------
    viol_count : int        # 违约节点个数
    viol_nodes : list[int]  # 违约节点编号（升序）
    degrees    : list[int]  # 每个节点的度
    """
    # 1. 边规范化成 (min,max)，去掉自环
    undirected = set()
    for u, v in chosen_edges:
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        undirected.add((a, b))

    # 2. 度数统计
    deg = [0] * N
    for a, b in undirected:
        if 0 <= a < N and 0 <= b < N:
            deg[a] += 1
            deg[b] += 1

    # 3. 找出违约节点
    viol_nodes = [i for i in range(N) if deg[i] != required_degree]
    return len(viol_nodes), viol_nodes, deg

def edge_to_path(chosen_edges, N, start=None, required_degree=2, return_both=True):
    """
    将无向边列表转换为按序节点序列（不闭合）
    若 return_both=True，则返回 (正向路径, 反向路径)
    """
    # ---- 1) 度检查
    viol_count, viol_nodes, degrees = degree_detect(
        chosen_edges, N, required_degree=required_degree
    )
    if N > 2:
        if viol_count > 0:
            detail = ", ".join(f"{i}:度={degrees[i]}" for i in viol_nodes)
            raise ValueError(f"不满足度约束（期望度={required_degree}）：{detail}")

    # ---- 2) 建图 ----
    undirected = set()
    for u, v in chosen_edges:
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        undirected.add((a, b))

    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(list(undirected))

    if N > 2:
        # ---- 3) 判定是否为单一哈密顿回路 ----
        if not is_single_hamiltonian_cycle(G, N):
            comps = len(list(nx.connected_components(G)))
            m = G.number_of_edges()
            deg_bad = [n for n, d in G.degree() if d != 2]
            raise ValueError(
                "不是完整回路（可能不连通/存在子回路/未覆盖所有节点）。"
                f" 分量数={comps}，边数={m}，异常度节点={deg_bad}"
            )

    # ---- 4) 走出不闭合的有序路径（正向）----
    if start is None:
        start = min(G.nodes)

    path = [start]
    prev = None
    curr = start
    used = set()
    total_edges = G.number_of_edges()  # 等于 N

    while True:
        nxt = None
        for nb in G.neighbors(curr):
            e = (min(curr, nb), max(curr, nb))
            if nb != prev and e not in used:
                # 不走回到起点的最后一条边
                if nb == start:
                    continue
                nxt = nb
                used.add(e)
                break

        if nxt is None:
            break

        path.append(nxt)
        prev, curr = curr, nxt

    if N > 2:
        if len(path) != N or len(used) != total_edges - 1 or path[0] == path[-1]:
            raise ValueError("内部异常：未能生成非闭合路径。")

        # ---- 小图特判：只有两点一条边的情况 ----
    if len(path) == 2:
        # path 比如 [0,1]
        if not return_both:
            return path
        rev_path = path[::-1]  # [1,0]
        return path, rev_path

        # ---- 普通情况 ----
    if not return_both:
        return path

        # 构造反向路径（同一起点，反方向绕一圈）
    cycle = path + [start]  # [v0,...,v_{N-1}, v0]
    rev_cycle = cycle[::-1]  # [v0, ..., v0]
    rev_path = rev_cycle[:-1]  # 去掉最后的 v0 -> 得到长度 N 的开放路径

    return path, rev_path

def adding_method_v1(groups, dist):
    """
    从 groups 中选出节点数最少或最多的两个 group，
    并返回这两个 group 之间距离最小的前 k 对点（从小到大）。
    Parameters
    ----------
    groups : list[set[int]]
        例如 [{0,1,7}, {2,3,4,5,6,11,12,13}, {8,9,10}]
    dist   : np.ndarray
        (N,N) 距离矩阵
    k      : int
        返回前 k 对最近点
    mode   : str, optional
        'smallest' → 选节点数最少的两个 group（默认）
        'largest'  → 选节点数最多的两个 group

    Returns
    -------
    pairs : np.ndarray, shape (m, 2)
        [[u1, v1], [u2, v2], ...]
        u 来自第一个 group，v 来自第二个 group
    dists : np.ndarray, shape (m,)
        对应的距离（从小到大）
    """
    k=1
    mode = 'smallest'
    if len(groups) < 2:
        raise ValueError("groups 数量不足 2。")

    #  按 group 大小排序（根据 mode 决定顺序）
    reverse_flag = (mode == 'largest')
    sizes = sorted(((i, len(g)) for i, g in enumerate(groups)), key=lambda x: x[1], reverse=reverse_flag)

    g1_idx, g2_idx = sizes[0][0], sizes[1][0]

    A = sorted(groups[g1_idx])
    B = sorted(groups[g2_idx])
    if len(A) == 0 or len(B) == 0:
        raise ValueError("存在空的 group。")

    #  子矩阵 A×B
    sub = dist[np.ix_(A, B)]
    m = min(k, sub.size)

    #  找出最小的前 m 个距离
    flat = sub.ravel()
    part_idx = np.argpartition(flat, m-1)[:m]
    order = np.argsort(flat[part_idx])
    topk_flat_idx = part_idx[order]

    #  映射回原节点编号
    ia, ib = np.unravel_index(topk_flat_idx, sub.shape)
    pairs = np.column_stack((np.array(A, int)[ia], np.array(B, int)[ib]))
    dists = flat[topk_flat_idx]

    pairs = np.asarray(pairs).reshape(-1, 2)
    pairs = [tuple(map(int, e)) for e in pairs.tolist()]  # -> list[tuple]

    dis = np.asarray(dists).reshape(-1).tolist()  # -> list[float]
    return pairs, dis

#从全局映射到局部
def map_edges_to_local(edges, window):
    """
    edges: list[[u,v], ...]  # 全局编号
    window: list[int]        # 窗口内的全局编号序列
    return: list[[i,j], ...] # 对应的局部下标
    """
    pos = {node: i for i, node in enumerate(window)}
    local = []
    missing = []
    for u, v in edges:
        iu = pos.get(u, None)
        iv = pos.get(v, None)
        if iu is None or iv is None:
            missing.append(([u, v], (iu, iv)))
        else:
            local.append([iu, iv])

    if missing:
        # 如果你更想静默跳过缺失，可以改成 return local, missing
        raise ValueError(f"以下边的端点不在窗口中: {missing}")
    return local


def find_bridge(dist, groupA, groupB):
    best = None

    for (a, b) in groupA:
        for (c, d) in groupB:
            base = dist[a, b] + dist[c, d]

            # 两种接法
            delta_non = dist[a, c] + dist[b, d] - base   # (a-c, b-d)
            delta_cross = dist[a, d] + dist[b, c] - base # (a-d, b-c)

            # 选更小的；相等时偏好 noncross
            if delta_non <= delta_cross:
                cand = {
                    'edgeA': (a, b), 'edgeB': (c, d),
                    'mode': 'noncross',
                    'delta': delta_non,
                    'new_edges': ((a, c), (b, d)),
                }
            else:
                cand = {
                    'edgeA': (a, b), 'edgeB': (c, d),
                    'mode': 'cross',
                    'delta': delta_cross,
                    'new_edges': ((a, d), (b, c)),
                }

            if (best is None) or (cand['delta'] < best['delta']):
                best = cand
    return best


def merge_groups_with_bridge(chosen_edge,  bridge,i=0, j=1):
    """
    chosen_edge: list[list[tuple]]  # 每组是一堆无向边
    i, j: 需要合并的两组索引（i<j）
    bridge: {'edgeA':(a,b),'edgeB':(c,d),'new_edges':((x1,y1),(x2,y2)), ...}

    返回：
      new_chosen_edge: 合并后的列表（长度 -1）
      merged_group: 合并得到的新组边列表
    """
    assert 0 <= i < j < len(chosen_edge)

    def norm(e):
        a, b = e
        return (a, b) if a < b else (b, a)

    # 取出两组并归一化为集合方便加减
    A = {norm(e) for e in chosen_edge[i]}
    B = {norm(e) for e in chosen_edge[j]}

    # 删掉被切开的两条旧边
    A.discard(norm(bridge['edgeA']))
    B.discard(norm(bridge['edgeB']))

    # 合并并加入两条新桥
    merged = A | B
    for e in bridge['new_edges']:
        merged.add(norm(e))

    merged_group = sorted(merged)   # 可按需要排序，或改成 list(merged)

    # 替换 i，删除 j（注意先替换再删）
    new_chosen = list(chosen_edge)
    new_chosen[i] = merged_group
    del new_chosen[j]

    return new_chosen


def check_degree_constraint(edge_list, num_nodes, required_degree=2):
    degrees = [0] * num_nodes
    seen_edges = set()

    for u, v in edge_list:
        if u == v:
            return False, f"self_loop=({u}, {v})"
        if u < 0 or u >= num_nodes or v < 0 or v >= num_nodes:
            return False, f"out_of_range_edge=({u}, {v})"

        edge = (u, v) if u < v else (v, u)
        if edge in seen_edges:
            return False, f"duplicate_edge={edge}"
        seen_edges.add(edge)

        degrees[u] += 1
        degrees[v] += 1

    bad_degrees = [(node, degree) for node, degree in enumerate(degrees) if degree != required_degree]
    if bad_degrees:
        return False, f"bad_degrees={bad_degrees}"

    return True, ""


def validate_tour_edges(edge_list, num_nodes, required_degree=2):
    if len(edge_list) != num_nodes:
        return False, f"edge_count_mismatch(expected={num_nodes}, actual={len(edge_list)})"

    degree_ok, degree_error = check_degree_constraint(edge_list, num_nodes, required_degree=required_degree)
    if not degree_ok:
        return False, degree_error

    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    graph.add_edges_from(edge_list)

    if not nx.is_connected(graph):
        component_sizes = sorted((len(component) for component in nx.connected_components(graph)), reverse=True)
        return False, f"disconnected_components={component_sizes}"

    bad_graph_degrees = [(node, degree) for node, degree in graph.degree() if degree != required_degree]
    if bad_graph_degrees:
        return False, f"graph_bad_degrees={bad_graph_degrees}"

    return True, ""


class qubo_solver_for_edge:
    def __init__(self, loc_labels, coords, loc_w, dist_matrix=None):
        self.labels = loc_labels
        self.labels_loc={lab: i for i, lab in enumerate(loc_labels)} #全局映射编号到局部映射编号
        if dist_matrix is None:
            self.dist = cdist(coords, coords, metric='euclidean')
        else:
            self.dist = np.asarray(dist_matrix, dtype=float)
        self.w = float(loc_w)
        self.N = len(self.labels)  #解决的城市数量
        self.M = self.N * (self.N - 1) // 2  #需要使用的自旋数量
        self.idx, self.edges = build_edge_index(self.N)
        self.sp = symbols_list([self.M], 'sp{}')  #一维ising
        self._H_base = None  # 缓存基础能量

    def build_org_hamiltonian(self,degree1_constraint=None):
        if self._H_base is not None:
            return self._H_base
        H = 0
        # 距离代价
        for k, (i, j) in enumerate(self.edges):  # i<j
            H += float(self.dist[i, j]) * self.sp[k]
        # 度约束
        for i in range(self.N):
            deg_i = 0
            for j in range(self.N):
                if j == i:
                    continue
                a, b = (i, j) if i < j else (j, i)
                k = self.idx[a, b]
                deg_i += self.sp[k]
            H += self.w * (deg_i - 2) ** 2
        self._H_base = H
        return H


    def build_new_hamiltonian(self, H, cutting_edges=None, connecting_edges=None,
                              cut_penalty=100.0, conn_penalty=100.0):
        # 统一规范成 (a<b)
        if cutting_edges:
            for u, v in cutting_edges:
                a, b = (u, v) if u < v else (v, u)
                k = self.idx[a, b]
                H += float(cut_penalty) * (self.sp[k] ** 2)

        if connecting_edges:
            for u, v in connecting_edges:
                a, b = (u, v) if u < v else (v, u)
                k = self.idx[a, b]
                H += float(conn_penalty) * ((self.sp[k] - 1) ** 2)
        return H


def _edges_from_order(order):
    n = len(order)
    if n <= 1:
        return []
    return [(order[i], order[(i + 1) % n]) for i in range(n)]


def _nn_cycle_edges_from_dist(dist):
    """
    基于距离矩阵的确定性最近邻兜底，返回局部索引边。
    """
    n = dist.shape[0]
    if n <= 1:
        return []
    best_order = None
    best_len = np.inf
    for start in range(n):
        unvisited = set(range(n))
        unvisited.remove(start)
        order = [start]
        cur = start
        while unvisited:
            nxt = min(unvisited, key=lambda j: (float(dist[cur, j]), j))
            order.append(nxt)
            unvisited.remove(nxt)
            cur = nxt
        L = 0.0
        for i in range(n):
            a = order[i]
            b = order[(i + 1) % n]
            L += float(dist[a, b])
        if L < best_len:
            best_len = L
            best_order = order
    return _edges_from_order(best_order)


def edge_solver(labels, coords, T_num1, T_num2, device, shots, max_rounds=20, fixed_edge=None, w=100,
                *, fallback, dist_matrix=None):
    """
    T_num1为第一次退火的时长,建议设定的长一点
    T_num2为内循环退火的时长，通常会重复多次，可以设定的短一点
    max_rounds为内循环的最大次数，超过这个次数会自动跳出程序，防卡死
    fixed_edge为锁定哪条边必定访问，None代表不做fix操作
    dist_matrix: 预先给定的距离矩阵（第 i,j 项是 labels[i] 与 labels[j] 之间的连接代价）；
                 给定时不使用 coords（原 GP_EDGE.edge_solver_from_dist 的用法）。
    fallback（必须显式指定）:
        True  —— R-AGP-EDGE / AGP-EDGE 的行为：解已连通但还不是单一回路时重新退火（停滞重试）；
                 最终仍未形成单一回路且没有锁定边时，打印日志并改用最近邻路线兜底。
        False —— GP-EDGE 的行为：遇到上述情况直接结束循环，不重试、不兜底。
    """

    labels = list(labels)
    nums = len(labels)
    if nums <= 0:
        return []
    if nums == 1:
        return [(labels[0], labels[0])]
    if nums == 2:
        return [(labels[0], labels[1])]

    builder = qubo_solver_for_edge(loc_labels=labels, coords=coords, loc_w=w, dist_matrix=dist_matrix)  # loc_w 是度约束
    edges = builder.edges
    dist_tensor_1dim = get_dist_tensor(builder.dist, device)  #得到tensor形的距离矩阵以便于在gpu中计算出长度

    H = builder.build_org_hamiltonian()  # 构建初始的哈密顿能量公式，初始自旋状态设为随机

    #如果锁定了边
    if fixed_edge is not None:
        fixed_edge_local = map_edges_to_local(fixed_edge, labels)  #映射为局部变量
        H = builder.build_new_hamiltonian(H, connecting_edges=fixed_edge_local, conn_penalty=50)

    qubo_org, offset = Compile(H).get_qubo()
    init_state = None
    chosen_edges, spin_state = solve_qubo(edges, qubo_org, dist_tensor_1dim, device=device, shots=shots, T_num=T_num1,
                                          init_state=init_state)

    stall_count = 0
    for round in range(max_rounds):
        G = nx.Graph()
        G.add_edges_from(chosen_edges)

        if is_single_hamiltonian_cycle(G, nums):
            break
        # --- 计算需要连接的两点 ---
        groups = list(nx.connected_components(G))
        if len(groups) < 2:
            if not fallback:
                break
            # 已连通但未形成单一哈密顿环：先尝试重采样，而不是直接退出
            stall_count += 1
            qubo_retry, _ = Compile(H).get_qubo()
            chosen_edges, spin_state = solve_qubo(
                edges,
                qubo_retry,
                dist_tensor_1dim,
                device=device,
                shots=shots,
                T_num=T_num2,
                init_state=spin_state,
            )
            if stall_count >= max(3, max_rounds // 3):
                break
            continue

        pairs, dis = adding_method_v1(groups, builder.dist)
        stall_count = 0

        H = builder.build_new_hamiltonian(H, connecting_edges=pairs, conn_penalty=float(10 * sum(dis) / len(dis)))
        qubo_new, offset = Compile(H).get_qubo()
        chosen_edges, spin_state = solve_qubo(edges, qubo_new, dist_tensor_1dim, device=device, shots=shots, T_num=T_num2,
                                              init_state=spin_state)

    if fallback:
        # 最终一致性检查：避免返回不可还原的非单环结果
        G_final = nx.Graph()
        G_final.add_edges_from(chosen_edges)
        if not is_single_hamiltonian_cycle(G_final, nums) and fixed_edge is None:
            print(
                f"[R-AGP-EDGE fallback] edge_solver: annealing did not form a single Hamiltonian cycle "
                f"for {nums} cities (max_rounds={max_rounds}); using the nearest-neighbour tour instead.",
                flush=True,
            )
            chosen_edges = _nn_cycle_edges_from_dist(builder.dist)

    org_chosen_edges = []
    for u, v in chosen_edges:
        org_chosen_edges.append((labels[u], labels[v]))
    return org_chosen_edges


def main():
    print("This is the edge tool")

if __name__ == "__main__":
    main()
