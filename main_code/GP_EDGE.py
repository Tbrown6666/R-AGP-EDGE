import matplotlib.pyplot as plt
import torch
import os
import re
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from scipy.spatial.distance import cdist
import math
import time

from file_tool import format_duration, parse_run_args, read_tsp_coordinates
from edge_tool import edge_solver, tour_length_edge, validate_tour_edges
from gp_tool import find_best_connection, get_groups, group_seq_by_edge_mapping
from plot_tool import plot_edges, plot_groups, plot_groups_and_edges

# 结果统一写到 <repo>/output/GP-EDGE（与运行时的工作目录无关）
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output" / "GP-EDGE"

# ---------------------------------------------------------------------------
# 直接运行本文件时使用的设置。命令行给出的选项优先（例如 --tsp eil101.tsp --w 3000）。
# 参数扫描：每个参数写成列表，程序会跑所有参数组合，每组重复 repeats 次。
# ---------------------------------------------------------------------------
RUN_CONFIG = {
    "tsp": "ch150.tsp",
    "repeats": 100,
    "device": "CPU",       # "CPU" or "GPU"
    "shots": 1,
    "parallel": False,
    "max_workers": min(8, os.cpu_count() or 1),
    "show": False,
    "resume": True,        # 已有同名 progress 文件时接着上次的记录跑
    "b": [1],              # graph-partitioning weight
    "w": [10000],          # degree-constraint weight
    "grp_num": [32],       # number of groups: must be a power of two (recursive bisection)
    "T_grp": [200],        # annealing steps for graph partitioning
    "T_stsp": [200],       # annealing steps for the sub-TSPs
    "T_con": [300],        # annealing steps for ordering/connecting the groups
}
# 参数扫描的例子：
#   "b": [1.5, 2, 2.5, 3, 3.5], "w": [100, 10000], "grp_num": [2],
#   "T_grp": [50], "T_stsp": [50, 100, 150, 200], "T_con": [40, 80, 120, 160]


SUCCESS_LINE_RE = re.compile(
    r"^config=(?P<config_id>\d+)\s+rep=(?P<rep>\d+)\s+"
    r"\(.*\)\s+length=(?P<length>[-+0-9.eE]+)\s+.*\b"
    r"t_total=(?P<t_total>[-+0-9.eE]+)s\s+(?:groups=.*\s+)?chosen_edges=(?P<chosen_edges>.+)$"
)
GROUP_DETAILS_RE = re.compile(
    r"\bgroups=(?P<groups>.*?)\s+"
    r"(?:group_edges=(?P<group_edges>.*?)\s+)?chosen_edges="
)
ERROR_LINE_RE = re.compile(
    r"^config=(?P<config_id>\d+)\s+rep=(?P<rep>\d+)\s+\(.*\)\s+"
    r"(?:.*?t_total=(?P<t_total>[-+0-9.eE]+)s\s+)?ERROR="
)


def load_resume_state(sol_path, config_stats, repeats, initial_best_length):
    """
    从已有 progress txt 恢复已完成的 trial，避免中断后从头重跑。
    仅解析单次 trial 结果行；配置汇总和总汇总行会自动忽略。
    """
    completed_trials = set()
    restored_valid_runs = 0
    restored_length_sum = 0.0
    restored_time_sum = 0.0
    restored_best_length = initial_best_length
    restored_best_config = None
    restored_best_chosen_edges = None
    restored_best_groups = None
    restored_best_group_edges = None
    restored_best_rep = None

    if not sol_path.is_file():
        return {
            "completed_trials": completed_trials,
            "valid_runs": restored_valid_runs,
            "length_sum": restored_length_sum,
            "time_sum": restored_time_sum,
            "best_length": restored_best_length,
            "best_config": restored_best_config,
            "best_chosen_edges": restored_best_chosen_edges,
            "best_groups": restored_best_groups,
            "best_group_edges": restored_best_group_edges,
            "best_rep": restored_best_rep,
        }

    with open(sol_path, "r") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line.startswith("config="):
                continue

            success_match = SUCCESS_LINE_RE.match(line)
            if success_match:
                cid = int(success_match.group("config_id"))
                rep_zero_based = int(success_match.group("rep")) - 1
                key = (cid, rep_zero_based)
                if key in completed_trials or cid not in config_stats:
                    continue

                cstat = config_stats[cid]
                total_length = float(success_match.group("length"))
                t_total_ms = float(success_match.group("t_total")) * 1000.0
                chosen_edges_text = success_match.group("chosen_edges")
                try:
                    chosen_edges = ast.literal_eval(chosen_edges_text)
                except (SyntaxError, ValueError):
                    chosen_edges = None

                completed_trials.add(key)
                cstat["finished_repeats"] += 1
                cstat["sum_length"] += total_length
                cstat["sum_time"] += t_total_ms
                cstat["valid_repeats"] += 1
                if total_length < cstat["best_length"]:
                    cstat["best_length"] = total_length

                restored_valid_runs += 1
                restored_length_sum += total_length
                restored_time_sum += t_total_ms
                if total_length < restored_best_length:
                    group_details_match = GROUP_DETAILS_RE.search(line)
                    restored_groups = None
                    restored_group_edges = None
                    if group_details_match:
                        try:
                            restored_groups = ast.literal_eval(group_details_match.group("groups"))
                            group_edges_text = group_details_match.group("group_edges")
                            if group_edges_text is not None:
                                restored_group_edges = ast.literal_eval(group_edges_text)
                        except (SyntaxError, ValueError):
                            restored_groups = None
                            restored_group_edges = None

                    restored_best_length = total_length
                    restored_best_config = {
                        "b": cstat["cfg"]["b"],
                        "w": cstat["cfg"]["w"],
                        "grp_num": cstat["cfg"]["grp_num"],
                        "T_grp": cstat["cfg"]["T_grp"],
                        "T_stsp": cstat["cfg"]["T_stsp"],
                        "T_con": cstat["cfg"]["T_con"],
                    }
                    restored_best_chosen_edges = chosen_edges
                    restored_best_groups = restored_groups
                    restored_best_group_edges = restored_group_edges
                    restored_best_rep = rep_zero_based + 1
                continue

            error_match = ERROR_LINE_RE.match(line)
            if error_match:
                cid = int(error_match.group("config_id"))
                rep_zero_based = int(error_match.group("rep")) - 1
                key = (cid, rep_zero_based)
                if key in completed_trials or cid not in config_stats:
                    continue
                completed_trials.add(key)
                config_stats[cid]["finished_repeats"] += 1

    for cid, cstat in config_stats.items():
        if cstat["finished_repeats"] > repeats:
            cstat["finished_repeats"] = repeats
        if cstat["valid_repeats"] > repeats:
            cstat["valid_repeats"] = repeats

    return {
        "completed_trials": completed_trials,
        "valid_runs": restored_valid_runs,
        "length_sum": restored_length_sum,
        "time_sum": restored_time_sum,
        "best_length": restored_best_length,
        "best_config": restored_best_config,
        "best_chosen_edges": restored_best_chosen_edges,
        "best_groups": restored_best_groups,
        "best_group_edges": restored_best_group_edges,
        "best_rep": restored_best_rep,
    }
def _is_power_of_two(value):
    value = int(value)
    return value > 0 and (value & (value - 1)) == 0


def _group_count_to_power(group_count):
    group_count = int(group_count)
    if not _is_power_of_two(group_count):
        raise ValueError(f"group_count must be a power of two, got {group_count}")
    return int(math.log2(group_count))


def run_single_trial(task):
    """
    单次实验任务（可被多进程调用）。
    """
    config_id = task["config_id"]
    rep = task["rep"]
    b = task["b"]
    w = task["w"]
    grp_num = task["grp_num"]
    T_grp = task["T_grp"]
    T_stsp = task["T_stsp"]
    T_con = task["T_con"]
    labels = task["labels"]
    coords = task["coords"]
    dist = task["dist"]
    device = task["device"]
    shots = task["shots"]
    show = task["show"]

    trial_start = time.perf_counter()
    t_grp_annealing = 0.0
    t_small_tsp_annealing = 0.0
    t_seq = 0.0

    try:
        if not _is_power_of_two(grp_num):
            raise ValueError(f"grp_num must be a power of two for recursive binary splitting, got {grp_num}")
        grp_power = _group_count_to_power(grp_num)

        coords_t = torch.from_numpy(coords)

        t0 = time.perf_counter()
        groups = get_groups(labels, coords_t, power=grp_power, a=1, b=b, T_num=T_grp, device=device, shots=shots)
        t1 = time.perf_counter()
        t_grp_annealing = t1 - t0

        if show:
            plot_groups(coords, groups)

        t2 = time.perf_counter()
        chosen_edge = []
        for grp in range(len(groups)):
            c = edge_solver(groups[grp], coords[groups[grp]], device=device, shots=shots, T_num1=T_stsp, T_num2=T_stsp, w=w, fallback=False)
            chosen_edge.append(c)
        t3 = time.perf_counter()
        t_small_tsp_annealing = t3 - t2

        # 保存为普通 Python 类型，供主进程最终只打印最佳 trial 的 GP 信息。
        groups_result = [tuple(int(city) for city in group) for group in groups]
        group_edges_result = [
            [(int(u), int(v)) for u, v in edges]
            for edges in chosen_edge
        ]

        if show:
            plot_groups_and_edges(coords, groups, chosen_edge)

        t4 = time.perf_counter()
        seq_edge, _group_dist = group_seq_by_edge_mapping(
            groups,
            chosen_edge,
            coords,
            T_num1=T_con,
            T_num2=T_con,
            device=device,
            shots=shots,
            w=w,
        )
        chosen_edges, seq_record = find_best_connection(groups, chosen_edge, seq_edge, dist)
        t5 = time.perf_counter()
        t_seq = t5 - t4

        if show:
            ax = plot_edges(coords, chosen_edges)
            plt.show()

        t_total = (t_seq + t_small_tsp_annealing + t_grp_annealing)
        t_total_ms = t_total * 1000

        tour_ok, tour_error = validate_tour_edges(chosen_edges, len(labels))
        if not tour_ok:
            err_line = (
                f"config={config_id} rep={rep + 1} "
                f"(b={b}, w={w}, grp_num={grp_num}, T_grp={T_grp}, T_stsp={T_stsp}, T_con={T_con}) "
                f"t_grp_annealing={t_grp_annealing:.6f}s "
                f"t_small_tsp_annealing={t_small_tsp_annealing:.6f}s "
                f"t_seq={t_seq:.6f}s "
                f"t_total={t_total:.6f}s "
                f"INVALID_TOUR: {tour_error} "
                f"chosen_edges={chosen_edges}"
            )
            return {
                "ok": False,
                "config_id": config_id,
                "rep": rep,
                "b": b,
                "w": w,
                "grp_num": grp_num,
                "T_grp": T_grp,
                "T_stsp": T_stsp,
                "T_con": T_con,
                "time_ms": t_total_ms,
                "error_line": err_line,
            }

        total_length = tour_length_edge(chosen_edges, dist)

        sol_line = (
            f"config={config_id} rep={rep + 1} "
            f"(b={b}, w={w}, grp_num={grp_num}, T_grp={T_grp}, T_stsp={T_stsp}, T_con={T_con}) "
            f"length={total_length:.6f} "
            f"t_grp_annealing={t_grp_annealing:.6f}s "
            f"t_small_tsp_annealing={t_small_tsp_annealing:.6f}s "
            f"t_seq={t_seq:.6f}s "
            f"t_total={t_total:.6f}s "
            f"groups={groups} "
            f"group_edges={group_edges_result} "
            f"chosen_edges={chosen_edges}"
        )

        return {
            "ok": True,
            "config_id": config_id,
            "rep": rep,
            "b": b,
            "w": w,
            "grp_num": grp_num,
            "T_grp": T_grp,
            "T_stsp": T_stsp,
            "T_con": T_con,
            "length": total_length,
            "time_ms": t_total_ms,
            "groups": groups_result,
            "group_edges": group_edges_result,
            "chosen_edges": chosen_edges,
            "sol_line": sol_line,
        }
    except Exception as e:
        t_total = time.perf_counter() - trial_start
        t_total_ms = t_total * 1000.0
        err_line = (
            f"config={config_id} rep={rep + 1} "
            f"(b={b}, w={w}, grp_num={grp_num}, T_grp={T_grp}, T_stsp={T_stsp}, T_con={T_con}) "
            f"t_grp_annealing={t_grp_annealing:.6f}s "
            f"t_small_tsp_annealing={t_small_tsp_annealing:.6f}s "
            f"t_seq={t_seq:.6f}s "
            f"t_total={t_total:.6f}s "
            f"ERROR={type(e).__name__}: {e}"
        )
        return {
            "ok": False,
            "config_id": config_id,
            "rep": rep,
            "b": b,
            "w": w,
            "grp_num": grp_num,
            "T_grp": T_grp,
            "T_stsp": T_stsp,
            "T_con": T_con,
            "time_ms": t_total_ms,
            "error_line": err_line,
        }


def main(argv=None):
    """运行 GP-EDGE。argv 为命令行选项列表（None 表示读取 sys.argv），没给出的选项使用 RUN_CONFIG。"""
    args = parse_run_args(argv, RUN_CONFIG, "Run GP-EDGE on a TSPLIB instance.")

    device = args.device
    shots = args.shots
    tsp_filename = args.tsp
    labels, coords = read_tsp_coordinates(tsp_filename)  #读出标签和坐标
    dist = cdist(coords, coords, metric='euclidean')  #计算距离矩阵
    repeats = args.repeats
    show = args.show
    parallel = args.parallel
    max_workers = args.max_workers
    resume_from_existing_sol = args.resume
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    progress_path = OUTPUT_DIR / f"{Path(tsp_filename).stem}_progress.txt"

    # 参数扫描数组
    w_test = args.w
    b_test = args.b
    grp_num_test = args.grp_num
    T_grp_test = args.T_grp
    T_stsp_test = args.T_stsp
    T_con_test = args.T_con
    

    overall_best_length = float(dist.sum())
    overall_best_config = None
    overall_best_chosen_edges = None
    overall_best_groups = None
    overall_best_group_edges = None
    overall_best_rep = None
    avg_length=0.0
    avg_time=0.0
    total_runs = 0
    sol_lines = []
    config_id = 0
    flush_every = 1      # write every completed trial/config summary immediately
    last_saved_idx = [0]
    resumed_from_log = resume_from_existing_sol and progress_path.is_file() and progress_path.stat().st_size > 0
    if not resumed_from_log:
        with open(progress_path, "w", encoding="utf-8") as f:
            f.write("")

    def save_progress(force=False):
        start = last_saved_idx[0]
        pending = len(sol_lines) - start
        if pending <= 0:
            return
        if (not force) and pending < flush_every:
            return
        with open(progress_path, "a", encoding="utf-8") as f:
            for i in range(start, len(sol_lines)):
                f.write(sol_lines[i] + "\n")
        last_saved_idx[0] = len(sol_lines)

    configs = []
    for b in b_test:
        for w in w_test:
            for grp_num in grp_num_test:
                if not _is_power_of_two(grp_num):
                    raise ValueError(f"grp_num must be a power of two, got {grp_num}")
                for T_grp in T_grp_test:
                    for T_stsp in T_stsp_test:
                        for T_con in T_con_test:
                            config_id += 1
                            configs.append({
                                "config_id": config_id,
                                "b": b,
                                "w": w,
                                "grp_num": grp_num,
                                "T_grp": T_grp,
                                "T_stsp": T_stsp,
                                "T_con": T_con,
                            })

    total_expected_runs = len(configs) * repeats
    config_stats = {
        c["config_id"]: {
            "sum_length": 0.0,
            "sum_time": 0.0,
            "best_length": float(dist.sum()),
            "valid_repeats": 0,
            "finished_repeats": 0,
            "cfg": c,
        }
        for c in configs
    }
    resume_state = load_resume_state(progress_path, config_stats, repeats, overall_best_length) if resumed_from_log else None
    completed_trials = resume_state["completed_trials"] if resume_state else set()
    if resume_state:
        total_runs = resume_state["valid_runs"]
        avg_length = resume_state["length_sum"]
        avg_time = resume_state["time_sum"]
        overall_best_length = resume_state["best_length"]
        overall_best_config = resume_state["best_config"]
        overall_best_chosen_edges = resume_state["best_chosen_edges"]
        overall_best_groups = resume_state["best_groups"]
        overall_best_group_edges = resume_state["best_group_edges"]
        overall_best_rep = resume_state["best_rep"]
        restored_finished_configs = sum(
            1 for cstat in config_stats.values() if cstat["finished_repeats"] == repeats
        )
        print(
            f"[Resume] loaded {len(completed_trials)} finished trials from {progress_path} | "
            f"completed_configs={restored_finished_configs}"
        )
    else:
        restored_finished_configs = 0

    if resumed_from_log:
        with open(progress_path, "r", encoding="utf-8") as f:
            kept_lines = [
                line.rstrip("\n")
                for line in f
                if not re.match(r"^config=\d+ summary\b", line)
                and not line.startswith("overall summary ")
            ]
        while kept_lines and kept_lines[-1] == "":
            kept_lines.pop()
        with open(progress_path, "w", encoding="utf-8") as f:
            for line in kept_lines:
                f.write(line + "\n")

    finished_configs = [restored_finished_configs]
    total_configs = len(configs)
    completed_tasks = [len(completed_trials)]
    error_count = [max(len(completed_trials) - total_runs, 0)]
    start_time = time.perf_counter()
    last_progress_time = [0.0]
    progress_interval = max(1, min(200, max(10, total_expected_runs // 200)))

    def report_config_progress(cstat):
        cstat["finished_repeats"] += 1
        if cstat["finished_repeats"] != repeats:
            return

        finished_configs[0] += 1
        cfg = cstat["cfg"]
        if cstat["valid_repeats"] > 0:
            avg_length_now = cstat["sum_length"] / cstat["valid_repeats"]
            avg_time_now = cstat["sum_time"] / cstat["valid_repeats"]
            best_length_now = cstat["best_length"]
        else:
            avg_length_now = float("nan")
            avg_time_now = float("nan")
            best_length_now = float("inf")

        print(
            f"[Config Progress] {finished_configs[0]}/{total_configs} configs finished | "
            f"config={cfg['config_id']} "
            f"(b={cfg['b']}, w={cfg['w']}, grp_num={cfg['grp_num']}, T_grp={cfg['T_grp']}, "
            f"T_stsp={cfg['T_stsp']}, T_con={cfg['T_con']}) | "
            f"valid_repeats={cstat['valid_repeats']}/{repeats} | "
            f"avg_length={avg_length_now:.6f} | "
            f"avg_time_ms={avg_time_now:.3f} | "
            f"best_length={best_length_now:.6f}",
            flush=True,
        )

    def emit_progress(force=False):
        now = time.perf_counter()
        if not force:
            should_emit_by_count = completed_tasks[0] % progress_interval == 0
            should_emit_by_time = (now - last_progress_time[0]) >= 30.0
            if not (should_emit_by_count or should_emit_by_time):
                return

        elapsed = max(now - start_time, 1e-9)
        newly_completed = max(completed_tasks[0] - len(completed_trials), 0)
        rate = newly_completed / elapsed if newly_completed > 0 else 0.0
        remaining = max(total_expected_runs - completed_tasks[0], 0)
        eta_seconds = (remaining / rate) if rate > 0 else float("inf")
        best_length_text = (
            f"{overall_best_length:.6f}" if math.isfinite(overall_best_length) else "N/A"
        )
        print(
            "[Progress] "
            f"{completed_tasks[0]}/{total_expected_runs} tasks, "
            f"{finished_configs[0]}/{total_configs} configs, "
            f"ok={total_runs}, errors={error_count[0]}, "
            f"elapsed={format_duration(elapsed)}, "
            f"eta={format_duration(eta_seconds) if math.isfinite(eta_seconds) else 'N/A'}, "
            f"best_length={best_length_text}",
            flush=True,
        )
        last_progress_time[0] = now

    tasks = []
    for c in configs:
        pending_reps = [
            rep for rep in range(repeats)
            if (c["config_id"], rep) not in completed_trials
        ]
        if not pending_reps:
            continue

        print("\n" + "=" * 90)
        print(
            f"[Config {c['config_id']}] b={c['b']}, w={c['w']}, grp_num={c['grp_num']}, "
            f"T_grp={c['T_grp']}, T_stsp={c['T_stsp']}, T_con={c['T_con']} | "
            f"pending_repeats={len(pending_reps)}"
        )
        print("=" * 90)
        for rep in pending_reps:
            tasks.append({
                "config_id": c["config_id"],
                "rep": rep,
                "b": c["b"],
                "w": c["w"],
                "grp_num": c["grp_num"],
                "T_grp": c["T_grp"],
                "T_stsp": c["T_stsp"],
                "T_con": c["T_con"],
                "labels": labels,
                "coords": coords,
                "dist": dist,
                "device": device,
                "shots": shots,
                "show": show,
            })

    if resumed_from_log:
        print(
            f"[Resume] remaining trials to run: {len(tasks)} / {total_expected_runs}",
            flush=True,
        )

    print(
        f"[Run] tsp={Path(tsp_filename).name}, total_configs={total_configs}, "
        f"repeats={repeats}, total_tasks={total_expected_runs}, "
        f"remaining_tasks={len(tasks)}, progress_file={progress_path}",
        flush=True,
    )
    emit_progress(force=True)

    if parallel and max_workers > 1:
        print(f"[Parallel] enabled with max_workers={max_workers}")
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(run_single_trial, task) for task in tasks]
            for fut in as_completed(futures):
                result = fut.result()
                cid = result["config_id"]
                cstat = config_stats[cid]
                completed_tasks[0] += 1
                if result["ok"]:
                    total_length = result["length"]
                    t_total_ms = result["time_ms"]

                    avg_length += total_length
                    avg_time += t_total_ms
                    total_runs += 1

                    cstat["sum_length"] += total_length
                    cstat["sum_time"] += t_total_ms
                    cstat["valid_repeats"] += 1
                    if total_length < cstat["best_length"]:
                        cstat["best_length"] = total_length
                    if total_length < overall_best_length:
                        overall_best_length = total_length
                        overall_best_config = {
                            "b": result["b"],
                            "w": result["w"],
                            "grp_num": result["grp_num"],
                            "T_grp": result["T_grp"],
                            "T_stsp": result["T_stsp"],
                            "T_con": result["T_con"],
                        }
                        overall_best_chosen_edges = result["chosen_edges"]
                        overall_best_groups = result["groups"]
                        overall_best_group_edges = result["group_edges"]
                        overall_best_rep = result["rep"] + 1

                    sol_lines.append(result["sol_line"])
                else:
                    error_count[0] += 1
                    print("[Error]", result["error_line"])
                    sol_lines.append(result["error_line"])
                report_config_progress(cstat)
                save_progress()
                emit_progress()
    else:
        print("[Parallel] disabled, running sequentially")
        for task in tasks:
            result = run_single_trial(task)
            cid = result["config_id"]
            cstat = config_stats[cid]
            completed_tasks[0] += 1
            if result["ok"]:
                total_length = result["length"]
                t_total_ms = result["time_ms"]

                avg_length += total_length
                avg_time += t_total_ms
                total_runs += 1

                cstat["sum_length"] += total_length
                cstat["sum_time"] += t_total_ms
                cstat["valid_repeats"] += 1
                if total_length < cstat["best_length"]:
                    cstat["best_length"] = total_length
                if total_length < overall_best_length:
                    overall_best_length = total_length
                    overall_best_config = {
                        "b": result["b"],
                        "w": result["w"],
                        "grp_num": result["grp_num"],
                        "T_grp": result["T_grp"],
                        "T_stsp": result["T_stsp"],
                        "T_con": result["T_con"],
                    }
                    overall_best_chosen_edges = result["chosen_edges"]
                    overall_best_groups = result["groups"]
                    overall_best_group_edges = result["group_edges"]
                    overall_best_rep = result["rep"] + 1

                sol_lines.append(result["sol_line"])
            else:
                error_count[0] += 1
                print("[Error]", result["error_line"])
                sol_lines.append(result["error_line"])
            report_config_progress(cstat)
            save_progress()
            emit_progress()

    for c in configs:
        cid = c["config_id"]
        cstat = config_stats[cid]
        valid_repeats = cstat["valid_repeats"]
        if valid_repeats > 0:
            config_avg_length = cstat["sum_length"] / valid_repeats
            config_avg_time = cstat["sum_time"] / valid_repeats
            config_best_length = cstat["best_length"]
        else:
            config_avg_length = float("nan")
            config_avg_time = float("nan")
            config_best_length = float("inf")

        print(
            f"[Config {cid} Summary] "
            f"avg_length={config_avg_length:.6f}, "
            f"avg_time_ms={config_avg_time:.3f}, "
            f"best_length={config_best_length:.6f}"
        )

        sol_lines.append(
            f"config={cid} summary "
            f"(b={c['b']}, w={c['w']}, grp_num={c['grp_num']}, T_grp={c['T_grp']}, T_stsp={c['T_stsp']}, T_con={c['T_con']}) "
            f"valid_repeats={valid_repeats}/{repeats} "
            f"avg_length={config_avg_length:.6f} "
            f"avg_time_ms={config_avg_time:.3f} "
            f"best_length={config_best_length:.6f}"
        )
        save_progress()

    if total_runs > 0:
        avg_length /= total_runs
        avg_time /= total_runs
    else:
        avg_length = float("nan")
        avg_time = float("nan")
    print(f"the total repeats:{total_runs}")
    print(f"the average length:{avg_length}")
    print(f"the average time:{avg_time}")
    print(f"the best length:{overall_best_length}")
    print(f"best_config:{overall_best_config}")
    print(f"best_config_chosen_edges:{overall_best_chosen_edges}")
    if overall_best_groups is not None:
        print(
            f"[Best Grouping] rep={overall_best_rep} "
            f"groups={overall_best_groups}"
        )
    if overall_best_group_edges is not None:
        for group_id, edges in enumerate(overall_best_group_edges):
            print(
                f"[Best Group Edge] rep={overall_best_rep} "
                f"group={group_id} cities={overall_best_groups[group_id]} "
                f"edges={edges}"
            )

    sol_lines.extend(["", ""])
    sol_lines.append(
        f"overall summary all_configs_all_reps "
        f"valid_runs={total_runs}/{total_expected_runs} "
        f"avg_length={avg_length:.6f} "
        f"avg_time_ms={avg_time:.3f} "
        f"best_length={overall_best_length:.6f} "
        f"best_config={overall_best_config}"
    )
    save_progress(force=True)

    summary_path = OUTPUT_DIR / f"{Path(tsp_filename).stem}_sol.txt"
    with open(summary_path, "w") as f:
        f.write(f"the total repeats:{total_runs}\n")
        f.write(f"the average length:{avg_length}\n")
        f.write(f"the average time:{avg_time}\n")
        f.write(f"the best length:{overall_best_length}\n")
        f.write(f"best_config:{overall_best_config}\n")
        f.write(f"best_config_chosen_edges:{overall_best_chosen_edges}\n")


if __name__ == "__main__":
    main()
