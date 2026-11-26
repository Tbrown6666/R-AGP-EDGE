import matplotlib.pyplot as plt
import numpy as np
import torch
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from scipy.spatial.distance import cdist
import math
import time

from file_tool import (
    build_overall_summary_line,
    format_duration,
    load_progress_for_resume,
    parse_run_args,
    read_tsp_coordinates,
    resolve_tsp_path,
    write_solution_summary,
)
from edge_tool import edge_solver, tour_length_edge, validate_tour_edges
from gp_tool import find_best_connection, get_groups_v2, grp_seq
from plot_tool import plot_edges, plot_groups, plot_groups_and_edges

# 结果统一写到 <repo>/output/R-AGP-EDGE（与运行时的工作目录无关）
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output" / "R-AGP-EDGE"

# ---------------------------------------------------------------------------
# 直接运行本文件时使用的设置。命令行给出的选项优先（例如 --tsp eil101.tsp --w 3000）。
# 参数扫描：每个参数写成列表，程序会跑所有参数组合，每组重复 repeats 次。
# ---------------------------------------------------------------------------
RUN_CONFIG = {
    "tsp": "ch130.tsp",
    "repeats": 100,
    "device": "CPU",       # "CPU" or "GPU"
    "shots": 1,
    "parallel": False,
    "max_workers": min(8, os.cpu_count() or 1),
    "show": False,
    "resume": True,        # 已有同名 progress 文件时接着上次的记录跑
    "b": [0.2],            # graph-partitioning weight
    "w": [5000],           # degree-constraint weight
    "tau": [12],           # hierarchical threshold τ
    "grp_num": [28],       # number of groups
    "T_grp": [50],         # annealing steps for graph partitioning
    "T_stsp": [200],       # annealing steps for the sub-TSPs
    "T_con": [100],        # annealing steps for ordering/connecting the groups
}
# 参数扫描的例子：
#   "b": [0.1, 0.2, 0.3], "w": [100] + list(range(1000, 15001, 1000)), "grp_num": [4, 5, 6, 7, 8, 9, 10],
#   "T_grp": [30, 40, 50, 60], "T_stsp": [50, 100, 150, 200, 250, 300], "T_con": [40, 80, 120, 160, 200], "tau": [16]


def default_solution_output_path(tsp_file):
    tsp_path = resolve_tsp_path(tsp_file)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / f"R_{tsp_path.stem}_sol.txt"


def default_progress_output_path(tsp_file):
    tsp_path = resolve_tsp_path(tsp_file)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / f"R_{tsp_path.stem}_progress.txt"


def build_trial_log_line(result):
    if result["ok"]:
        return (
            f"config={result['config_id']} rep={result['rep'] + 1} "
            f"(b={result['b']}, w={result['w']}, tau={result['tau']}, grp_num={result['grp_num']}, T_grp={result['T_grp']}, "
            f"T_stsp={result['T_stsp']}, T_con={result['T_con']}) "
            f"length={result['length']:.6f} "
            f"t_grp_annealing={result['t_grp_annealing']:.6f}s "
            f"t_small_tsp_annealing={result['t_small_tsp_annealing']:.6f}s "
            f"t_seq={result['t_seq']:.6f}s "
            f"t_total={result['t_total']:.6f}s "
            f"groups={result['groups']} "
            f"chosen_edges={result['chosen_edges']}"
        )
    return result["error_line"]


def build_config_summary_line(cfg, valid_repeats, repeats, avg_length, avg_time, best_length):
    return (
        f"config={cfg['config_id']} summary "
        f"(b={cfg['b']}, w={cfg['w']}, tau={cfg['tau']}, grp_num={cfg['grp_num']}, T_grp={cfg['T_grp']}, "
        f"T_stsp={cfg['T_stsp']}, T_con={cfg['T_con']}) "
        f"valid_repeats={valid_repeats}/{repeats} "
        f"avg_length={avg_length:.6f} "
        f"avg_time_ms={avg_time:.3f} "
        f"best_length={best_length:.6f}"
    )


def trial_param_text(cfg):
    """试验记录行括号里的参数文本（断点续跑时用来核对参数），格式与 build_trial_log_line 一致。"""
    return (
        f"b={cfg['b']}, w={cfg['w']}, tau={cfg['tau']}, grp_num={cfg['grp_num']}, T_grp={cfg['T_grp']}, "
        f"T_stsp={cfg['T_stsp']}, T_con={cfg['T_con']}"
    )


def run_single_trial(task):
    """
    单次实验任务（可被多进程调用）。
    """
    config_id = task["config_id"]
    rep = task["rep"]
    b = task["b"]
    w = task["w"]
    tau = task["tau"]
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

    try:
        coords_t = torch.from_numpy(coords)

        t0 = time.perf_counter()
        groups = get_groups_v2(labels, coords_t, p=grp_num, a=1, b=b, T_num=T_grp, device=device, shots=shots)
        t1 = time.perf_counter()
        t_grp_annealing = t1 - t0

        if show:
            plot_groups(coords, groups)

        t2 = time.perf_counter()
        chosen_edge = []
        for grp in range(len(groups)):
            c = edge_solver(groups[grp], coords[groups[grp]], device=device, shots=shots, T_num1=T_stsp, T_num2=T_stsp, w=w, fallback=True)
            chosen_edge.append(c)
        t3 = time.perf_counter()
        t_small_tsp_annealing = t3 - t2

        if show:
            plot_groups_and_edges(coords, groups, chosen_edge)

        t4 = time.perf_counter()
        seq_edge, centroids = grp_seq(coords, groups, T_num1=T_con, T_num2=T_con, device=device, shots=shots, w=w, tau=tau)
        chosen_edges, _seq_record = find_best_connection(groups, chosen_edge, seq_edge, dist)
        t5 = time.perf_counter()
        t_seq = t5 - t4

        if show:
            ax = plot_edges(coords, chosen_edges)
            plt.show()

        t_total = (t_seq + t_small_tsp_annealing + t_grp_annealing)
        t_total_ms = t_total * 1000

        tour_ok, tour_error = validate_tour_edges(chosen_edges, len(labels))
        if not tour_ok:
            return {
                "ok": False,
                "config_id": config_id,
                "rep": rep,
                "b": b,
                "w": w,
                "tau": tau,
                "grp_num": grp_num,
                "T_grp": T_grp,
                "T_stsp": T_stsp,
                "T_con": T_con,
                "time_ms": t_total_ms,
                "error_line": (
                    f"config={config_id} rep={rep + 1} "
                    f"(b={b}, w={w}, tau={tau}, grp_num={grp_num}, T_grp={T_grp}, T_stsp={T_stsp}, T_con={T_con}) "
                    f"t_grp_annealing={t_grp_annealing:.6f}s "
                    f"t_small_tsp_annealing={t_small_tsp_annealing:.6f}s "
                    f"t_seq={t_seq:.6f}s "
                    f"t_total={t_total:.6f}s "
                    f"INVALID_TOUR: {tour_error} "
                    f"groups={groups} "
                    f"chosen_edges={chosen_edges}"
                ),
            }

        total_length = tour_length_edge(chosen_edges, dist)

        return {
            "ok": True,
            "config_id": config_id,
            "rep": rep,
            "b": b,
            "w": w,
            "tau": tau,
            "grp_num": grp_num,
            "T_grp": T_grp,
            "T_stsp": T_stsp,
            "T_con": T_con,
            "length": total_length,
            "time_ms": t_total_ms,
            "t_grp_annealing": t_grp_annealing,
            "t_small_tsp_annealing": t_small_tsp_annealing,
            "t_seq": t_seq,
            "t_total": t_total,
            "groups": groups,
            "chosen_edges": chosen_edges,
        }
    except Exception as e:
        t_total = time.perf_counter() - t0 if 't0' in locals() else 0.0
        err_line = (
            f"config={config_id} rep={rep + 1} "
            f"(b={b}, w={w}, tau={tau}, grp_num={grp_num}, T_grp={T_grp}, T_stsp={T_stsp}, T_con={T_con}) "
            f"ERROR={type(e).__name__}: {e}"
        )
        return {
            "ok": False,
            "config_id": config_id,
            "rep": rep,
            "b": b,
            "w": w,
            "tau": tau,
            "grp_num": grp_num,
            "T_grp": T_grp,
            "T_stsp": T_stsp,
            "T_con": T_con,
            "time_ms": t_total * 1000.0,
            "error_line": err_line,
        }


def main(argv=None):
    """运行 R-AGP-EDGE。argv 为命令行选项列表（None 表示读取 sys.argv），没给出的选项使用 RUN_CONFIG。"""
    args = parse_run_args(argv, RUN_CONFIG, "Run R-AGP-EDGE on a TSPLIB instance.")

    device = args.device
    shots = args.shots
    tsp_file = args.tsp
    labels, coords = read_tsp_coordinates(tsp_file)  #读出标签和坐标
    dist = cdist(coords, coords, metric='euclidean')  #计算距离矩阵
    n = dist.shape[0]
    upper_idx = np.triu_indices(n, k=1)  # 只取上三角，去掉自己到自己的 0 距离
    pair_dists = dist[upper_idx]

    avg_dist = pair_dists.mean()
    max_dist = pair_dists.max()


    repeats = args.repeats
    show = args.show
    parallel = args.parallel
    max_workers = args.max_workers

    # 参数扫描数组
    b_test = args.b
    w_test = args.w
    grp_num_test = args.grp_num
    T_grp_test = args.T_grp
    T_stsp_test = args.T_stsp
    T_con_test = args.T_con
    tau_test = args.tau  # hierarchical threshold τ for R-AGP-EDGE

    overall_best_length = float("inf")
    overall_best_key = (float("inf"), float("inf"), float("inf"))
    overall_best_config = None
    overall_best_edges = None
    avg_length=0.0
    avg_time=0.0
    total_runs = 0
    config_id = 0

    configs = []
    for b in b_test:
        for w in w_test:
            for tau in tau_test:
                for grp_num in grp_num_test:
                    for T_grp in T_grp_test:
                        for T_stsp in T_stsp_test:
                            for T_con in T_con_test:
                                config_id += 1
                                configs.append({
                                    "config_id": config_id,
                                    "b": b,
                                    "w": w,
                                    "tau": tau,
                                    "grp_num": grp_num,
                                    "T_grp": T_grp,
                                    "T_stsp": T_stsp,
                                    "T_con": T_con,
                                })

    total_configs = len(configs)
    total_tasks = total_configs * repeats
    progress_output_path = default_progress_output_path(tsp_file)

    config_stats = {
        c["config_id"]: {
            "sum_length": 0.0,
            "sum_time": 0.0,
            "best_length": float(dist.sum()),
            "best_edges": None,
            "valid_repeats": 0,
            "cfg": c,
        }
        for c in configs
    }
    config_task_counts = {c["config_id"]: 0 for c in configs}
    completed_tasks = 0
    completed_configs = 0
    error_count = 0
    last_result = None
    start_time = time.perf_counter()
    last_progress_time = [0.0]
    progress_interval = max(repeats, min(200, max(10, total_tasks // 200)))
    progress_lines = []
    config_summaries_written = set()
    config_summary_lines = {}
    flush_every = 1
    last_saved_idx = [0]

    # 断点续跑：已有同名 progress 文件时，读回已完成的试验，只跑剩下的（--no-resume 则从头开始）
    restored_records, kept_lines = [], []
    if args.resume and progress_output_path.is_file() and progress_output_path.stat().st_size > 0:
        restored_records, kept_lines, dropped_line = load_progress_for_resume(
            progress_output_path, configs, trial_param_text, repeats
        )
        if dropped_line:
            print(f"[Resume] dropped an incomplete last line, that trial will be re-run: {dropped_line[:120]}")
    with open(progress_output_path, "w", encoding="utf-8") as f:
        for line in kept_lines:
            f.write(line + "\n")
    completed_trials = {(rec["config_id"], rec["rep"]) for rec in restored_records}

    def save_progress(force=False):
        start = last_saved_idx[0]
        pending = len(progress_lines) - start
        if pending <= 0:
            return
        if (not force) and pending < flush_every:
            return
        with open(progress_output_path, "a", encoding="utf-8") as f:
            for i in range(start, len(progress_lines)):
                f.write(progress_lines[i] + "\n")
        last_saved_idx[0] = len(progress_lines)

    def append_config_summary_if_finished(cid, cstat):
        if cid in config_summaries_written or config_task_counts[cid] != repeats:
            return

        valid_repeats = cstat["valid_repeats"]
        if valid_repeats > 0:
            config_avg_length = cstat["sum_length"] / valid_repeats
            config_avg_time = cstat["sum_time"] / valid_repeats
            config_best_length = cstat["best_length"]
        else:
            config_avg_length = float("nan")
            config_avg_time = float("nan")
            config_best_length = float("inf")

        config_summary_lines[cid] = build_config_summary_line(
            cstat["cfg"],
            valid_repeats,
            repeats,
            config_avg_length,
            config_avg_time,
            config_best_length,
        )
        config_summaries_written.add(cid)

    def emit_progress(force=False):
        now = time.perf_counter()
        if not force:
            should_emit_by_count = completed_tasks % progress_interval == 0
            should_emit_by_time = (now - last_progress_time[0]) >= 30.0
            if not (should_emit_by_count or should_emit_by_time):
                return

        elapsed = max(now - start_time, 1e-9)
        newly_completed = completed_tasks - restored_task_count  # 续跑时不把读回的试验算进速度
        rate = newly_completed / elapsed if newly_completed > 0 else 0.0
        remaining = max(total_tasks - completed_tasks, 0)
        eta_seconds = (remaining / rate) if rate > 0 else float("inf")
        best_length_text = (
            f"{overall_best_length:.6f}" if math.isfinite(overall_best_length) else "N/A"
        )
        print(
            "[Progress] "
            f"{completed_tasks}/{total_tasks} tasks, "
            f"{completed_configs}/{total_configs} configs, "
            f"ok={total_runs}, errors={error_count}, "
            f"elapsed={format_duration(elapsed)}, "
            f"eta={format_duration(eta_seconds) if math.isfinite(eta_seconds) else 'N/A'}, "
            f"best_length={best_length_text}",
            flush=True,
        )
        last_progress_time[0] = now

    # 把读回的试验按与新结果相同的规则计入统计
    for rec in restored_records:
        cid = rec["config_id"]
        cstat = config_stats[cid]
        config_task_counts[cid] += 1
        completed_tasks += 1
        if config_task_counts[cid] == repeats:
            completed_configs += 1
        if rec["ok"]:
            total_length = rec["length"]
            t_total_ms = rec["time_ms"]

            avg_length += total_length
            avg_time += t_total_ms
            total_runs += 1

            cstat["sum_length"] += total_length
            cstat["sum_time"] += t_total_ms
            cstat["valid_repeats"] += 1
            if total_length < cstat["best_length"]:
                cstat["best_length"] = total_length
                cstat["best_edges"] = rec["chosen_edges"]
            if total_length < overall_best_length:
                overall_best_length = total_length
                overall_best_config = {k: cstat["cfg"][k] for k in ("b", "w", "tau", "grp_num", "T_grp", "T_stsp", "T_con")}
                overall_best_edges = rec["chosen_edges"]
        else:
            error_count += 1
        append_config_summary_if_finished(cid, cstat)
    restored_task_count = completed_tasks
    if restored_records:
        print(
            f"[Resume] loaded {restored_task_count} finished trials (ok={total_runs}, errors={error_count}) "
            f"from {progress_output_path}",
            flush=True,
        )

    tasks = []
    for c in configs:
        pending_reps = [rep for rep in range(repeats) if (c["config_id"], rep) not in completed_trials]
        if not pending_reps:
            continue
        print("\n" + "=" * 90)
        print(
            f"[Config {c['config_id']}] b={c['b']}, w={c['w']}, tau={c['tau']}, grp_num={c['grp_num']}, "
            f"T_grp={c['T_grp']}, T_stsp={c['T_stsp']}, T_con={c['T_con']}"
        )
        print("=" * 90)
        for rep in pending_reps:
            tasks.append({
                "config_id": c["config_id"],
                "rep": rep,
                "b": c["b"],
                "w": c["w"],
                "tau": c["tau"],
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

    print(
        f"[Run] tsp={Path(tsp_file).name}, total_configs={total_configs}, "
        f"repeats={repeats}, total_tasks={total_tasks}, remaining_tasks={len(tasks)}, "
        f"progress_file={progress_output_path}",
        flush=True,
    )
    emit_progress(force=True)

    if parallel and max_workers > 1:
        print(f"[Parallel] enabled with max_workers={max_workers}")
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(run_single_trial, task) for task in tasks]
            for fut in as_completed(futures):
                result = fut.result()
                last_result = result
                cid = result["config_id"]
                cstat = config_stats[cid]
                config_task_counts[cid] += 1
                completed_tasks += 1
                if config_task_counts[cid] == repeats:
                    completed_configs += 1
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
                        cstat["best_edges"] = result["chosen_edges"]
                    if total_length < overall_best_length:
                        overall_best_length = total_length
                        overall_best_config = {
                            "b": result["b"],
                            "w": result["w"],
                            "tau": result["tau"],
                            "grp_num": result["grp_num"],
                            "T_grp": result["T_grp"],
                            "T_stsp": result["T_stsp"],
                            "T_con": result["T_con"],
                        }
                        overall_best_edges = result["chosen_edges"]
                    progress_lines.append(build_trial_log_line(result))
                else:
                    error_count += 1
                    print("[Error]", result["error_line"])
                    progress_lines.append(build_trial_log_line(result))
                save_progress()
                append_config_summary_if_finished(cid, cstat)
                emit_progress()
    else:
        print("[Parallel] disabled, running sequentially")
        for task in tasks:
            result = run_single_trial(task)
            last_result = result
            cid = result["config_id"]
            cstat = config_stats[cid]
            config_task_counts[cid] += 1
            completed_tasks += 1
            if config_task_counts[cid] == repeats:
                completed_configs += 1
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
                    cstat["best_edges"] = result["chosen_edges"]
                if total_length < overall_best_length:
                    overall_best_length = total_length
                    overall_best_config = {
                        "b": result["b"],
                        "w": result["w"],
                        "tau": result["tau"],
                        "grp_num": result["grp_num"],
                        "T_grp": result["T_grp"],
                        "T_stsp": result["T_stsp"],
                        "T_con": result["T_con"],
                    }
                    overall_best_edges = result["chosen_edges"]
                progress_lines.append(build_trial_log_line(result))
            else:
                error_count += 1
                print("[Error]", result["error_line"])
                progress_lines.append(build_trial_log_line(result))
            save_progress()
            append_config_summary_if_finished(cid, cstat)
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

        config_key = (config_best_length, config_avg_length, config_avg_time)
        if config_key < overall_best_key:
            overall_best_key = config_key
            overall_best_length = config_best_length
            overall_best_edges = cstat["best_edges"]
            overall_best_config = {
                "b": c["b"],
                "w": c["w"],
                "tau": c["tau"],
                "grp_num": c["grp_num"],
                "T_grp": c["T_grp"],
                "T_stsp": c["T_stsp"],
                "T_con": c["T_con"],
            }

    if total_runs > 0:
        avg_length /= total_runs
        avg_time /= total_runs
    else:
        avg_length = float("nan")
        avg_time = float("nan")

    total_expected_runs = len(configs) * repeats
    if progress_lines:
        progress_lines.extend(["", ""])
    for c in configs:
        summary_line = config_summary_lines.get(c["config_id"])
        if summary_line is not None:
            progress_lines.append(summary_line)
    progress_lines.append(
        build_overall_summary_line(
            total_runs,
            total_expected_runs,
            avg_length,
            avg_time,
            overall_best_length,
            overall_best_config,
        )
    )
    save_progress(force=True)

    solution_output_path = default_solution_output_path(tsp_file)
    summary_lines = write_solution_summary(
        solution_output_path,
        total_runs,
        avg_length,
        avg_time,
        overall_best_length,
        overall_best_config,
        overall_best_edges,
    )
    for line in summary_lines:
        print(line)
    print(f"saved solution summary to:{solution_output_path}")
    emit_progress(force=True)


if __name__ == "__main__":
    main()
