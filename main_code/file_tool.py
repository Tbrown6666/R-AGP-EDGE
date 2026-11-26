"""TSPLIB 文件读取，以及实验结果的格式化、写出与断点续跑（三个方法共用）。"""
import argparse
import ast
import re
from pathlib import Path

import numpy as np


def resolve_tsp_path(filename):
    """Resolve TSP path from cwd, script directory, or alltsp/."""
    candidate = Path(filename)
    if candidate.is_file():
        return candidate

    script_dir = Path(__file__).resolve().parent
    fallback_paths = [
        script_dir / candidate,
        script_dir.parent / "alltsp" / candidate.name,
        Path.cwd() / "alltsp" / candidate.name,
    ]
    for path in fallback_paths:
        if path.is_file():
            return path

    searched = [str(candidate)] + [str(path) for path in fallback_paths]
    raise FileNotFoundError(
        f"Cannot find TSP file '{filename}'. Searched: {', '.join(searched)}"
    )


def _parse_tsplib_header_value(line):
    if ":" in line:
        key, value = line.split(":", 1)
    else:
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            return None
        key, value = parts
    return key.strip().upper(), value.strip()


def _circular_display_coords(n):
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack((np.cos(angles), np.sin(angles))).astype(np.float32)


def read_tsp_coordinates(filename):
    file_path = resolve_tsp_path(filename)
    metadata = {}
    node_coords = []
    display_coords = []
    section = None
    sections = {"NODE_COORD_SECTION", "DISPLAY_DATA_SECTION", "EDGE_WEIGHT_SECTION"}

    with open(file_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            upper = line.upper()
            if upper == "EOF":
                break
            if upper in sections:
                section = upper
                continue

            if section is None:
                parsed = _parse_tsplib_header_value(line)
                if parsed is not None:
                    key, value = parsed
                    metadata[key] = value
                continue

            if section in {"NODE_COORD_SECTION", "DISPLAY_DATA_SECTION"}:
                parts = line.split()
                if len(parts) >= 3:
                    target = node_coords if section == "NODE_COORD_SECTION" else display_coords
                    target.append((int(parts[0]), float(parts[1]), float(parts[2])))

    entries = node_coords or display_coords
    if entries:
        labels = [int(item[0]) for item in entries]
        coords = np.array([(item[1], item[2]) for item in entries], dtype=np.float32)
        return labels, coords

    edge_weight_type = metadata.get("EDGE_WEIGHT_TYPE", "").upper()
    dimension = int(metadata.get("DIMENSION", "0") or 0)
    if edge_weight_type == "EXPLICIT" and dimension > 0:
        labels = list(range(1, dimension + 1))
        return labels, _circular_display_coords(dimension)

    return [], np.array([], dtype=np.float32)


def format_duration(seconds):
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 24 * 3600)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}d {hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def build_overall_summary_line(total_runs, total_expected_runs, avg_length, avg_time, best_length, best_config):
    return (
        f"overall summary all_configs_all_reps "
        f"valid_runs={total_runs}/{total_expected_runs} "
        f"avg_length={avg_length:.6f} "
        f"avg_time_ms={avg_time:.3f} "
        f"best_length={best_length:.6f} "
        f"best_config={best_config}"
    )


def write_solution_summary(
    output_path,
    total_runs,
    avg_length,
    avg_time,
    overall_best_length,
    overall_best_config,
    overall_best_edges,
):
    lines = [
        f"the total repeats:{total_runs}",
        f"the average length:{avg_length}",
        f"the average time:{avg_time}",
        f"the best length:{overall_best_length}",
        f"best_config:{overall_best_config}",
        f"best_config_chosen_edges:{overall_best_edges}",
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")
    return lines


# 单次试验记录行： config=<id> rep=<1-based> (<参数>) <结果>
TRIAL_LINE_RE = re.compile(r"^config=(?P<config_id>\d+) rep=(?P<rep>\d+) \((?P<params>[^)]*)\) (?P<rest>.*)$")
CONFIG_SUMMARY_LINE_RE = re.compile(r"^config=\d+ summary \(")


def _parse_edges(text):
    # numpy 2 会把整数打印成 np.int64(3)，先还原成普通整数再解析
    return ast.literal_eval(re.sub(r"np\.u?int\d*\((-?\d+)\)", r"\1", text))


def load_progress_for_resume(progress_path, configs, param_text, repeats):
    """
    读取已有的 *_progress.txt，取回已经完成的试验，供断点续跑使用（R-AGP-EDGE / AGP-EDGE）。

    configs    : 当前的参数组合列表（每项含 config_id 和各参数）
    param_text : 函数 cfg -> 试验记录行括号里的参数文本，必须与写日志时的格式完全一致
    repeats    : 当前每组参数的重复次数

    成功和失败（INVALID_TOUR / ERROR）的试验都算已完成，续跑时不再重跑，与 GP-EDGE 的做法一致。
    只要有一条试验记录与当前参数网格对不上（config 编号不存在、参数不同、rep 超出 repeats、
    同一试验出现两次），就抛出 ValueError，且不修改文件，避免把不同参数的结果混在一起。
    配置汇总行、总汇总行和空行会被丢弃（续跑结束时重新写出）。
    程序在写某一行的中途被中断时，最后一行没有换行符，这一行会被丢弃，对应的试验会重跑。

    返回 (records, kept_lines, dropped_line)：
      records      : 按文件顺序的已完成试验 [{"config_id", "rep"(从 0 开始), "ok", "length", "time_ms", "chosen_edges"}]
      kept_lines   : 续跑前应写回文件的行（试验记录及其他非汇总内容）
      dropped_line : 被丢弃的不完整末行；没有则为 None
    """
    expected = {c["config_id"]: param_text(c) for c in configs}
    with open(progress_path, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()

    dropped_line = None
    if raw_lines and not raw_lines[-1].endswith("\n"):
        dropped_line = raw_lines.pop().strip()

    records, kept_lines, seen = [], [], set()
    for lineno, raw in enumerate(raw_lines, 1):
        line = raw.rstrip("\n")
        if not line.strip() or CONFIG_SUMMARY_LINE_RE.match(line) or line.startswith("overall summary "):
            continue
        m = TRIAL_LINE_RE.match(line)
        if m is None:
            kept_lines.append(line)
            continue

        cid, rep = int(m.group("config_id")), int(m.group("rep")) - 1
        where = f"{progress_path}, line {lineno}"
        if cid not in expected or m.group("params") != expected[cid]:
            raise ValueError(
                f"Cannot resume: {where} records config={cid} ({m.group('params')}), which does not match the "
                f"current parameter settings. Use --no-resume to start over, or move the old file away first."
            )
        if not 0 <= rep < repeats:
            raise ValueError(f"Cannot resume: {where} has rep={rep + 1}, but repeats is now {repeats}.")
        if (cid, rep) in seen:
            raise ValueError(f"Cannot resume: {where} repeats config={cid} rep={rep + 1}, which is already recorded.")
        seen.add((cid, rep))

        rest = m.group("rest")
        if rest.startswith("length="):
            length_m = re.match(r"length=([-+0-9.eE]+)\s", rest)
            t_total_m = re.search(r"\bt_total=([-+0-9.eE]+)s\s", rest)
            edges_m = re.search(r"\bchosen_edges=(.+)$", rest)
            try:
                chosen_edges = _parse_edges(edges_m.group(1))
                length, time_ms = float(length_m.group(1)), float(t_total_m.group(1)) * 1000.0
            except (AttributeError, SyntaxError, ValueError) as e:
                raise ValueError(f"Cannot resume: {where} is a trial result that cannot be parsed ({e}).") from e
            records.append({"config_id": cid, "rep": rep, "ok": True, "length": length,
                            "time_ms": time_ms, "chosen_edges": chosen_edges})
        else:
            records.append({"config_id": cid, "rep": rep, "ok": False})
        kept_lines.append(line)

    return records, kept_lines, dropped_line


def _number(text):
    """命令行里的数值：写成整数就保持整数（如 1、5000），否则为浮点数（如 0.2）。"""
    try:
        return int(text)
    except ValueError:
        return float(text)


# 参数扫描的选项：RUN_CONFIG 中的键 -> (类型, 说明)
SCAN_OPTIONS = {
    "b": (_number, "graph-partitioning weight b"),
    "w": (_number, "degree-constraint weight w"),
    "tau": (int, "hierarchical threshold tau (τ)"),
    "grp_num": (int, "number of groups"),
    "T_grp": (int, "annealing steps for graph partitioning"),
    "T_stsp": (int, "annealing steps for the sub-TSPs"),
    "T_con": (int, "annealing steps for ordering and connecting the groups"),
}


def parse_run_args(argv, run_config, description):
    """
    三个方法共用的命令行解析。命令行里没有给出的选项，一律使用 run_config（各方法文件开头的 RUN_CONFIG）。
    参数扫描的选项可以给多个值，例如 --w 3000 5000，程序会跑所有参数组合。
    argv 为 None 时读取 sys.argv[1:]。
    """
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--tsp", default=run_config["tsp"],
                        help=f"TSPLIB file name (looked up in alltsp/) or path; default {run_config['tsp']}")
    parser.add_argument("--repeats", type=int, default=run_config["repeats"],
                        help=f"runs per parameter combination; default {run_config['repeats']}")
    parser.add_argument("--device", choices=["CPU", "GPU"], default=run_config["device"],
                        help=f"sampler device; default {run_config['device']}")
    parser.add_argument("--shots", type=int, default=run_config["shots"],
                        help=f"sampler shots; default {run_config['shots']}")
    parser.add_argument("--parallel", action=argparse.BooleanOptionalAction, default=run_config["parallel"],
                        help="run trials in parallel processes")
    parser.add_argument("--max-workers", type=int, default=run_config["max_workers"],
                        help=f"processes used with --parallel; default {run_config['max_workers']}")
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=run_config["show"],
                        help="plot intermediate groups and edges")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=run_config["resume"],
                        help="continue from an existing progress file (--no-resume starts over and overwrites it)")
    for key, (cast, text) in SCAN_OPTIONS.items():
        if key in run_config:
            parser.add_argument("--" + key.replace("_", "-"), dest=key, type=cast, nargs="+",
                                default=list(run_config[key]), metavar="V",
                                help=f"{text}; default {' '.join(map(str, run_config[key]))}")
    return parser.parse_args(argv)
