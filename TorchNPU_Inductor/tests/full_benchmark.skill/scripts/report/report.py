import argparse
import json
import re
import statistics
import sys
from pathlib import Path

LOADS = (("sharegpt_qps_4", "ShareGPT QPS4"),
         ("sharegpt_qps_16", "ShareGPT QPS16"), ("sharegpt_qps_inf", "ShareGPT QPSinf"),
         ("random_8192_1024", "随机 8192/1024"))
SPEEDUPS = (("output_throughput_speedup", "output_throughput", "吞吐加速比"),
            ("tpot_speedup", "mean_tpot_ms", "TPOT 加速比"),
            ("ttft_speedup", "mean_ttft_ms", "TTFT 加速比"))
OFFICIAL_KEYS = ("completed", "failed", "num_prompts", "output_throughput", "mean_ttft_ms",
                 "mean_tpot_ms", "p99_ttft_ms", "p99_tpot_ms", "duration")
TRACKS = ("default", "inductor")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def optional(path):
    return load(path) if path.is_file() else None


def format_speedup(value, digits=3):
    text = f"{value:.{digits}f}"
    if value > 1.05:
        return f"**{text}**"
    if value < 0.95:
        return f"*{text}*"
    return text


def num(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def spread(values):
    if not values:
        return "—"
    return f"{format_speedup(statistics.median(values))} [{min(values):.3f}, {max(values):.3f}]"


def pair(values):
    default = [v["default"] for v in values if v.get("default")]
    inductor = [v["inductor"] for v in values if v.get("inductor")]
    if not default or not inductor:
        return "—"
    digits = 3 if max(default + inductor) < 100 else 1
    return f"{statistics.median(default):.{digits}f} → {statistics.median(inductor):.{digits}f}"


def describe(data, source):
    kind = data.get("comparison_type", "unknown")
    if kind == "generation":
        pr_3token_passed = data.get("pr_3token_passed_prompts")
        pr_3token = f"{pr_3token_passed}/{data['n_prompts']}" if pr_3token_passed is not None else "未记录"
        result = (f"token {data['token_identical']}/{data['n_prompts']}；"
                  f"text {data['text_identical']}/{data['n_prompts']}；"
                  f"PR 前 3 token {pr_3token}；"
                  f"PR 前 3 token 容差 {data.get('pr_3token_within_tolerance')}；"
                  f"全序列 logprob 容差 {data.get('logprob_within_tolerance')}")
    elif kind == "embedding":
        cosine = min(row["cosine"] for row in data["embedding_metrics"])
        result = f"最低余弦 {cosine:.6f}；容差内 {data['within_tolerance']}"
    elif kind == "task_accuracy":
        result = "；".join(f"{task} 差值 {values['difference_percentage_points']:+.3f} pp"
                          for task, values in data["tasks"].items())
        sample_changes = [f"{task} 对→错 {values['sample_comparison']['correct_to_wrong']}，"
                          f"错→对 {values['sample_comparison']['wrong_to_correct']}"
                          for task, values in data["tasks"].items()
                          if values.get("sample_comparison", {}).get("available")]
        if sample_changes:
            result += "；逐样本 " + "；".join(sample_changes)
    elif kind == "performance":
        result = (f"吞吐加速比 {format_speedup(data['output_throughput_speedup'])}；"
                  f"TPOT 加速比 {format_speedup(data['tpot_speedup'])}；"
                  f"TTFT 加速比 {format_speedup(data['ttft_speedup'])}；"
                  f"阈值内 {data['within_thresholds']}")
    elif kind == "offline_performance":
        result = "；".join(f"{name} 加速比 {format_speedup(values['speedup'])}"
                          for name, values in data["metrics"].items())
        result = f"{data['benchmark']}：{result}"
    elif kind == "inductor_evidence":
        evidence = data["evidence"]
        result = f"有 Inductor 证据 {evidence['has_inductor_evidence']}"
        actual = evidence.get("actual_compilation_config")
        if actual:
            result += f"；实际 backend {actual.get('backend')}；图模式 {actual.get('cudagraph_mode')}"
    else:
        result = "未识别的结果格式"
    return f"| {kind} | {source} | {result} |"


def named_describe(name, data, source):
    return f"| {name} |" + describe(data, source)[1:]


def add_performance_statistics(data, source, groups):
    if data.get("comparison_type") != "performance":
        return
    workload = re.sub(r"_repeat\d+$", "", Path(source).stem)
    groups.setdefault(workload, []).append(data)


def performance_statistics(groups):
    if not groups:
        return []
    lines = ["", "## 多轮性能统计", "",
             "加速比大于 1 表示 Inductor 更快；最小值和最大值用于展示轮次波动。", "",
             "| 负载 | 指标 | 轮数 | 中位数 | 最小值 | 最大值 |",
             "|---|---|---:|---:|---:|---:|"]
    metrics = (("output_throughput_speedup", "输出吞吐加速比"),
               ("tpot_speedup", "TPOT 加速比"), ("ttft_speedup", "TTFT 加速比"))
    for workload in sorted(groups):
        rows = groups[workload]
        for key, label in metrics:
            values = [row[key] for row in rows]
            lines.append(f"| {workload} | {label} | {len(values)} | {statistics.median(values):.3f} "
                         f"| {min(values):.3f} | {max(values):.3f} |")
    return lines


def track_info(root, track, rounds):
    rows = {}
    for repeat in range(1, rounds + 1):
        server = optional(root / f"{track}.repeat{repeat}.server.json")
        runtime = optional(root / f"{track}.repeat{repeat}.runtime.json")
        if server is None and runtime is None:
            continue
        requested = (server or {}).get("requested_compilation_config") or {}
        actual = (server or {}).get("actual_compilation_config") or {}
        rows[repeat] = {"capture_size": requested.get("max_cudagraph_capture_size"),
                        "capture_sizes": requested.get("cudagraph_capture_sizes"),
                        "backend": actual.get("backend"), "cudagraph_mode": actual.get("cudagraph_mode"),
                        "level": actual.get("level"), "cache_state": (runtime or {}).get("cache_state"),
                        "return_code": (runtime or {}).get("return_code"),
                        "command": (server or {}).get("command")}
    return rows


def serving_performance(name, root, rounds):
    result = {"name": name, "root": str(root),
              "tracks": {track: track_info(root, track, rounds) for track in TRACKS},
              "loads": {}, "evidence": {}}
    for repeat in range(1, rounds + 1):
        evidence = optional(root / f"inductor.repeat{repeat}.evidence.json")
        if evidence:
            inner = evidence["evidence"]
            result["evidence"][repeat] = {
                "has_inductor_evidence": inner["has_inductor_evidence"],
                "actual_compilation_config": inner.get("actual_compilation_config"),
                "artifact_count": len(inner.get("artifacts", []))}
    for key, _ in LOADS:
        rows = {}
        for repeat in range(1, rounds + 1):
            compare_path = root / "compare" / f"{key}_repeat{repeat}.json"
            compare = optional(compare_path)
            if compare is None:
                continue
            row = {"within_thresholds": compare["within_thresholds"],
                   "speedups": {s: compare[s] for s, _, _ in SPEEDUPS if s in compare}, "metrics": {}}
            missing = [s for s, _, _ in SPEEDUPS if s not in row["speedups"]]
            if missing:
                raise SystemExit(f"{compare_path}: missing speedup fields {missing}")
            for track in TRACKS:
                official = optional(root / track / f"{key}_repeat{repeat}.json")
                row["metrics"][track] = ({k: official.get(k) for k in OFFICIAL_KEYS}
                                         if official else None)
            rows[repeat] = row
        result["loads"][key] = rows
    return result


def precision(name, root):
    compare = optional(root / "compare.json")
    if compare is None:
        return None
    result = {"name": name, "root": str(root), "n_prompts": compare["n_prompts"],
              "token_identical": compare["token_identical"], "text_identical": compare["text_identical"],
              "pr_3token_position_limit": compare.get("pr_3token_position_limit"),
              "pr_3token_passed_prompts": compare.get("pr_3token_passed_prompts"),
              "pr_3token_within_tolerance": compare.get("pr_3token_within_tolerance"),
              "logprob_within_tolerance": compare["logprob_within_tolerance"],
              "logprob_summary": compare["logprob_summary"],
              "logprob_tolerance": compare["logprob_tolerance"], "prompts": [], "tracks": {}}
    first_diff = {item["idx"]: item["first_diff_pos"] for item in compare.get("diff_details", [])}
    for item in compare["logprob_by_prompt"]:
        result["prompts"].append({
            "idx": item["idx"], "first_diff_pos": first_diff.get(item["idx"]),
            "pr_failure": item.get("pr_failure"),
            "pr_3token_failure": item.get("pr_3token_failure"),
            "mean_abs_logprob_diff": item.get("mean_abs_logprob_diff"),
            "max_abs_logprob_diff": item.get("max_abs_logprob_diff")})
    for track in ("eager", "inductor"):
        run = optional(root / track / "run_config.json")
        runtime = optional(root / f"{track}.runtime.json")
        result["tracks"][track] = {
            "engine_init_s": run.get("engine_init_s") if run else None,
            "actual_compilation_config": run.get("actual_compilation_config") if run else None,
            "engine_kwargs": run.get("engine_kwargs") if run else None,
            "cache_state": runtime.get("cache_state") if runtime else None,
            "return_code": runtime.get("return_code") if runtime else None}
    evidence = optional(root / "inductor_evidence.json")
    result["evidence"] = evidence["evidence"] if evidence else None
    return result


def describe_failure(failure):
    if failure is None:
        return "通过"
    reason = failure["reason"]
    position = failure.get("position")
    detail = ""
    if reason.endswith("token_mismatch") and "reference_token" in failure:
        detail = f"（eager {failure['reference_token']} → Inductor {failure['candidate_token']}）"
    elif "logprob_diff" in failure:
        detail = f"（差值 {failure['logprob_diff']:.6f}）"
    return f"`{reason}`@{position}{detail}" if position is not None else f"`{reason}`{detail}"


def render_precision(data):
    lines = [f"### {data['name']}：精度（固定输入 token/logprob）", ""]
    summary = data["logprob_summary"]
    tolerance = data["logprob_tolerance"]
    full_passed = sum(p["pr_failure"] is None for p in data["prompts"])
    pr_3token_passed = data["pr_3token_passed_prompts"]
    pr_3token_text = (f"{pr_3token_passed}/{data['n_prompts']}"
                      if pr_3token_passed is not None else "未记录")
    lines.append(f"- token 完全一致：{data['token_identical']}/{data['n_prompts']}；"
                 f"PR 前 3 token 通过：{pr_3token_text}；"
                 f"全序列 logprob 规则通过：{full_passed}/{data['n_prompts']}。")
    lines.append(f"- PR 前 3 token 容差：{data.get('pr_3token_within_tolerance')}；"
                 f"全序列 logprob 容差：{data['logprob_within_tolerance']}。")
    lines.append(f"- 分叉前的 logprob 绝对差：平均 {num(summary['mean_abs_logprob_diff'], 6)}，"
                 f"最大 {num(summary['max_abs_logprob_diff'], 6)}；容差：prefill "
                 f"{tolerance['prefill_abs_logprob_diff_max']}，decode "
                 f"{tolerance['decode_abs_logprob_diff_max']}，Top-{tolerance['decode_topk']}。")
    for track in ("eager", "inductor"):
        info = data["tracks"][track]
        actual = info["actual_compilation_config"] or {}
        lines.append(
            f"- {track}：引擎初始化 {num(info['engine_init_s'], 0)} 秒；缓存状态 {info['cache_state']}；"
            f"返回码 {info['return_code']}；实际 backend {actual.get('backend')}，"
            f"图模式 {actual.get('cudagraph_mode')}，级别 {actual.get('level')}。")
    evidence = data["evidence"] or {}
    lines.append(f"- Inductor 路径证据：{evidence.get('has_inductor_evidence')}"
                 f"（编译产物 {len(evidence.get('artifacts', []))} 个）。")
    lines += ["", "| prompt | 输入类型 | 首次分叉位置 | 全序列首个失败规则 |", "|---:|---|---:|---|"]
    for prompt in data["prompts"]:
        first = prompt["first_diff_pos"]
        lines.append(f"| p{prompt['idx']} | {'短' if prompt['idx'] < 4 else '长'} | "
                     f"{'—' if first is None else first} | {describe_failure(prompt['pr_failure'])} |")
    return lines


def render_performance(data, rounds):
    lines = [f"### {data['name']}：default → Inductor 在线服务性能", ""]
    captures = sorted({row["capture_size"] for rows in data["tracks"].values()
                       for row in rows.values() if row["capture_size"] is not None})
    states = [data["tracks"]["inductor"][r]["cache_state"] for r in sorted(data["tracks"]["inductor"])]
    evidence = data["evidence"]
    lines.append(f"- 捕获上限：{'、'.join(map(str, captures)) or '未记录'}（两条路径相同）；"
                 f"Inductor 缓存状态（逐轮）：{'、'.join(states) or '无记录'}；"
                 f"Inductor 证据：{sum(1 for e in evidence.values() if e['has_inductor_evidence'])}/{rounds} 轮。")
    lines += ["", "每格 default → Inductor 和加速比均取各轮中位数，方括号内是各轮的最小值和最大值。", "",
              "| 负载 | 轮数 | 吞吐 (tokens/s) | TPOT (ms) | TTFT (ms) | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 | 阈值内 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label in LOADS:
        rows = data["loads"].get(key) or {}
        if not rows:
            lines.append(f"| {label} | 0 | — | — | — | — | — | — | 0/{rounds} |")
            continue
        cells = [label, str(len(rows))]
        for _, metric, _ in SPEEDUPS:
            cells.append(pair([{"default": row["metrics"]["default"][metric],
                                "inductor": row["metrics"]["inductor"][metric]}
                               if row["metrics"]["default"] and row["metrics"]["inductor"] else {}
                               for row in rows.values()]))
        for speedup, _, _ in SPEEDUPS:
            cells.append(spread([row["speedups"][speedup] for row in rows.values()]))
        cells.append(f"{sum(row['within_thresholds'] for row in rows.values())}/{rounds}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "逐轮明细：", "",
              "| 负载 | 轮次 | 吞吐加速比 | TPOT 加速比 | TTFT 加速比 | 阈值内 | 完成请求 default/Inductor |",
              "|---|---:|---:|---:|---:|---|---:|"]
    for key, label in LOADS:
        for repeat, row in sorted((data["loads"].get(key) or {}).items()):
            metrics = row["metrics"]
            done = "—"
            if metrics["default"] and metrics["inductor"]:
                done = (f"{metrics['default']['completed']}/{metrics['default']['num_prompts']} : "
                        f"{metrics['inductor']['completed']}/{metrics['inductor']['num_prompts']}")
            lines.append(f"| {label} | {repeat} | " + " | ".join(format_speedup(row["speedups"][s]) for s, _, _ in SPEEDUPS)
                         + f" | {'是' if row['within_thresholds'] else '否'} | {done} |")
    return lines


def render_overview(entries, rounds):
    lines = ["| 模型 | 有效轮数 | 吞吐加速比中位数范围 | TPOT 加速比中位数范围 | TTFT 加速比中位数范围 | 阈值外（轮次×负载） |",
             "|---|---:|---:|---:|---:|---:|"]
    for data in entries:
        have_rounds = {r for rows in data["loads"].values() for r in rows}
        medians = {s: [statistics.median(row["speedups"][s] for row in rows.values())
                       for rows in data["loads"].values() if rows] for s, _, _ in SPEEDUPS}
        outside = sum(not row["within_thresholds"] for rows in data["loads"].values()
                      for row in rows.values())
        total = sum(len(rows) for rows in data["loads"].values())
        cells = [data["name"], f"{len(have_rounds)}/{rounds}"]
        for s, _, _ in SPEEDUPS:
            values = medians[s]
            cells.append(f"{min(values):.3f} – {max(values):.3f}" if values else "—")
        cells.append(f"{outside}/{total}" if total else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def versus_previous(entries, previous):
    previous_by_name = {entry["name"]: entry for entry in previous}
    lines = ["| 模型 | 负载 | 上一批 吞吐/TPOT/TTFT | 本批 吞吐/TPOT/TTFT |", "|---|---|---|---|"]
    for entry in entries:
        old = previous_by_name.get(entry["name"])
        if old is None:
            continue
        for key, label in LOADS:
            new_rows = entry["loads"].get(key) or {}
            old_rows = old["loads"].get(key) or {}
            if not new_rows or not old_rows:
                continue
            def med(rows, speedup):
                return statistics.median(row["speedups"][speedup] for row in rows.values())
            old_values = "/".join(f"{med(old_rows, s):.3f}" for s, _, _ in SPEEDUPS)
            new_values = "/".join(f"{med(new_rows, s):.3f}" for s, _, _ in SPEEDUPS)
            lines.append(f"| {entry['name']} | {label} | {old_values} | {new_values} |")
    return lines


def write_output(text, path):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text, end="")


def main():
    parser = argparse.ArgumentParser(description="Generate per-model or batch benchmark reports.")
    parser.add_argument("inputs", type=Path, nargs="*")
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--entry", action="append", default=[], help="NAME=PERFORMANCE_DIR")
    parser.add_argument("--acc", action="append", default=[], help="NAME=PRECISION_DIR")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--previous", type=Path, help="previous batch summary.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not args.inputs and not args.batch and not args.entry and not args.acc:
        parser.error("provide comparison JSON files, --batch, --entry or --acc")

    if args.inputs:
        lines = ["# 测试结果汇总", "", "本表只汇总命令行明确指定的文件，不代表未列出的测试已通过。", "",
                 "| 类型 | 结果文件 | 摘要 |", "|---|---|---|"]
        performance_groups = {}
        for path in args.inputs:
            data = load(path)
            lines.append(describe(data, path))
            add_performance_statistics(data, path, performance_groups)
        lines.extend(performance_statistics(performance_groups))
        write_output("\n".join(lines) + "\n", args.out)
        return

    performances, precisions, engine_results, task_results = [], [], [], []
    seen_precision = set()
    if args.batch:
        for entry in sorted(p for p in args.batch.iterdir() if p.is_dir()):
            if (entry / "perf" / "performance").is_dir():
                performances.append(serving_performance(entry.name, entry / "perf" / "performance", args.rounds))
            engine_compare = entry / "offline" / "offline_performance" / "compare"
            for path in sorted(engine_compare.glob("*.json")) if engine_compare.is_dir() else []:
                engine_results.append((entry.name, load(path), path))
            task_compare = entry / "task_accuracy" / "accuracy" / "compare.json"
            if task_compare.is_file():
                task_results.append((entry.name, load(task_compare), task_compare))
            if (entry / "acc" / "correctness" / "compare.json").is_file():
                precisions.append(precision(entry.name, entry / "acc" / "correctness"))
                seen_precision.add(entry.name)
    for item in args.entry:
        name, _, path = item.partition("=")
        performances.append(serving_performance(name, Path(path), args.rounds))
    for item in args.acc:
        name, _, path = item.partition("=")
        if name not in seen_precision:
            precisions.append(precision(name, Path(path)))

    lines = ["## 精度（固定输入）", ""]
    for data in precisions:
        lines += render_precision(data) + [""]
    if engine_results:
        lines += ["## 离线引擎性能", "", "| 模型 | 类型 | 结果文件 | 摘要 |", "|---|---|---|"]
        lines += [named_describe(name, data, path) for name, data, path in engine_results] + [""]
    if task_results:
        lines += ["## 任务集准确率", "", "| 模型 | 类型 | 结果文件 | 摘要 |", "|---|---|---|"]
        lines += [named_describe(name, data, path) for name, data, path in task_results] + [""]
    lines += ["## 在线服务性能总览", "",
              "加速比均以 Inductor 相对 default 计算，三项都是越高越好；小于 0.95 用斜体、大于 1.05 用粗体。", ""]
    lines += render_overview(performances, args.rounds) + [""]
    if args.previous:
        lines += ["## 与上一批对比", ""]
        lines += versus_previous(performances, load(args.previous).get("performance", [])) + [""]
    for data in performances:
        lines += render_performance(data, args.rounds) + [""]
    write_output("\n".join(lines) + "\n", args.out)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"performance": performances, "accuracy": precisions,
                                        "engine_performance": [
                                            {"name": name, "path": str(path), "comparison": data}
                                            for name, data, path in engine_results],
                                        "task_accuracy": [
                                            {"name": name, "path": str(path), "comparison": data}
                                            for name, data, path in task_results]},
                                        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
