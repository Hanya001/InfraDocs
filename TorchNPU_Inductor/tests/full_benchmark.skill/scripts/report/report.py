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


PATH_VERDICTS = {"inductor": "走 Inductor", "other_path": "未走 Inductor", "unconfirmed": "无法确认"}


def format_anomalies(counts):
    return "、".join(f"{category}×{count}" for category, count in counts.items()) if counts else "无"


def path_verdict(evidence):
    """(label, detail) from the log check recorded in one evidence file."""
    if not evidence:
        return "无证据文件", ""
    check = evidence.get("log_path_check")
    if check is None:
        return "未做日志核查", ""
    detail = (f"启动行 backend {'为 inductor' if check.get('startup_backend_inductor') else '不是 inductor'}"
              f"{'、eager 模式' if check.get('enforce_eager') else ''}；冷编译 {check.get('cold_compiles', 0)} 次，"
              f"加载已编译图 {check.get('cache_loads', 0)} 次；默认编译器标记 {check.get('default_compiler_lines', 0)} 行，"
              f"路径失效警告 {check.get('inert_track_warnings', 0)} 行，"
              f"离开路径警告 {check.get('left_path_warnings', 0)} 行")
    return PATH_VERDICTS.get(evidence.get("log_path_verdict"), str(evidence.get("log_path_verdict"))), detail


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
        anomalies = []
        for task, values in data["tasks"].items():
            if "reference_anomalies" not in values:
                anomalies.append(f"{task} 回复异常未记录")
            else:
                anomalies.append(f"{task} 回复异常 参照 {format_anomalies(values['reference_anomalies'])}、"
                                 f"候选 {format_anomalies(values['candidate_anomalies'])}")
        result += "；" + "；".join(anomalies)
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
        verdict, detail = path_verdict(evidence)
        result = (f"Inductor 路径（日志核查）：{verdict}；{detail}；"
                  f"编译产物 {len(evidence.get('artifacts', []))} 个")
        actual = evidence.get("actual_compilation_config")
        if actual:
            result += f"；图模式 {actual.get('cudagraph_mode')}"
    else:
        result = "未识别的结果格式"
    return f"| {kind} | {source} | {result} |"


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
                "log_path_verdict": inner.get("log_path_verdict"),
                "log_path_check": inner.get("log_path_check"),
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
    first_diff = {item["idx"]: item for item in compare.get("diff_details", [])}
    for item in compare["logprob_by_prompt"]:
        # At the first divergence: how far apart the two sides rate the token eager chose.
        side = (first_diff.get(item["idx"]) or {}).get("divergence", {}).get("reference") or {}
        cross = side.get("logprob_in_other_topk")
        divergence_diff = (abs(side["logprob"] - cross)
                           if cross is not None and side.get("logprob") is not None else None)
        result["prompts"].append({
            "idx": item["idx"], "first_diff_pos": (first_diff.get(item["idx"]) or {}).get("first_diff_pos"),
            "divergence_logprob_diff": divergence_diff,
            "pr_failure": item.get("pr_failure"),
            "pr_3token_failure": item.get("pr_3token_failure"),
            "mean_abs_chosen_logprob_diff": item.get("mean_abs_chosen_logprob_diff"),
            "max_abs_chosen_logprob_diff": item.get("max_abs_chosen_logprob_diff")})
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
    """One table cell: what failed, at which token position (counted from 0), and by how much."""
    if failure is None:
        return "通过"
    reason = failure["reason"]
    position = failure.get("position")
    where = f"位置 {position}：" if position is not None else ""
    if reason == "prefill_token_mismatch":
        return f"{where}第一个 token 不同（eager {failure['reference_token']}，Inductor {failure['candidate_token']}）"
    if reason == "decode_token_not_in_candidate_topk":
        return f"{where}eager 的 token {failure['reference_token']} 不在 Inductor 的前 {failure['decode_topk']} 个候选里"
    if reason in ("prefill_logprob_mismatch", "decode_logprob_mismatch"):
        return f"{where}logprob 差 {failure['logprob_diff']:.4f}（容差 {failure['tolerance']}）"
    if reason == "token_length_mismatch":
        return f"输出长度不同（eager {failure['len_reference']}，Inductor {failure['len_candidate']}）"
    if reason == "insufficient_tokens":
        return (f"token 不足 {failure['position_limit']} 个"
                f"（eager {failure['len_reference']}，Inductor {failure['len_candidate']}）")
    if reason == "missing_logprobs":
        return "缺少 logprob"
    if reason == "missing_chosen_token_logprob":
        return f"{where}缺少所选 token 的 logprob"
    return f"{where}{reason}"


def diff_cell(mean, maximum):
    return "—" if mean is None else f"{mean:.4f} / {maximum:.4f}"


def precision_table(data):
    """One row per prompt with the pass/fail and the error values; the last row covers all prompts."""
    total = data["n_prompts"]
    pr_3token = data["pr_3token_passed_prompts"]
    pr_3token_text = "—" if pr_3token is None else f"{pr_3token}/{total}"
    summary = data["logprob_summary"]
    lines = ["| prompt | 类型 | token 完全一致 | 首次分叉位置（从 0 计） | PR 前 3 token | 全序列 logprob 规则 "
             "| 所选 token 的 logprob 绝对差（平均 / 最大） |",
             "|---:|---|---|---:|---|---|---:|"]
    for prompt in data["prompts"]:
        first = prompt["first_diff_pos"]
        first_text = "—"
        if first is not None:
            gap = prompt.get("divergence_logprob_diff")
            first_text = f"{first}" if gap is None else f"{first}（该位置 logprob 差 {gap:.4f}）"
        lines.append(f"| p{prompt['idx']} | {'短' if prompt['idx'] < 4 else '长'} | {'否' if first is not None else '是'} "
                     f"| {first_text} | {describe_failure(prompt['pr_3token_failure'])} "
                     f"| {describe_failure(prompt['pr_failure'])} "
                     f"| {diff_cell(prompt.get('mean_abs_chosen_logprob_diff'), prompt.get('max_abs_chosen_logprob_diff'))} |")
    full_passed = sum(prompt["pr_failure"] is None for prompt in data["prompts"])
    lines.append(f"| 全部 prompt | {total} 条 | {data['token_identical']}/{total} | — | {pr_3token_text} "
                 f"| {full_passed}/{total} "
                 f"| {diff_cell(summary.get('mean_abs_chosen_logprob_diff'), summary.get('max_abs_chosen_logprob_diff'))} |")
    return lines


def render_precision_intro(precisions):
    if not precisions:
        return []
    tolerance = precisions[0]["logprob_tolerance"]
    return ["## 精度（固定输入）", "",
            "token 完全一致要求 eager 与 Inductor 生成的 token 序列逐个相同。PR 前 3 token 和全序列 logprob 规则用同一套判定："
            f"第一个 token 必须相同，且 logprob 绝对差不超过 {tolerance['prefill_abs_logprob_diff_max']}；"
            f"之后的位置 token 可以不同，但 eager 的 token 必须在 Inductor 的前 {tolerance['decode_topk']} 个候选里，"
            f"且它的 logprob 绝对差不超过 {tolerance['decode_abs_logprob_diff_max']}。"
            "前者只看前 3 个位置，后者检查全部位置，并要求两边输出的 token 数相同。", "",
            "所选 token 的 logprob 绝对差：分叉之前各位置上，两条路径给同一个所选 token 的 logprob 的绝对差，"
            f"可以和 decode 位置的容差 {tolerance['decode_abs_logprob_diff_max']} 对照。"
            "首次分叉位置后括号里的数，是该位置上 eager 所选 token 在两条路径上的 logprob 差。", ""]


def render_precision(data):
    lines = [f"### {data['name']}", ""] + precision_table(data) + [""]
    for track in ("eager", "inductor"):
        info = data["tracks"][track]
        actual = info["actual_compilation_config"] or {}
        lines.append(
            f"- {track}：引擎初始化 {num(info['engine_init_s'], 0)} 秒；缓存状态 {info['cache_state']}；"
            f"返回码 {info['return_code']}；实际 backend {actual.get('backend')}，"
            f"图模式 {actual.get('cudagraph_mode')}，级别 {actual.get('level')}。")
    verdict, detail = path_verdict(data["evidence"])
    lines.append(f"- Inductor 路径（日志核查）：{verdict}；{detail}；"
                 f"编译产物 {len((data['evidence'] or {}).get('artifacts', []))} 个。")
    return lines


def render_performance(data, rounds):
    lines = [f"### {data['name']}：default → Inductor 在线服务性能", ""]
    captures = sorted({row["capture_size"] for rows in data["tracks"].values()
                       for row in rows.values() if row["capture_size"] is not None})
    states = [data["tracks"]["inductor"][r]["cache_state"] for r in sorted(data["tracks"]["inductor"])]
    evidence = data["evidence"]
    verdicts = "、".join(f"第 {repeat} 轮 {path_verdict(item)[0]}" for repeat, item in sorted(evidence.items()))
    lines.append(f"- 捕获上限：{'、'.join(map(str, captures)) or '未记录'}（两条路径相同）；"
                 f"Inductor 缓存状态（逐轮）：{'、'.join(states) or '无记录'}；"
                 f"Inductor 路径（日志核查）：{verdicts or '无证据文件'}。")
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


OFFLINE_METRICS = {"avg_latency": "平均延迟（秒）", "p99_latency": "P99 延迟（秒）",
                   "requests_per_second": "请求吞吐（请求/秒）",
                   "tokens_per_second": "总 token 吞吐（输入+输出，token/秒）"}


def render_engine(engine_results):
    """One row per model, test and metric; values are the medians over the rounds found."""
    groups = {}
    for name, data, _ in engine_results:
        for metric, values in data["metrics"].items():
            groups.setdefault((name, data.get("benchmark", "unknown"), metric), []).append(values)
    if not groups:
        return []
    lines = ["## 离线引擎性能", "",
             "加速比为 Inductor 相对 default，大于 1.05 用粗体、小于 0.95 用斜体；方括号内是各轮的最小值和最大值。", "",
             "| 模型 | 测试 | 指标 | 轮数 | Default | Inductor | 加速比 [最小, 最大] |",
             "|---|---|---|---:|---:|---:|---|"]
    for (name, test, metric), rows in sorted(groups.items()):
        speedups = [row["speedup"] for row in rows]
        lines.append(f"| {name} | {test} | {OFFLINE_METRICS.get(metric, metric)} | {len(rows)} "
                     f"| {statistics.median(row['reference'] for row in rows):.6g} "
                     f"| {statistics.median(row['candidate'] for row in rows):.6g} "
                     f"| {format_speedup(statistics.median(speedups))} [{min(speedups):.3f}, {max(speedups):.3f}] |")
    return lines + [""]


def render_tasks(task_results):
    if not task_results:
        return []
    lines = ["## 任务集准确率", "",
             "得分单位是百分比；差值是候选相对参照的百分点变化。回复异常是 AISBench 对每条回复的检查结果，"
             "这里列出各类异常的条数。", "",
             "| 模型 | 任务 | 参照得分 | 候选得分 | 差值（百分点） | 回复异常（参照） | 回复异常（候选） "
             "| 逐题变化（对→错 / 错→对） |",
             "|---|---|---:|---:|---:|---|---|---|"]
    for name, data, _ in task_results:
        for task, values in data["tasks"].items():
            sample = values.get("sample_comparison") or {}
            changes = (f"{sample['correct_to_wrong']} / {sample['wrong_to_correct']}"
                       if sample.get("available") else "—")
            if "reference_anomalies" in values:
                anomalies = (format_anomalies(values["reference_anomalies"]),
                             format_anomalies(values["candidate_anomalies"]))
            else:
                anomalies = ("未记录", "未记录")
            lines.append(f"| {name} | {task} | {values['reference_score']:.2f}（{data.get('reference_label', 'reference')}） "
                         f"| {values['candidate_score']:.2f}（{data.get('candidate_label', 'candidate')}） "
                         f"| {values['difference_percentage_points']:+.2f} | {anomalies[0]} | {anomalies[1]} | {changes} |")
    return lines + [""]


def path_runs(performances, precisions, batch):
    """Every Inductor run with its evidence, as (phase, model, run, evidence)."""
    runs = []
    for data in performances:
        for repeat, item in sorted(data["evidence"].items()):
            runs.append(("在线服务性能", data["name"], f"第 {repeat} 轮", item))
    for data in precisions:
        runs.append(("固定输入精度", data["name"], "inductor", data["evidence"]))
    if batch:
        for entry in sorted(p for p in batch.iterdir() if p.is_dir()):
            root = entry / "offline" / "offline_performance"
            for path in sorted(root.glob("inductor.*.repeat*.evidence.json")) if root.is_dir() else []:
                runs.append(("离线引擎性能", entry.name, path.name[len("inductor."):-len(".evidence.json")],
                             load(path)["evidence"]))
            path = entry / "task_accuracy" / "accuracy" / "inductor_evidence.json"
            if path.is_file():
                runs.append(("任务集准确率", entry.name, "inductor", load(path)["evidence"]))
    return runs


def render_path_checks(runs):
    if not runs:
        return []
    lines = ["## Inductor 路径核查（日志）", "",
             "依据是测试时保存的日志。启动行的 backend 为 inductor 且不是 eager 模式、vllm-ascend 打印了 "
             "`Inductor compile-backend track active`、日志里有编译或加载已编译图的记录，并且默认编译器的标记、"
             "Inductor 路径失效的警告、重编译上限和缓存加载失败的警告都是 0 行，才记为“走 Inductor”。", "",
             "| 阶段 | 模型 | 运行 | 结论 | 冷编译 | 加载已编译图 | Inductor 调试输出 | Triton 内核编译 "
             "| 默认编译器标记 | 路径失效警告 | 离开路径警告 | 编译产物 |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for phase, name, run, evidence in runs:
        check = (evidence or {}).get("log_path_check") or {}
        artifacts = (evidence or {}).get("artifact_count", len((evidence or {}).get("artifacts", [])))
        cells = [phase, name, run, path_verdict(evidence)[0]]
        cells += [str(check.get(key, "—")) for key in ("cold_compiles", "cache_loads", "inductor_debug_traces",
                                                      "triton_kernel_compiles", "default_compiler_lines",
                                                      "inert_track_warnings", "left_path_warnings")]
        cells.append(str(artifacts))
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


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
        details = []
        for path in args.inputs:
            data = load(path)
            lines.append(describe(data, path))
            add_performance_statistics(data, path, performance_groups)
            if data.get("comparison_type") == "generation":
                detail = precision(path.parent.name, path.parent)
                if detail:
                    details.append(detail)
        lines.extend(performance_statistics(performance_groups))
        for detail in details:
            lines += ["", f"### {detail['name']}：逐条 prompt"] + precision_table(detail)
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

    runs = path_runs(performances, precisions, args.batch)
    lines = render_path_checks(runs)
    lines += render_precision_intro(precisions)
    for data in precisions:
        lines += render_precision(data) + [""]
    lines += render_engine(engine_results)
    lines += render_tasks(task_results)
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
                                            for name, data, path in task_results],
                                        "inductor_path_checks": [
                                            {"phase": phase, "model": name, "run": run,
                                             "log_path_verdict": (evidence or {}).get("log_path_verdict"),
                                             "log_path_check": (evidence or {}).get("log_path_check")}
                                            for phase, name, run, evidence in runs]},
                                        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
