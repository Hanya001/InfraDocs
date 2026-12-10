#!/usr/bin/env python3
"""Validate one benchmark batch without treating expected task failures as missing data.

The scheduler may run online performance, offline performance and correctness phases into the
same BATCH. This script validates whichever phase status files are present, plus any correctness
directories passed with --acc.  It separates three outcomes:

* PASS: every task returned 0 and every expected artifact is complete;
* PARTIAL: some tasks failed, but every successful task's artifacts are complete;
* FAIL: a successful task is missing artifacts or a result contradicts its status.

Exit status is 0, 1 or 2 for PASS, PARTIAL or FAIL respectively.  Threshold misses
and token/logprob differences are reported but are not integrity failures.
"""
import argparse
import json
import sys
from pathlib import Path

LOADS = ("sharegpt_qps_4", "sharegpt_qps_16", "sharegpt_qps_inf",
         "random_8192_1024")
OFFLINE_TESTS = ("latency", "throughput")
OFFLINE_METRICS = {"latency": ("avg_latency", "p99_latency"),
                   "throughput": ("requests_per_second", "tokens_per_second")}
TRACKS = ("default", "inductor")
SPEEDUPS = ("output_throughput_speedup", "tpot_speedup", "ttft_speedup")
PHASES = ("serving_performance", "engine_performance", "precision", "task_accuracy")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jobs(path):
    jobs = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        fields = line.split("|", 3)
        if len(fields) != 4:
            raise SystemExit(f"{path}:{line_number}: expected name|model|tp|extra")
        jobs.append({"name": fields[0], "model": fields[1], "tp": int(fields[2]),
                     "extra": fields[3].strip()})
    if not jobs:
        raise SystemExit(f"{path}: no jobs")
    return jobs


def loads_for(extra):
    """Serving loads that run_serving_performance.sh runs for a job's extra arguments."""
    args = extra.split()
    qps = ["4", "16", "inf"]
    skip_long = False
    for i, arg in enumerate(args):
        if arg == "--qps" and i + 1 < len(args):
            qps = [] if args[i + 1] == "none" else args[i + 1].split(",")
        elif arg == "--skip-long":
            skip_long = True
    return tuple([f"sharegpt_qps_{q}" for q in qps]
                 + ([] if skip_long else ["random_8192_1024"]))


def read_statuses(batch, phase):
    statuses = {}
    duplicates = []
    for path in sorted((batch / "status").glob("*.status")):
        stem = path.stem
        if stem.startswith(f"{phase}_"):
            name = stem[len(phase) + 1:]
        elif phase == "performance" and stem.startswith("perf_"):
            name = stem[len("perf_"):]
        else:
            continue
        if name in statuses:
            duplicates.append(name)
        else:
            statuses[name] = path.read_text(encoding="utf-8").strip()
    return statuses, duplicates


def read_compatible_statuses(batch, phase):
    aliases = {"performance": ("serving_performance", "performance"),
               "offline_performance": ("engine_performance", "offline_performance"),
               "correctness": ("precision", "correctness")}
    statuses = {}
    duplicates = []
    for alias in aliases.get(phase, (phase,)):
        current, current_duplicates = read_statuses(batch, alias)
        duplicates.extend(current_duplicates)
        for name, rc in current.items():
            if name in statuses:
                duplicates.append(name)
            else:
                statuses[name] = rc
    return statuses, duplicates


def require_file(path, errors):
    if not path.is_file():
        errors.append(f"missing file: {path}")
        return False
    return True


def load_evidence(path, errors):
    if not require_file(path, errors):
        return None
    try:
        return load(path)["evidence"]
    except (KeyError, json.JSONDecodeError) as exc:
        errors.append(f"{path}: invalid evidence JSON: {exc}")
        return None


def log_path_ok(path, inner, errors, warnings):
    """The log check recorded at test time must say the run stayed on the Inductor path."""
    verdict = inner.get("log_path_verdict")
    if verdict is None:
        warnings.append(f"{path}: no log path check recorded (older evidence file)")
        return True
    if verdict == "inductor":
        return True
    check = inner.get("log_path_check") or {}
    errors.append(
        f"{path}: log check verdict is '{verdict}': startup backend inductor="
        f"{check.get('startup_backend_inductor')}, enforce_eager={check.get('enforce_eager')}, "
        f"track active={check.get('track_active')}, cold compiles={check.get('cold_compiles')}, "
        f"cache loads={check.get('cache_loads')}, default compiler lines={check.get('default_compiler_lines')}, "
        f"inert track warnings={check.get('inert_track_warnings')}, "
        f"left path warnings={check.get('left_path_warnings')}")
    return False


def evidence_ok(path, errors, warnings):
    inner = load_evidence(path, errors)
    if inner is None:
        return False
    actual = inner.get("actual_compilation_config") or {}
    ok = (inner.get("has_inductor_evidence") is True
          and actual.get("backend") == "inductor"
          and actual.get("mode") == "VLLM_COMPILE"
          and bool(inner.get("artifacts")))
    if not ok:
        errors.append(f"{path}: evidence is not an Inductor compile path with artifacts")
    return ok and log_path_ok(path, inner, errors, warnings)


def check_runtime(path, expected_suffix, errors, warnings):
    if not require_file(path, errors):
        return None
    try:
        runtime = load(path)
    except json.JSONDecodeError as exc:
        errors.append(f"{path}: invalid runtime JSON: {exc}")
        return None
    if runtime.get("return_code") not in (0, 143, -15):
        errors.append(f"{path}: unexpected server return_code={runtime.get('return_code')}")
    cache_dir = runtime.get("cache_dir", "")
    if expected_suffix not in cache_dir.replace("\\", "/"):
        errors.append(f"{path}: cache_dir does not contain {expected_suffix}: {cache_dir}")
    cache_paths = runtime.get("cache_paths") or {}
    for key in ("VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        value = cache_paths.get(key)
        if not value:
            errors.append(f"{path}: missing cache_paths.{key}")
        elif not value.replace("\\", "/").startswith(cache_dir.replace("\\", "/").rstrip("/") + "/"):
            errors.append(f"{path}: {key} is outside cache_dir: {value}")
    if not cache_dir:
        warnings.append(f"{path}: cache_dir is empty")
    return runtime


def validate_performance(batch, name, rounds, capture, errors, warnings, loads=LOADS):
    root = batch / name / "perf" / "performance"
    result = {"status": "ok", "compare": 0, "expected_compare": rounds * len(loads),
              "evidence": 0, "request_groups": 0, "completed_requests": 0,
              "outside_threshold": [], "cache_states": []}
    if not root.is_dir():
        errors.append(f"{name}: missing performance directory {root}")
        result["status"] = "incomplete"
        return result

    expected = {(load_name, repeat) for repeat in range(1, rounds + 1)
                for load_name in loads}
    compare_root = root / "compare"
    present = set()
    for path in sorted(compare_root.glob("*.json")) if compare_root.is_dir() else []:
        for load_name in loads:
            for repeat in range(1, rounds + 1):
                if path.name == f"{load_name}_repeat{repeat}.json":
                    present.add((load_name, repeat))
    for load_name, repeat in sorted(expected - present):
        errors.append(f"{name}: missing compare {load_name}_repeat{repeat}.json")
    extra = {p.name for p in compare_root.glob("*.json")} - {
        f"{load_name}_repeat{repeat}.json" for load_name, repeat in expected
    } if compare_root.is_dir() else set()
    for filename in sorted(extra):
        warnings.append(f"{name}: unexpected compare file {filename}")

    capture_values = {}
    for repeat in range(1, rounds + 1):
        if evidence_ok(root / f"inductor.repeat{repeat}.evidence.json", errors, warnings):
            result["evidence"] += 1
        states = {}
        for track in TRACKS:
            prefix = f"{track}.repeat{repeat}"
            server_path = root / f"{prefix}.server.json"
            runtime_path = root / f"{prefix}.runtime.json"
            runtime = check_runtime(runtime_path, f"/{name}/perf/cache/{track}",
                                    errors, warnings)
            if runtime:
                states[track] = runtime.get("cache_state")
            if repeat > 1 and track == "inductor" and runtime and runtime.get("cache_state") != "warm":
                errors.append(f"{name}: round {repeat} Inductor cache_state is "
                              f"{runtime.get('cache_state')}, expected warm")
            if require_file(server_path, errors):
                try:
                    metadata = load(server_path)
                except json.JSONDecodeError as exc:
                    errors.append(f"{server_path}: invalid JSON: {exc}")
                else:
                    requested = metadata.get("requested_compilation_config") or {}
                    max_size = requested.get("max_cudagraph_capture_size")
                    ladder = tuple(requested.get("cudagraph_capture_sizes") or ())
                    if max_size is None:
                        if capture is not None:
                            errors.append(f"{server_path}: missing max_cudagraph_capture_size")
                    else:
                        capture_values[(track, repeat)] = max_size
                        if capture is not None and max_size != capture:
                            errors.append(f"{server_path}: capture {max_size} != requested {capture}")
                        if max_size not in ladder:
                            errors.append(f"{server_path}: capture {max_size} is absent from ladder")
            if repeat > 1 and track == "inductor":
                log_path = root / f"{prefix}.server.log"
                if log_path.is_file():
                    text = log_path.read_text(encoding="utf-8", errors="replace")
                    if "Directly load the compiled graph" not in text:
                        warnings.append(f"{name}: round {repeat} has no direct cache-load marker")
                else:
                    warnings.append(f"{name}: missing Inductor log {log_path.name}")
        result["cache_states"].append(states)
        if len({v for v in states.values() if v is not None}) > 1:
            warnings.append(f"{name}: round {repeat} tracks use different cache states: {states}")

    if len(set(capture_values.values())) > 1:
        errors.append(f"{name}: tracks/rounds use different capture sizes: {capture_values}")

    for repeat in range(1, rounds + 1):
        for load_name in loads:
            compare_path = compare_root / f"{load_name}_repeat{repeat}.json"
            if not compare_path.is_file():
                continue
            result["compare"] += 1
            try:
                compare = load(compare_path)
                speedups = {key: float(compare[key]) for key in SPEEDUPS}
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"{compare_path}: incomplete compare JSON: {exc}")
                continue
            if not compare.get("within_thresholds"):
                result["outside_threshold"].append(
                    {"load": load_name, "round": repeat, **speedups})
            for track in TRACKS:
                official_path = root / track / f"{load_name}_repeat{repeat}.json"
                if not require_file(official_path, errors):
                    continue
                try:
                    official = load(official_path)
                except json.JSONDecodeError as exc:
                    errors.append(f"{official_path}: invalid JSON: {exc}")
                    continue
                result["request_groups"] += 1
                completed = official.get("completed")
                expected_requests = official.get("num_prompts")
                failed = official.get("failed")
                result["completed_requests"] += int(completed or 0)
                if completed != expected_requests or failed != 0:
                    errors.append(f"{official_path}: completed={completed}/{expected_requests}, "
                                  f"failed={failed}")

    if errors:
        result["status"] = "incomplete"
    return result


def offline_evidence_ok(path, errors, warnings):
    inner = load_evidence(path, errors)
    if inner is None:
        return False
    ok = (inner.get("has_inductor_evidence") is True
          and inner.get("backend_in_log") is True
          and bool(inner.get("artifacts")))
    if not ok:
        errors.append(f"{path}: missing Inductor backend log or compile artifacts")
    return ok and log_path_ok(path, inner, errors, warnings)


def validate_offline_performance(batch, name, rounds, errors, warnings):
    root = batch / name / "offline" / "offline_performance"
    result = {"status": "ok", "compare": 0,
              "expected_compare": rounds * len(OFFLINE_TESTS),
              "evidence": 0, "latency_iterations": 0, "raw_results": 0}
    if not root.is_dir():
        errors.append(f"{name}: missing offline performance directory {root}")
        result["status"] = "incomplete"
        return result
    require_file(root / "SUMMARY.md", errors)
    for repeat in range(1, rounds + 1):
        for track in TRACKS:
            for test in OFFLINE_TESTS:
                prefix = f"{track}.{test}.repeat{repeat}"
                require_file(root / f"{prefix}.log", errors)
                runtime = check_runtime(root / f"{prefix}.runtime.json",
                                        f"/{name}/offline/cache/{track}", errors, warnings)
                if runtime and runtime.get("return_code") != 0:
                    errors.append(f"{name}: {prefix} return_code={runtime.get('return_code')}")
                if repeat > 1 and track == "inductor" and runtime \
                        and runtime.get("cache_state") != "warm":
                    errors.append(f"{name}: round {repeat} Inductor {test} cache_state is "
                                  f"{runtime.get('cache_state')}, expected warm")
                raw_path = root / track / f"{test}.repeat{repeat}.json"
                if require_file(raw_path, errors):
                    try:
                        raw = load(raw_path)
                        if test == "latency":
                            iterations = raw.get("latencies") or []
                            if not iterations:
                                errors.append(f"{raw_path}: empty latencies")
                            result["latency_iterations"] += len(iterations)
                            metric_value = raw.get("avg_latency")
                        else:
                            metric_value = raw.get("requests_per_second")
                        if not isinstance(metric_value, (int, float)) or metric_value <= 0:
                            errors.append(f"{raw_path}: missing positive primary metric")
                        result["raw_results"] += 1
                    except json.JSONDecodeError as exc:
                        errors.append(f"{raw_path}: invalid JSON: {exc}")
                if track == "inductor" and offline_evidence_ok(
                        root / f"{prefix}.evidence.json", errors, warnings):
                    result["evidence"] += 1
        for test in OFFLINE_TESTS:
            compare_path = root / "compare" / f"{test}.repeat{repeat}.json"
            if require_file(compare_path, errors):
                try:
                    compare = load(compare_path)
                    metrics = compare["metrics"]
                    for metric_name in OFFLINE_METRICS[test]:
                        values = metrics[metric_name]
                        for key in ("reference", "candidate", "speedup"):
                            value = values[key]
                            if not isinstance(value, (int, float)) or value <= 0:
                                raise ValueError(f"{metric_name}.{key}={value}")
                    result["compare"] += 1
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    errors.append(f"{compare_path}: incomplete compare JSON: {exc}")
    if errors:
        result["status"] = "incomplete"
    return result


def validate_precision(root, name, prompts, errors, warnings):
    compare_path = root / "compare.json"
    evidence_path = root / "inductor_evidence.json"
    result = {"status": "ok", "n_prompts": None, "token_identical": None,
              "pr_3token_position_limit": None, "pr_3token_passed_prompts": None,
              "pr_3token_within_tolerance": None,
              "logprob_within_tolerance": None, "evidence": False}
    if not require_file(compare_path, errors):
        result["status"] = "incomplete"
        return result
    try:
        compare = load(compare_path)
    except json.JSONDecodeError as exc:
        errors.append(f"{compare_path}: invalid JSON: {exc}")
        result["status"] = "incomplete"
        return result
    result["n_prompts"] = compare.get("n_prompts")
    result["token_identical"] = compare.get("token_identical")
    result["pr_3token_position_limit"] = compare.get("pr_3token_position_limit")
    result["pr_3token_passed_prompts"] = compare.get("pr_3token_passed_prompts")
    result["pr_3token_within_tolerance"] = compare.get("pr_3token_within_tolerance")
    result["logprob_within_tolerance"] = compare.get("logprob_within_tolerance")
    if result["n_prompts"] != prompts:
        errors.append(f"{compare_path}: n_prompts={result['n_prompts']}, expected {prompts}")
    for key in ("token_identical", "text_identical"):
        value = compare.get(key)
        if not isinstance(value, int) or not 0 <= value <= prompts:
            errors.append(f"{compare_path}: invalid {key}={value}")
    if len(compare.get("logprob_by_prompt") or []) != prompts:
        errors.append(f"{compare_path}: logprob_by_prompt does not contain {prompts} prompts")
    if not isinstance(compare.get("logprob_within_tolerance"), bool):
        errors.append(f"{compare_path}: logprob_within_tolerance is not boolean")
    if result["pr_3token_position_limit"] is None:
        warnings.append(f"{compare_path}: PR 3-token fields are not recorded")
    else:
        if result["pr_3token_position_limit"] != 3:
            errors.append(f"{compare_path}: pr_3token_position_limit is not 3")
        passed = result["pr_3token_passed_prompts"]
        if not isinstance(passed, int) or not 0 <= passed <= prompts:
            errors.append(f"{compare_path}: invalid pr_3token_passed_prompts={passed}")
        if not isinstance(result["pr_3token_within_tolerance"], bool):
            errors.append(f"{compare_path}: pr_3token_within_tolerance is not boolean")
        calculated = sum(item.get("pr_3token_failure") is None
                         for item in compare.get("logprob_by_prompt") or [])
        if passed != calculated:
            errors.append(f"{compare_path}: PR 3-token passed count {passed} != {calculated}")
        if isinstance(result["pr_3token_within_tolerance"], bool) \
                and result["pr_3token_within_tolerance"] != (passed == prompts):
            errors.append(f"{compare_path}: inconsistent PR 3-token tolerance result")
    result["evidence"] = evidence_ok(evidence_path, errors, warnings)
    if errors:
        result["status"] = "incomplete"
    return result


def validate_task_accuracy(root, errors, warnings):
    result = {"status": "ok", "task_count": 0, "evidence": False}
    compare_path = root / "compare.json"
    if not require_file(compare_path, errors):
        result["status"] = "incomplete"
        return result
    require_file(root / "SUMMARY.md", errors)
    try:
        compare = load(compare_path)
        if compare.get("comparison_type") != "task_accuracy" or not compare.get("tasks"):
            raise ValueError("missing task_accuracy tasks")
        task_names = set(compare["tasks"])
        for task_name, values in compare["tasks"].items():
            for key in ("reference_score", "candidate_score", "difference_percentage_points"):
                if not isinstance(values.get(key), (int, float)):
                    raise ValueError(f"{task_name}.{key} is not numeric")
        raw = {}
        for track in ("eager", "inductor"):
            path = root / track / "accuracy_results.json"
            if not require_file(path, errors):
                continue
            raw[track] = load(path)
            for task_name in task_names:
                entry = raw[track].get(task_name)
                if not isinstance(entry, dict) or not isinstance(entry.get("num_prompts"), int):
                    errors.append(f"{path}: missing task entry {task_name}")
                    continue
                if entry.get("response_anomalies"):
                    warnings.append(f"{path}: response anomalies recorded for {task_name}")
        if len(raw) == 2:
            for task_name in task_names:
                reference = raw["eager"][task_name]
                candidate = raw["inductor"][task_name]
                if reference.get("num_prompts") != candidate.get("num_prompts"):
                    errors.append(f"{root}: prompt count differs for {task_name}")
                if reference.get("selection_sha256") != candidate.get("selection_sha256"):
                    errors.append(f"{root}: selected samples differ for {task_name}")
        result["task_count"] = len(task_names)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"{compare_path}: incomplete task accuracy comparison: {exc}")
    result["evidence"] = evidence_ok(root / "inductor_evidence.json", errors, warnings)
    if errors:
        result["status"] = "incomplete"
    return result


def acc_paths(batch, jobs, overrides, phase_requested):
    paths = {}
    for item in overrides:
        name, sep, value = item.partition("=")
        if not sep or not name or not value:
            raise SystemExit(f"--acc must be NAME=DIR, got {item}")
        paths[name] = Path(value)
    if phase_requested in ("auto", "correctness", "both"):
        for job in jobs:
            name = job["name"]
            if name not in paths:
                candidate = batch / name / "acc" / "correctness"
                if candidate.is_dir():
                    paths[name] = candidate
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, help="job list (default: BATCH/jobs.txt)")
    parser.add_argument("--rounds", type=int, required=True,
                        help="default/Inductor rounds expected per benchmark task")
    parser.add_argument("--capture", type=int, help="required max cudagraph capture size")
    parser.add_argument("--prompts", type=int, default=8,
                        help="fixed prompts expected per correctness task (default: 8)")
    parser.add_argument("--acc", action="append", default=[],
                        help="correctness directory NAME=DIR; repeatable")
    parser.add_argument("--phase", choices=("auto", "performance", "serving_performance",
                                            "offline_performance", "engine_performance",
                                            "correctness", "precision", "accuracy", "task_accuracy", "both"),
                        default="auto")
    parser.add_argument("--json", type=Path, help="write machine-readable validation JSON")
    parser.add_argument("--quiet", action="store_true", help="only print the status lines")
    args = parser.parse_args()
    args.phase = {"serving_performance": "performance", "engine_performance": "offline_performance",
                  "precision": "correctness", "accuracy": "task_accuracy"}.get(args.phase, args.phase)

    if args.rounds < 1:
        raise SystemExit("--rounds must be positive")
    if not args.batch.is_dir():
        raise SystemExit(f"batch does not exist: {args.batch}")
    jobs_path = args.jobs or args.batch / "jobs.txt"
    if not jobs_path.is_file():
        raise SystemExit(f"job list does not exist: {jobs_path} (use --jobs)")
    jobs = read_jobs(jobs_path)
    loads_by_name = {job["name"]: loads_for(job["extra"]) for job in jobs}
    names = [job["name"] for job in jobs]
    errors = []
    warnings = []

    perf_requested = args.phase in ("auto", "performance", "both")
    offline_requested = args.phase in ("auto", "offline_performance")
    corr_requested = args.phase in ("auto", "correctness", "both")
    task_accuracy_requested = args.phase in ("auto", "task_accuracy")
    perf_statuses, perf_duplicates = read_compatible_statuses(args.batch, "performance") \
        if perf_requested else ({}, [])
    offline_statuses, offline_duplicates = read_compatible_statuses(args.batch, "offline_performance") \
        if offline_requested else ({}, [])
    corr_statuses, corr_duplicates = read_compatible_statuses(args.batch, "correctness") \
        if corr_requested else ({}, [])
    task_accuracy_statuses, task_accuracy_duplicates = read_statuses(args.batch, "task_accuracy") \
        if task_accuracy_requested else ({}, [])
    duplicates = perf_duplicates + offline_duplicates + corr_duplicates + task_accuracy_duplicates
    if duplicates:
        errors.append(f"duplicate status names: {sorted(set(duplicates))}")
    # --jobs may narrow a batch to a subset for a re-run; statuses outside that
    # subset belong to other tasks and are intentionally ignored.
    perf_statuses = {k: v for k, v in perf_statuses.items() if k in names}
    offline_statuses = {k: v for k, v in offline_statuses.items() if k in names}
    corr_statuses = {k: v for k, v in corr_statuses.items() if k in names}
    task_accuracy_statuses = {k: v for k, v in task_accuracy_statuses.items() if k in names}
    for phase, statuses in (("performance", perf_statuses),
                            ("offline_performance", offline_statuses),
                            ("correctness", corr_statuses),
                            ("task_accuracy", task_accuracy_statuses)):
        missing = set(names) - set(statuses)
        if statuses and missing:
            errors.append(f"{phase}: missing status for {sorted(missing)}")

    execute_perf = perf_requested and (bool(perf_statuses) or args.phase in ("performance", "both"))
    execute_offline = offline_requested and (bool(offline_statuses) or args.phase == "offline_performance")
    execute_corr = corr_requested
    execute_task_accuracy = task_accuracy_requested and (
        bool(task_accuracy_statuses) or args.phase == "task_accuracy")
    if args.phase == "performance" and not perf_statuses:
        errors.append("performance: no performance status files")
    if args.phase == "offline_performance" and not offline_statuses:
        errors.append("offline_performance: no offline performance status files")
    if args.phase == "correctness" and not corr_statuses and not args.acc:
        errors.append("correctness: no correctness status files or --acc directories")
    if args.phase == "task_accuracy" and not task_accuracy_statuses:
        errors.append("task_accuracy: no task accuracy status files")

    performance = None
    if execute_perf:
        performance = {"tasks_total": len(perf_statuses), "tasks_ok": 0,
                       "tasks_failed": [], "compare": 0, "expected_compare": 0,
                       "evidence": 0, "expected_evidence": 0,
                       "request_groups": 0, "completed_requests": 0,
                       "outside_threshold": [], "errors": [],
                       "warnings": []}
        for name, rc in sorted(perf_statuses.items()):
            if name not in names:
                continue
            if rc != "0":
                root = args.batch / name / "perf" / "performance"
                performance["tasks_failed"].append({
                    "name": name, "rc": rc,
                    "compare": len(list((root / "compare").glob("*.json")))
                    if (root / "compare").is_dir() else 0,
                    "has_log": (args.batch / "logs" / f"performance_{name}.log").is_file()
                    or (args.batch / "logs" / f"perf_{name}.log").is_file(),
                })
                continue
            performance["tasks_ok"] += 1
            local_errors = []
            result = validate_performance(args.batch, name, args.rounds, args.capture,
                                          local_errors, performance["warnings"],
                                          loads_by_name.get(name, LOADS))
            errors.extend(local_errors)
            performance["errors"].extend(local_errors)
            performance["compare"] += result["compare"]
            performance["expected_compare"] += result["expected_compare"]
            performance["evidence"] += result["evidence"]
            performance["expected_evidence"] += args.rounds
            performance["request_groups"] += result["request_groups"]
            performance["completed_requests"] += result["completed_requests"]
            performance["outside_threshold"].extend(
                {"name": name, **row} for row in result["outside_threshold"])

    offline_performance = None
    if execute_offline:
        offline_performance = {"tasks_total": len(offline_statuses), "tasks_ok": 0,
                               "tasks_failed": [], "compare": 0, "expected_compare": 0,
                               "evidence": 0, "expected_evidence": 0,
                               "latency_iterations": 0, "raw_results": 0,
                               "errors": [], "warnings": []}
        for name, rc in sorted(offline_statuses.items()):
            if rc != "0":
                root = args.batch / name / "offline" / "offline_performance"
                offline_performance["tasks_failed"].append({
                    "name": name, "rc": rc,
                    "compare": len(list((root / "compare").glob("*.json")))
                    if (root / "compare").is_dir() else 0,
                    "has_log": (args.batch / "logs" / f"offline_performance_{name}.log").is_file(),
                })
                continue
            offline_performance["tasks_ok"] += 1
            local_errors = []
            result = validate_offline_performance(args.batch, name, args.rounds,
                                                  local_errors, offline_performance["warnings"])
            errors.extend(local_errors)
            offline_performance["errors"].extend(local_errors)
            offline_performance["compare"] += result["compare"]
            offline_performance["expected_compare"] += result["expected_compare"]
            offline_performance["evidence"] += result["evidence"]
            offline_performance["expected_evidence"] += args.rounds * len(OFFLINE_TESTS)
            offline_performance["latency_iterations"] += result["latency_iterations"]
            offline_performance["raw_results"] += result["raw_results"]

    correctness = None
    paths = acc_paths(args.batch, jobs, args.acc, args.phase) if execute_corr else {}
    if execute_corr and (paths or corr_statuses):
        unknown = set(paths) - set(names)
        if unknown:
            errors.append(f"correctness: --acc names outside jobs list: {sorted(unknown)}")
        correctness = {"tasks_total": len(paths), "tasks_valid": 0, "tasks_failed": [],
                       "token_full": 0, "pr_3token_pass": 0, "logprob_pass": 0, "evidence": 0,
                       "results": [], "errors": [], "warnings": []}
        for name in names:
            root = paths.get(name)
            rc = corr_statuses.get(name)
            if root is None:
                if rc is not None:
                    correctness["tasks_failed"].append({"name": name, "rc": rc,
                                                        "reason": "missing compare.json"})
                continue
            local_errors = []
            result = validate_precision(root, name, args.prompts, local_errors,
                                        correctness["warnings"])
            errors.extend(local_errors)
            correctness["errors"].extend(local_errors)
            if result["status"] == "ok":
                correctness["tasks_valid"] += 1
                correctness["evidence"] += result["evidence"]
                if result["token_identical"] == result["n_prompts"]:
                    correctness["token_full"] += 1
                if result["pr_3token_within_tolerance"]:
                    correctness["pr_3token_pass"] += 1
                if result["logprob_within_tolerance"]:
                    correctness["logprob_pass"] += 1
            else:
                correctness["tasks_failed"].append({"name": name, "rc": rc,
                                                    "reason": "incomplete compare"})
            correctness["results"].append({"name": name, "runner_rc": rc, **result})

    task_accuracy = None
    if execute_task_accuracy:
        task_accuracy = {"tasks_total": len(task_accuracy_statuses), "tasks_valid": 0,
                         "tasks_failed": [], "task_count": 0, "evidence": 0,
                         "results": [], "errors": [], "warnings": []}
        for name, rc in sorted(task_accuracy_statuses.items()):
            root = args.batch / name / "task_accuracy" / "accuracy"
            if rc != "0":
                task_accuracy["tasks_failed"].append({
                    "name": name, "rc": rc,
                    "has_log": (args.batch / "logs" / f"task_accuracy_{name}.log").is_file()})
                continue
            local_errors = []
            result = validate_task_accuracy(root, local_errors, task_accuracy["warnings"])
            errors.extend(local_errors)
            task_accuracy["errors"].extend(local_errors)
            if result["status"] == "ok":
                task_accuracy["tasks_valid"] += 1
                task_accuracy["task_count"] += result["task_count"]
                task_accuracy["evidence"] += result["evidence"]
            else:
                task_accuracy["tasks_failed"].append({"name": name, "rc": rc,
                                                      "reason": "incomplete comparison"})
            task_accuracy["results"].append({"name": name, "runner_rc": rc, **result})

    if performance is None and offline_performance is None and correctness is None and task_accuracy is None:
        errors.append("no performance, offline performance, precision or task accuracy results found")

    # Each phase collected its own warnings; surface them in the summary as well.
    for section in (performance, offline_performance, correctness, task_accuracy):
        if section:
            warnings.extend(section["warnings"])

    failed_tasks = []
    if performance:
        failed_tasks.extend({"phase": "performance", **item}
                            for item in performance["tasks_failed"])
    if offline_performance:
        failed_tasks.extend({"phase": "offline_performance", **item}
                            for item in offline_performance["tasks_failed"])
    if correctness:
        failed_tasks.extend({"phase": "correctness", **item}
                            for item in correctness["tasks_failed"])
    if task_accuracy:
        failed_tasks.extend({"phase": "task_accuracy", **item}
                            for item in task_accuracy["tasks_failed"])

    if errors:
        overall = "FAIL"
        exit_code = 2
    elif failed_tasks:
        overall = "PARTIAL"
        exit_code = 1
    else:
        overall = "PASS"
        exit_code = 0

    payload = {"batch": str(args.batch), "jobs": str(jobs_path), "rounds": args.rounds,
               "capture": args.capture, "overall": overall,
               "performance": performance, "offline_performance": offline_performance,
               "correctness": correctness, "task_accuracy": task_accuracy,
               "failed_tasks": failed_tasks,
               "errors": errors, "warnings": warnings}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    print(f"BATCH {args.batch}")
    if performance:
        print(f"PERFORMANCE tasks={performance['tasks_ok']}/{performance['tasks_total']} ok "
              f"failed={len(performance['tasks_failed'])} "
              f"compare={performance['compare']}/{performance['expected_compare']} "
              f"evidence={performance['evidence']}/{performance['expected_evidence']} "
              f"request_groups={performance['request_groups']} "
              f"requests={performance['completed_requests']} "
              f"outside_threshold={len(performance['outside_threshold'])}")
    if offline_performance:
        print(f"OFFLINE_PERFORMANCE tasks={offline_performance['tasks_ok']}/"
              f"{offline_performance['tasks_total']} ok "
              f"failed={len(offline_performance['tasks_failed'])} "
              f"compare={offline_performance['compare']}/{offline_performance['expected_compare']} "
              f"evidence={offline_performance['evidence']}/{offline_performance['expected_evidence']} "
              f"latency_iterations={offline_performance['latency_iterations']} "
              f"raw_results={offline_performance['raw_results']}")
    if correctness:
        print(f"PRECISION valid={correctness['tasks_valid']}/{correctness['tasks_total']} "
              f"failed={len(correctness['tasks_failed'])} "
              f"token_full={correctness['token_full']} "
              f"pr_3token_pass={correctness['pr_3token_pass']} "
              f"logprob_pass={correctness['logprob_pass']} "
              f"evidence={correctness['evidence']}/{correctness['tasks_valid']}")
    if task_accuracy:
        print(f"TASK_ACCURACY valid={task_accuracy['tasks_valid']}/{task_accuracy['tasks_total']} "
              f"failed={len(task_accuracy['tasks_failed'])} "
              f"tasks={task_accuracy['task_count']} "
              f"evidence={task_accuracy['evidence']}/{task_accuracy['tasks_valid']}")
    if not args.quiet:
        for item in failed_tasks:
            print(f"TASK_FAILED phase={item['phase']} name={item['name']} "
                  f"rc={item.get('rc')} compare={item.get('compare', '-')}")
        if performance:
            for item in performance["outside_threshold"]:
                print(f"OUTSIDE_THRESHOLD name={item['name']} load={item['load']} "
                      f"round={item['round']} throughput={item['output_throughput_speedup']:.6f} "
                      f"tpot={item['tpot_speedup']:.6f} ttft={item['ttft_speedup']:.6f}")
        for message in errors:
            print(f"ERROR {message}")
        for message in warnings:
            print(f"WARNING {message}")
    print(f"RESULT {overall} errors={len(errors)} failed_tasks={len(failed_tasks)} "
          f"warnings={len(warnings)}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
