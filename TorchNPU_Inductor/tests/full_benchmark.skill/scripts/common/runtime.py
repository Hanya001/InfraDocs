import argparse
import hashlib
import importlib.metadata
import json
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

PACKAGES = ("torch", "torch-npu", "triton-ascend", "vllm", "vllm-ascend")
ENVIRONMENT = (
    "ASCEND_RT_VISIBLE_DEVICES", "TORCHINDUCTOR_NPU_BACKEND", "VLLM_USE_V2_MODEL_RUNNER",
    "VLLM_USE_BREAKABLE_CUDAGRAPH", "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR",
    "TRITON_CACHE_DIR", "TORCH_COMPILE_DEBUG_DIR", "VLLM_WORKER_MULTIPROC_METHOD",
)
FATAL_PATTERNS = ("EngineCore failed to start",)


def inspect(args, parser):
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    errors = []
    config_path = args.model / "config.json"
    config = {}
    if not config_path.is_file():
        errors.append("config.json is missing")
    else:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            errors.append(f"config.json is invalid: {error}")
    shards = list(args.model.glob("*.safetensors"))
    if not shards:
        errors.append("no safetensors files found")
    indexes = list(args.model.glob("*.safetensors.index.json"))
    if len(shards) > 1 and not indexes:
        errors.append("multiple shards found without a safetensors index")
    missing_shards = []
    for index in indexes:
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
            names = set(data.get("weight_map", {}).values())
            missing_shards.extend(name for name in sorted(names) if not (args.model / name).is_file())
        except (json.JSONDecodeError, TypeError) as error:
            errors.append(f"invalid index {index.name}: {error}")
    if missing_shards:
        errors.append(f"index references {len(missing_shards)} missing shards")
    if args.expected_name and args.model.name != args.expected_name:
        errors.append(f"directory name {args.model.name!r} does not match {args.expected_name!r}")
    report = {"model": str(args.model), "expected_name": args.expected_name,
              "valid": not errors, "errors": errors, "architectures": config.get("architectures"),
              "model_type": config.get("model_type"),
              "quantization_fields": {key: value for key, value in config.items() if "quant" in key.lower()},
              "safetensors_files": len(shards), "index_files": [path.name for path in indexes],
              "missing_shards": missing_shards}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WEIGHTS " + json.dumps(report, ensure_ascii=False), flush=True)
    if errors:
        raise SystemExit(1)


def git_info(path):
    def git(*arguments):
        return subprocess.run(["git", "-C", str(path), *arguments], check=False,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8", errors="replace")
    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain")
    return {"path": str(path), "head": head.stdout.strip() if head.returncode == 0 else None,
            "dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
            "error": (head.stderr or dirty.stderr).strip() or None}


def file_hash(path):
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(args, parser):
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    repositories = []
    for name in (".", "pytorch", "vllm-ascend", "triton-ascend"):
        path = args.workspace / name
        if (path / ".git").exists():
            repositories.append(git_info(path))
    settings = {}
    for item in args.setting:
        name, separator, value = item.partition("=")
        if not separator or not name:
            parser.error(f"--setting expects NAME=VALUE, got {item!r}")
        settings[name] = value
    report = {"time": datetime.now().astimezone().isoformat(), "python": sys.executable,
              "python_version": sys.version, "workspace": str(args.workspace), "packages": packages,
              "repositories": repositories, "environment": {name: os.environ.get(name) for name in ENVIRONMENT},
              "settings": settings,
              "env_sha256": file_hash(args.workspace / "env.sh")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ENVIRONMENT_RECORDED {args.out}", flush=True)


KV_CACHE_MEMORY = re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB")
KV_CACHE_SIZE = re.compile(r"NPU KV cache size:\s*([\d,]+) tokens,\s*"
                           r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x")


def kv_cache(args, parser):
    """Append the KV-cache numbers printed at one server start to environment.json."""
    if not args.log.is_file():
        parser.error(f"log not found: {args.log}")
    text = args.log.read_text(encoding="utf-8", errors="replace")
    memory = KV_CACHE_MEMORY.findall(text)
    size = KV_CACHE_SIZE.findall(text)
    if not memory and not size:
        print(f"KV_CACHE_MISSING log={args.log}", flush=True)
        return
    record = {"log": str(args.log)}
    if memory:
        record["available_gib"] = float(memory[-1])
    if size:
        tokens, per_request, factor = size[-1]
        record["tokens"] = int(tokens.replace(",", ""))
        record["max_concurrency_tokens_per_request"] = int(per_request.replace(",", ""))
        record["concurrency_factor"] = float(factor)
    environment = (json.loads(args.environment.read_text(encoding="utf-8"))
                   if args.environment.is_file() else {})
    environment.setdefault("kv_cache", {})[args.label] = record
    args.environment.parent.mkdir(parents=True, exist_ok=True)
    args.environment.write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"KV_CACHE_RECORDED {args.environment} {args.label} "
          f"{json.dumps(record, ensure_ascii=False)}", flush=True)


# Lines that tell whether an Inductor run stayed on the Inductor path. The positive
# marker is printed by vllm-ascend's platform.py once the final config is known; the
# default-compiler markers appear only when AscendCompiler compiles the model; the
# inert-track warnings are the two ways vllm-ascend leaves backend=inductor configured
# but compiles nothing; the left-path warnings are what vLLM prints before it runs a
# shape eager or recompiles after a cache load failure.
INDUCTOR_TRACK_ACTIVE = r"Inductor compile-backend track active"
DEFAULT_COMPILER_MARKERS = (r"AscendCompiler", r"npugraph_ex", r"NPUGRAPH_EX", r"torchair",
                            r"npu_fx_compiler", r"Using OOT custom backend for compilation")
INERT_TRACK_MARKERS = (r"the inductor track is inert",
                       r"the inductor track was\s+already silently disabled")
LEFT_PATH_MARKERS = (r"recompile_limit", r"cache_size_limit",
                     r"Compiling model again due to a load failure")


def log_path_check(text):
    """What one log says about the Inductor path: configured, compiled or loaded, and no sign of leaving it."""
    startup = [line for line in text.splitlines() if "Initializing a V1 LLM engine" in line]
    counts = {
        "track_active": len(re.findall(INDUCTOR_TRACK_ACTIVE, text)),
        "cold_compiles": len(re.findall(r"\[backbone\] Compiling a graph for compile range", text)),
        "cache_loads": len(re.findall(r"Directly load the compiled graph", text)),
        "inductor_debug_traces": len(re.findall(r"torch/_inductor/debug\.py.* debug trace", text)),
        "triton_kernel_compiles": len(re.findall(r"bishengir-compile \S*kernel\.mlir", text)),
        "default_compiler_lines": sum(len(re.findall(marker, text)) for marker in DEFAULT_COMPILER_MARKERS),
        "inert_track_warnings": sum(len(re.findall(marker, text)) for marker in INERT_TRACK_MARKERS),
        "left_path_warnings": sum(len(re.findall(marker, text)) for marker in LEFT_PATH_MARKERS),
    }
    check = {"startup_lines": len(startup),
             "startup_backend_inductor": bool(startup) and all("'backend': 'inductor'" in line for line in startup),
             "enforce_eager": any("enforce_eager=True" in line for line in startup),
             **counts}
    configured = check["startup_backend_inductor"] and not check["enforce_eager"]
    left = counts["default_compiler_lines"] + counts["inert_track_warnings"] + counts["left_path_warnings"]
    if not configured or left:
        check["verdict"] = "other_path"
    elif counts["track_active"] and counts["cold_compiles"] + counts["cache_loads"]:
        check["verdict"] = "inductor"
    else:
        check["verdict"] = "unconfirmed"
    return check


def evidence(args, parser):
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    log_texts = {str(path): path.read_text(encoding="utf-8", errors="replace") for path in args.log}
    combined = "\n".join(log_texts.values())
    backend_in_config = False
    actual_config = None
    if args.run_config:
        config = json.loads(args.run_config.read_text(encoding="utf-8"))
        actual_config = config.get("actual_compilation_config")
        requested = config.get("requested_compilation_config")
        if requested is not None:
            backend_in_config = requested.get("backend") == "inductor"
        else:
            engine = config.get("engine_kwargs", config)
            backend_in_config = engine.get("compilation_config", {}).get("backend") == "inductor"
    artifacts = []
    for root in [*args.cache_dir, *args.artifact_dir]:
        for pattern in ("output_code.py", "*.npubin", "*.ttir", "*.ttadapter"):
            artifacts.extend(str(path) for path in root.rglob(pattern) if path.is_file())
    result = {
        "backend_in_config": backend_in_config,
        "actual_compilation_config": actual_config,
        "backend_in_log": bool(re.search(r"backend[=:\" ]+inductor", combined, re.IGNORECASE)),
        "artifacts": artifacts,
        "cudagraph_modes": sorted(set(re.findall(r"cudagraph_mode[=:\" ]+([A-Z_]+)", combined))),
        "capture_log_lines": len(re.findall(r"(?i)cudagraph.*captur|captur.*cudagraph", combined)),
        "replay_log_lines": len(re.findall(r"(?i)cudagraph.*replay|replay.*cudagraph", combined)),
        "log_path_check": log_path_check(combined),
    }
    result["log_path_verdict"] = result["log_path_check"]["verdict"]
    actual_backend = actual_config.get("backend") == "inductor" if actual_config else False
    result["has_inductor_evidence"] = bool(actual_backend or result["backend_in_log"] or artifacts)
    report = {"comparison_type": "inductor_evidence", "logs": list(log_texts),
              "cache_dirs": [str(path) for path in args.cache_dir],
              "artifact_dirs": [str(path) for path in args.artifact_dir],
              "run_config": str(args.run_config) if args.run_config else None, "evidence": result}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("EVIDENCE " + json.dumps(result, ensure_ascii=False), flush=True)
    if args.require_inductor and not result["has_inductor_evidence"]:
        raise SystemExit(1)


def process_group_exists(process):
    pgid = process.pid
    if sys.platform.startswith("linux") and os.path.isdir("/proc"):
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                stat = Path(f"/proc/{name}/stat").read_text(encoding="utf-8")
                fields = stat[stat.rfind(")") + 2:].split()
                if len(fields) >= 3 and int(fields[2]) == pgid and fields[0] != "Z":
                    return True
            except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
                continue
        return False
    if os.name == "nt":
        return process.poll() is None
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_process(process, grace_s=30):
    if not process_group_exists(process):
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        return
    try:
        if os.name == "nt":
            process.terminate()
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and process_group_exists(process):
        try:
            process.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            pass
    if process_group_exists(process):
        try:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def read_output(stream, events):
    try:
        for line in iter(stream.readline, ""):
            events.put(("line", line))
    finally:
        events.put(("eof", ""))


def execute(command, timeout_s, environment):
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", bufsize=1,
                               env=environment, start_new_session=os.name != "nt")
    parent_pid = os.getppid()
    events = queue.Queue()
    threading.Thread(target=read_output, args=(process.stdout, events), daemon=True).start()
    received_signal = []

    def on_signal(signum, frame):
        received_signal.append(signum)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    deadline = time.monotonic() + timeout_s
    return_code = None
    reason = None
    grace_s = 30
    main_exit_at = None
    eof = False
    fatal_reason = None
    drain_until = None
    while return_code is None:
        if fatal_reason is not None and ((eof and process.poll() is not None)
                                         or time.monotonic() >= drain_until):
            return_code, reason, grace_s = 1, fatal_reason, 10
            break
        if received_signal:
            return_code, reason, grace_s = 128 + received_signal[0], f"received signal {received_signal[0]}", 5
            break
        if os.name != "nt" and os.getppid() != parent_pid:
            return_code, reason, grace_s = 125, "parent process exited", 5
            break
        if time.monotonic() >= deadline:
            return_code, reason = 124, f"total timeout after {timeout_s}s"
            break
        child_return_code = process.poll()
        if child_return_code is not None:
            if main_exit_at is None:
                main_exit_at = time.monotonic()
            if fatal_reason is None and (eof or time.monotonic() - main_exit_at >= 2):
                return_code = child_return_code
                if process_group_exists(process):
                    reason, grace_s = "main process exited with residual children", 5
                    break
                return return_code
        try:
            kind, line = events.get(timeout=0.05 if main_exit_at is not None else 0.2)
        except queue.Empty:
            continue
        if kind == "eof":
            eof = True
            continue
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
        except BrokenPipeError:
            return_code, reason, grace_s = 125, "output pipe closed", 5
            break
        matched = next((pattern for pattern in FATAL_PATTERNS if pattern in line), None)
        if matched and fatal_reason is None:
            # The traceback comes right after the fatal line. Keep reading for a few
            # seconds before stopping the process group, or it never reaches the log.
            fatal_reason = f"fatal engine event: {matched}"
            drain_until = time.monotonic() + 5
    print(f"SUPERVISOR_STOP reason={reason} pgid={process.pid}", flush=True)
    stop_process(process, grace_s=grace_s)
    if reason.startswith("fatal engine event") and process.returncode not in (None, 0):
        return process.returncode if process.returncode > 0 else 128 - process.returncode
    return return_code


def parse_devices(value, parser):
    if not value:
        return []
    try:
        devices = sorted({int(item) for item in value.split(",")})
    except ValueError:
        parser.error("--devices must be a comma-separated list of integers")
    if not devices or any(device < 0 for device in devices):
        parser.error("--devices must contain non-negative device IDs")
    return devices


def busy_devices(output, devices, max_used_mb, ignore_processes=False):
    """Cards that are absent, have a process, or exceed the HBM usage threshold.

    npu-smi prints the per-card data row in two layouts depending on the terminal: with pipes
    between the util / memory / HBM columns, or with those three columns merged into one field.
    The HBM is taken as the last "used / total" pair of that row in either layout; a
    process-table row (card id and pid in the first two columns) marks the card busy.  With
    ignore_processes, only HBM counts, which is what a caller wants while npu_run.sh keeps a
    small holder process on a card it has already reserved.
    """
    busy = set()
    seen = set()
    selected = {str(device) for device in devices}
    current_card = None
    for line in output.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) < 2:
            continue
        first = fields[1].split()
        is_chip_row = len(fields) >= 3 and re.match(r"^[0-9A-Fa-f]+:", fields[2])
        if first and first[0].isdigit() and not is_chip_row:
            current_card = first[0]
            if current_card in selected:
                seen.add(current_card)
        if current_card not in selected:
            continue
        if not ignore_processes and len(fields) >= 3 and first and first[0].isdigit() \
                and fields[2].isdigit():
            busy.add(int(current_card))
        pairs = re.findall(r"(\d+)\s*/\s*(\d+)", " ".join(fields[1:]))
        if pairs and int(pairs[-1][0]) > max_used_mb:
            busy.add(int(current_card))
    busy.update(int(card) for card in selected - seen)
    return sorted(busy)


def check_devices(args, parser):
    devices = parse_devices(args.devices, parser)
    if not devices:
        parser.error("--devices cannot be empty")
    if args.max_used_mb < 0:
        parser.error("--max-used-mb cannot be negative")
    try:
        completed = subprocess.run(["npu-smi", "info"], check=False,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
    except OSError as error:
        raise SystemExit(f"failed to execute npu-smi info: {error}")
    if completed.returncode != 0:
        raise SystemExit(f"npu-smi info failed: {completed.stdout.strip()}")
    busy = busy_devices(completed.stdout, devices, args.max_used_mb, args.ignore_processes)
    if busy:
        raise SystemExit("NPU devices unavailable or not idle: " + ",".join(map(str, busy)))
    print("DEVICES_IDLE " + ",".join(map(str, devices)), flush=True)


def exec_command(args, parser):
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.cache_dir.exists() and not args.cache_dir.is_dir():
        parser.error(f"cache path is not a directory: {args.cache_dir}")
    # npu_run.sh has already selected and reserved the cards; record the same
    # device list so runtime.json stays self-describing.
    devices = parse_devices(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", ""), parser)
    cache_state = "warm" if args.cache_dir.exists() and any(args.cache_dir.iterdir()) else "cold"
    cache_dir = args.cache_dir.resolve()
    paths = {"VLLM_CACHE_ROOT": cache_dir / "vllm_cache",
             "TORCHINDUCTOR_CACHE_DIR": cache_dir / "inductor",
             "TRITON_CACHE_DIR": cache_dir / "triton"}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    if args.compile_debug_dir:
        paths["TORCH_COMPILE_DEBUG_DIR"] = args.compile_debug_dir.resolve()
        paths["TORCH_COMPILE_DEBUG_DIR"].mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update({name: str(path) for name, path in paths.items()})
    if devices:
        environment["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(device) for device in devices)
    run_command = command
    if args.workspace:
        workspace = args.workspace.resolve()
        # A workspace env.sh may export cache or device variables unconditionally, so
        # re-apply the per-run values after sourcing it; otherwise runs share caches or
        # land on the wrong cards.
        exports = " ".join(f"export {name}={shlex.quote(str(path))}" for name, path in paths.items())
        if devices:
            exports += " export ASCEND_RT_VISIBLE_DEVICES=" \
                       + shlex.quote(",".join(str(device) for device in devices))
        run_command = ["bash", "-lc",
                       f"cd {shlex.quote(str(workspace))} && source ./env.sh && {exports} "
                       f"&& exec {shlex.join(command)}"]
    state = {"cache_dir": str(cache_dir), "cache_state": cache_state,
             "cache_paths": {name: str(path) for name, path in paths.items()},
             "workspace": str(args.workspace.resolve()) if args.workspace else None,
             "devices": devices, "timeout_s": args.timeout, "command": command, "return_code": None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RUNTIME " + json.dumps(state, ensure_ascii=False), flush=True)
    try:
        return_code = execute(run_command, args.timeout, environment)
    except BaseException:
        state["return_code"] = 130
        args.out.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    state["return_code"] = return_code
    args.out.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    raise SystemExit(return_code)


def main():
    parser = argparse.ArgumentParser(description="Prepare runtime context or execute one supervised command.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    device_parser = subparsers.add_parser("check-devices", help="Check that selected NPUs have no processes or significant HBM use.")
    device_parser.add_argument("--devices", required=True)
    device_parser.add_argument("--max-used-mb", type=int, default=8192)
    device_parser.add_argument("--ignore-processes", action="store_true",
                               help="Check HBM only; ignore process rows left by a device holder.")
    device_parser.set_defaults(handler=check_devices)
    exec_parser = subparsers.add_parser("exec", help="Run a command with per-run caches and supervision.")
    exec_parser.add_argument("--cache-dir", type=Path, required=True)
    exec_parser.add_argument("--out", type=Path, required=True)
    exec_parser.add_argument("--workspace", type=Path)
    exec_parser.add_argument("--compile-debug-dir", type=Path)
    exec_parser.add_argument("--timeout", type=int, default=3600)
    exec_parser.add_argument("command", nargs=argparse.REMAINDER)
    exec_parser.set_defaults(handler=exec_command)
    inspect_parser = subparsers.add_parser("inspect", help="Inspect model weights and quantization fields.")
    inspect_parser.add_argument("--model", type=Path, required=True)
    inspect_parser.add_argument("--expected-name")
    inspect_parser.add_argument("--out", type=Path, required=True)
    inspect_parser.set_defaults(handler=inspect)
    snapshot_parser = subparsers.add_parser("snapshot", help="Record software and runtime environment.")
    snapshot_parser.add_argument("--workspace", type=Path, required=True)
    snapshot_parser.add_argument("--out", type=Path, required=True)
    snapshot_parser.add_argument("--setting", action="append", default=[], metavar="NAME=VALUE",
                                 help="Test setting to record next to the environment; repeatable.")
    snapshot_parser.set_defaults(handler=snapshot)
    kv_parser = subparsers.add_parser("kv-cache", help="Record KV cache numbers from one server log.")
    kv_parser.add_argument("--log", type=Path, required=True)
    kv_parser.add_argument("--environment", type=Path, required=True)
    kv_parser.add_argument("--label", required=True)
    kv_parser.set_defaults(handler=kv_cache)
    evidence_parser = subparsers.add_parser("evidence", help="Collect Inductor path evidence.")
    evidence_parser.add_argument("--log", type=Path, action="append", default=[])
    evidence_parser.add_argument("--cache-dir", type=Path, action="append", default=[])
    evidence_parser.add_argument("--artifact-dir", type=Path, action="append", default=[])
    evidence_parser.add_argument("--run-config", type=Path)
    evidence_parser.add_argument("--out", type=Path, required=True)
    evidence_parser.add_argument("--require-inductor", action="store_true")
    evidence_parser.set_defaults(handler=evidence)
    args = parser.parse_args()
    args.handler(args, parser)


if __name__ == "__main__":
    main()
