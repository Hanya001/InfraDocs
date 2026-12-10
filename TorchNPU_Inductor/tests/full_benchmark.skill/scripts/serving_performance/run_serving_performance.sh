#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_serving_performance.sh --model PATH --workspace PATH --results PATH --sharegpt PATH [options]

Options:
  --devices IDS   Comma-separated NPU IDs (default: 0)
  --tp N          Tensor parallel size per DP rank (default: 1)
  --dp N          Data parallel size; devices must equal TP * DP (default: 1)
  --cache-root PATH  Existing cache directory containing default/ and inductor/
  --enable-prefix-caching  Enable prefix caching explicitly
                   (default: leave vLLM/vllm-ascend's choice).
  --enable-expert-parallel  Enable expert parallel
  --quantization NAME  Override quantization method
  --trust-remote-code  Allow checkpoint-provided model code
  --kv-cache-dtype TYPE  Override KV Cache dtype, for example int8
  --tokenizer-mode MODE  Override tokenizer mode
  --additional-config JSON  Pass vLLM additional configuration as a JSON object
  --mtp          Enable MTP speculative decoding
  --mtp-tokens N Number of speculative tokens (default: 1)
  --max-model-len N  Override maximum model context length
  --max-num-seqs N  Maximum number of sequences per iteration (default: 256, the value the
                   offline runner passes as well, for every model)
  --cudagraph-mode MODE  Graph capture mode for both tracks, e.g. FULL_DECODE_ONLY
                   (default: leave vLLM's choice). Only valid for default/inductor.
  --inductor-emulate-precision-casts
                   Preserve intermediate BF16/FP16 casts on the Inductor track only.
  --tracks LIST   Space- or comma-separated tracks to run (default: "default inductor").
                   Runs with one track skip the default/inductor comparison.
  --gpu-memory-utilization N  Override vLLM memory utilization fraction
  --vllm-arg VALUE Pass VALUE straight through to the vLLM server; repeatable, for
                   options this script does not wrap (for example --block-size 128)
  --repeats N     Number of default/Inductor rounds (default: 3)
  --capture-size N  Max cudagraph capture size in tokens for BOTH tracks
                   (default: leave vLLM/vllm-ascend's choice).
                   Expands to sizes [1,2,4,8,16,24,32] then powers of two up to N.
  --qps LIST      Comma-separated ShareGPT request rates (default: 4,16,inf).
                   Use 'none' to skip ShareGPT loads.
  --skip-long     Skip the random 8192 long-context load.
  --load-retries N  Extra attempts for a load whose requests fail or come back incomplete
                   (default: 2, 0 disables). The load is re-run on the same server; each
                   failed result is kept as <name>.failed_attempt<k>.json.
  --timeout SEC   Timeout for each server process, including its startup wait (default: 21600)
  -h, --help      Show this help
EOF
}

MODEL=
WORKSPACE=
ROOT=
SHAREGPT=
DEVICES=0
TP=1
DP=1
CACHE_ROOT=
PREFIX_CACHING=
EXTRA_ARGS=()
VLLM_ARGS=()
MAX_NUM_SEQS=(--max-num-seqs 256)
CUDAGRAPH_MODE=
INDUCTOR_EMULATE_PRECISION_CASTS=0
TRACKS="default inductor"
REPEATS=3
TIMEOUT=21600
CAPTURE_SIZE=
CAPTURE_ARGS=()
QPS_LIST="4 16 inf"
SKIP_LONG=0
LOAD_RETRIES=2
while [[ $# -gt 0 ]]; do
  case $1 in
    --model) MODEL=$2; shift 2 ;;
    --workspace) WORKSPACE=$2; shift 2 ;;
    --results) ROOT=$2; shift 2 ;;
    --sharegpt) SHAREGPT=$2; shift 2 ;;
    --devices) DEVICES=$2; shift 2 ;;
    --tp) TP=$2; shift 2 ;;
    --dp) DP=$2; shift 2 ;;
    --cache-root) CACHE_ROOT=$2; shift 2 ;;
    --enable-prefix-caching) PREFIX_CACHING=--enable-prefix-caching; shift ;;
    --enable-expert-parallel) EXTRA_ARGS+=(--enable-expert-parallel); shift ;;
    --quantization) EXTRA_ARGS+=(--quantization "$2"); shift 2 ;;
    --trust-remote-code) EXTRA_ARGS+=(--trust-remote-code); shift ;;
    --kv-cache-dtype) EXTRA_ARGS+=(--kv-cache-dtype "$2"); shift 2 ;;
    --tokenizer-mode) EXTRA_ARGS+=(--tokenizer-mode "$2"); shift 2 ;;
    --additional-config) EXTRA_ARGS+=(--additional-config "$2"); shift 2 ;;
    --mtp) EXTRA_ARGS+=(--mtp); shift ;;
    --mtp-tokens) EXTRA_ARGS+=(--mtp-tokens "$2"); shift 2 ;;
    --max-model-len) EXTRA_ARGS+=(--max-model-len "$2"); shift 2 ;;
    --gpu-memory-utilization) EXTRA_ARGS+=(--gpu-memory-utilization "$2"); shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS=(--max-num-seqs "$2"); shift 2 ;;
    --cudagraph-mode) CUDAGRAPH_MODE=$2; shift 2 ;;
    --inductor-emulate-precision-casts) INDUCTOR_EMULATE_PRECISION_CASTS=1; shift ;;
    --tracks) TRACKS=${2//,/ }; shift 2 ;;
    --vllm-arg) VLLM_ARGS+=("$2"); shift 2 ;;
    --repeats) REPEATS=$2; shift 2 ;;
    --capture-size) CAPTURE_SIZE=$2; shift 2 ;;
    --qps) QPS_LIST=${2//,/ }; shift 2 ;;
    --skip-long) SKIP_LONG=1; shift ;;
    --load-retries) LOAD_RETRIES=$2; shift 2 ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -n $MODEL && -n $WORKSPACE && -n $ROOT && -n $SHAREGPT ]] || { usage >&2; exit 2; }
[[ $ROOT = /* && ! -e $ROOT ]] || { echo 'Require a new absolute result directory' >&2; exit 2; }
[[ -f $MODEL/config.json ]] || { echo "Missing model config: $MODEL/config.json" >&2; exit 2; }
[[ -f $WORKSPACE/env.sh ]] || { echo "Missing workspace environment: $WORKSPACE/env.sh" >&2; exit 2; }
[[ -f $SHAREGPT ]] || { echo "Missing ShareGPT dataset: $SHAREGPT" >&2; exit 2; }
[[ $TP =~ ^[1-9][0-9]*$ && $DP =~ ^[1-9][0-9]*$ && $REPEATS =~ ^[1-9][0-9]*$ && $TIMEOUT =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid TP, DP, repeats or timeout' >&2; exit 2; }
if (( ${#MAX_NUM_SEQS[@]} )); then
  [[ ${MAX_NUM_SEQS[1]} =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid max-num-seqs' >&2; exit 2; }
fi
# Build the capture-size ladder only when asked, so an unset --capture-size leaves
# vLLM's defaults untouched (Default then sends no --compilation-config at all).
if [[ -n $CAPTURE_SIZE ]]; then
  [[ $CAPTURE_SIZE =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid capture size' >&2; exit 2; }
  LADDER="1 2 4 8 16 24 32"
  for p in 64 128 256 512 1024 2048 4096; do
    (( p <= CAPTURE_SIZE )) || break
    LADDER="$LADDER $p"
  done
  [[ $CAPTURE_SIZE == 32 || " $LADDER " == *" $CAPTURE_SIZE "* ]] || { echo '--capture-size must be 32 or a power of two >= 64' >&2; exit 2; }
  CAPTURE_ARGS=(--max-cudagraph-capture-size "$CAPTURE_SIZE" --cudagraph-capture-sizes $LADDER)
fi
[[ $LOAD_RETRIES =~ ^[0-9]+$ ]] || { echo 'Invalid load retries' >&2; exit 2; }
for _track in $TRACKS; do
  [[ $_track == default || $_track == inductor ]] || { echo 'Invalid track in --tracks' >&2; exit 2; }
done
CUDAGRAPH_ARGS=()
[[ -n $CUDAGRAPH_MODE ]] && CUDAGRAPH_ARGS=(--cudagraph-mode "$CUDAGRAPH_MODE")
IFS=',' read -r -a CARDS <<< "$DEVICES"
[[ ${#CARDS[@]} -eq $((TP * DP)) ]] || { echo 'The number of devices must equal TP * DP' >&2; exit 2; }

SCRIPTS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$WORKSPACE/env.sh" || exit 2
PYTHON=${PY:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCHINDUCTOR_AUTOGRAD_CACHE=0
export VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-1} PYTHONUNBUFFERED=1
mkdir -p "$ROOT/performance"
CACHE_ROOT=${CACHE_ROOT:-$ROOT/cache}
SERVER_PID=
BASE_URL=
COMPARISONS=()

"$PYTHON" "$SCRIPTS/../common/runtime.py" snapshot --workspace "$WORKSPACE" --out "$ROOT/environment.json" \
  --setting "max_num_seqs=${MAX_NUM_SEQS[1]:-}" --setting "capture_size=${CAPTURE_SIZE:-}"

free_port() {
  "$PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'
}

wait_for_device_release() {
  local deadline=$((SECONDS + 300))
  while (( SECONDS < deadline )); do
    if "$PYTHON" "$SCRIPTS/../common/runtime.py" check-devices --devices "$DEVICES" \
        --ignore-processes >/dev/null 2>&1; then
      echo "DEVICES_RELEASED $DEVICES"
      return 0
    fi
    sleep 2
  done
  echo "Timed out waiting for NPU devices to be released: $DEVICES" >&2
  "$PYTHON" "$SCRIPTS/../common/runtime.py" check-devices --devices "$DEVICES" --ignore-processes
}

stop_server() {
  if [[ -n $SERVER_PID ]]; then
    kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=
    wait_for_device_release
  fi
}
trap 'exit 130' INT TERM
trap stop_server EXIT

start_server() {
  local track=$1 round=$2 port
  local track_args=()
  if [[ $track == inductor && $INDUCTOR_EMULATE_PRECISION_CASTS -eq 1 ]]; then
    track_args=(--inductor-emulate-precision-casts)
  fi
  port=$(free_port)
  BASE_URL=http://127.0.0.1:$port
  local prefix=$ROOT/performance/$track.repeat$round
  "$PYTHON" "$SCRIPTS/../common/runtime.py" exec --workspace "$WORKSPACE" \
    --cache-dir "$CACHE_ROOT/$track" \
    --out "$prefix.runtime.json" --timeout "$TIMEOUT" -- \
    "$PYTHON" "$SCRIPTS/server.py" run --model "$MODEL" --track "$track" \
    --port "$port" --tp "$TP" --dp "$DP" $PREFIX_CACHING "${CAPTURE_ARGS[@]+"${CAPTURE_ARGS[@]}"}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}" \
    "${MAX_NUM_SEQS[@]+"${MAX_NUM_SEQS[@]}"}" "${CUDAGRAPH_ARGS[@]+"${CUDAGRAPH_ARGS[@]}"}" "${track_args[@]+"${track_args[@]}"}" \
    --metadata "$prefix.server.json" -- --seed 0 "${VLLM_ARGS[@]+"${VLLM_ARGS[@]}"}" > "$prefix.server.log" 2>&1 &
  SERVER_PID=$!
  "$PYTHON" "$SCRIPTS/server.py" wait --base-url "$BASE_URL" --server-pid "$SERVER_PID" --timeout "$TIMEOUT"
  "$PYTHON" "$SCRIPTS/../common/runtime.py" kv-cache --log "$prefix.server.log" \
    --environment "$ROOT/environment.json" --label "serving/$track/repeat$round"
}

# Run one load; a load whose requests fail or come back incomplete is re-run on the
# same server up to LOAD_RETRIES more times. Failed results are kept beside the final
# one as <name>.failed_attempt<k>.json. Returns non-zero only when every attempt fails.
run_load() {
  local out=$1 attempt rc
  shift
  for ((attempt = 0; attempt <= LOAD_RETRIES; attempt++)); do
    if [[ -e $out ]]; then
      mv "$out" "${out%.json}.failed_attempt${attempt}.json"
    fi
    rc=0
    "$PYTHON" "$SCRIPTS/serving_performance.py" run --model "$MODEL" --base-url "$BASE_URL" --out "$out" "$@" || rc=$?
    if [[ $rc == 0 ]]; then
      (( attempt > 0 )) && echo "LOAD_RETRIED out=$out attempts=$((attempt + 1))"
      return 0
    fi
    if (( attempt < LOAD_RETRIES )); then
      echo "LOAD_RETRY out=$out rc=$rc next_attempt=$((attempt + 2))" >&2
      sleep 5
    fi
  done
  echo "LOAD_FAILED out=$out attempts=$((LOAD_RETRIES + 1)) rc=$rc" >&2
  return 1
}

run_loads() {
  local track=$1 round=$2 qps input_len
  [[ $QPS_LIST == none ]] || for qps in $QPS_LIST; do
    run_load "$ROOT/performance/$track/sharegpt_qps_${qps}_repeat${round}.json" \
      --dataset-name sharegpt --dataset-path "$SHAREGPT" \
      --request-rate "$qps"
  done
  if [[ " $QPS_LIST " == *" inf "* ]]; then
    run_load "$ROOT/performance/$track/sharegpt_qps_inf_1000_repeat${round}.json" \
      --dataset-name sharegpt --dataset-path "$SHAREGPT" \
      --request-rate inf --num-prompts 1000
  fi
  [[ $SKIP_LONG == 1 ]] || for input_len in 8192 32768; do
    extra=()
    if [[ $input_len == 32768 ]]; then
      extra=(--num-prompts 16)
    fi
    run_load "$ROOT/performance/$track/random_${input_len}_1024_repeat${round}.json" \
      --dataset-name random --random-input-len "$input_len" \
      --request-rate inf "${extra[@]+"${extra[@]}"}"
  done
}

compare_loads() {
  local round=$1 qps input_len output
  [[ $QPS_LIST == none ]] || for qps in $QPS_LIST; do
    output=$ROOT/performance/compare/sharegpt_qps_${qps}_repeat${round}.json
    if [[ ! -f $ROOT/performance/default/sharegpt_qps_${qps}_repeat${round}.json ||
          ! -f $ROOT/performance/inductor/sharegpt_qps_${qps}_repeat${round}.json ]]; then
      echo "COMPARE_SKIPPED load=sharegpt_qps_${qps} round=$round reason=single_track"
      continue
    fi
    "$PYTHON" "$SCRIPTS/serving_performance.py" compare \
      --reference "$ROOT/performance/default/sharegpt_qps_${qps}_repeat${round}.json" \
      --candidate "$ROOT/performance/inductor/sharegpt_qps_${qps}_repeat${round}.json" \
      --out "$output"
    COMPARISONS+=("$output")
  done
  if [[ " $QPS_LIST " == *" inf "* ]]; then
    output=$ROOT/performance/compare/sharegpt_qps_inf_1000_repeat${round}.json
    if [[ ! -f $ROOT/performance/default/sharegpt_qps_inf_1000_repeat${round}.json ||
          ! -f $ROOT/performance/inductor/sharegpt_qps_inf_1000_repeat${round}.json ]]; then
      echo "COMPARE_SKIPPED load=sharegpt_qps_inf_1000 round=$round reason=single_track"
    else
      "$PYTHON" "$SCRIPTS/serving_performance.py" compare \
        --reference "$ROOT/performance/default/sharegpt_qps_inf_1000_repeat${round}.json" \
        --candidate "$ROOT/performance/inductor/sharegpt_qps_inf_1000_repeat${round}.json" \
        --out "$output"
      COMPARISONS+=("$output")
    fi
  fi
  [[ $SKIP_LONG == 1 ]] || for input_len in 8192 32768; do
    output=$ROOT/performance/compare/random_${input_len}_1024_repeat${round}.json
    if [[ ! -f $ROOT/performance/default/random_${input_len}_1024_repeat${round}.json ||
          ! -f $ROOT/performance/inductor/random_${input_len}_1024_repeat${round}.json ]]; then
      echo "COMPARE_SKIPPED load=random_${input_len}_1024 round=$round reason=single_track"
      continue
    fi
    "$PYTHON" "$SCRIPTS/serving_performance.py" compare \
      --reference "$ROOT/performance/default/random_${input_len}_1024_repeat${round}.json" \
      --candidate "$ROOT/performance/inductor/random_${input_len}_1024_repeat${round}.json" \
      --out "$output"
    COMPARISONS+=("$output")
  done
}

for ((round=1; round<=REPEATS; round++)); do
  for track in $TRACKS; do
    echo "SERVING_PERFORMANCE_START model=$MODEL round=$round track=$track devices=$DEVICES"
    start_server "$track" "$round"
    run_loads "$track" "$round"
    stop_server
    if [[ $track == inductor ]]; then
      evidence=$ROOT/performance/inductor.repeat$round.evidence.json
      "$PYTHON" "$SCRIPTS/../common/runtime.py" evidence \
        --run-config "$ROOT/performance/inductor.repeat$round.server.json" \
        --log "$ROOT/performance/inductor.repeat$round.server.log" \
        --cache-dir "$CACHE_ROOT/inductor" --out "$evidence"
      COMPARISONS+=("$evidence")
    fi
  done
  compare_loads "$round"
done
if (( ${#COMPARISONS[@]} )); then
  "$PYTHON" "$SCRIPTS/../report/report.py" "${COMPARISONS[@]+"${COMPARISONS[@]}"}" --out "$ROOT/performance/SUMMARY.md"
  cat "$ROOT/performance/SUMMARY.md"
else
  echo "SUMMARY_SKIPPED no comparisons (single-track run)"
fi
