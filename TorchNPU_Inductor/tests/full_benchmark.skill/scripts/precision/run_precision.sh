#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_precision.sh --model PATH --workspace PATH --results PATH [options]

Options:
  --devices IDS   Comma-separated NPU IDs (default: 0)
  --tp N          Tensor parallel size per DP rank (default: 1)
  --dp N          Data parallel size; devices must equal TP * DP (default: 1)
  --cache-root PATH  Existing cache directory containing eager/ and inductor/
  --embedding     Generate and compare embeddings instead of text
  --enable-prefix-caching  Enable prefix caching instead of disabling it
  --enable-expert-parallel  Enable expert parallel
  --quantization NAME  Override quantization method
  --trust-remote-code  Allow checkpoint-provided model code
  --kv-cache-dtype TYPE  Override KV Cache dtype, for example int8
  --tokenizer-mode MODE  Override tokenizer mode
  --additional-config JSON  Pass vLLM additional configuration as a JSON object
  --mtp          Enable MTP speculative decoding
  --mtp-tokens N Number of speculative tokens (default: 1)
  --max-model-len N  Override maximum model context length
  --gpu-memory-utilization N  Override vLLM memory utilization fraction
  --repeats N     Generation repetitions for each track (default: 2)
  --timeout SEC   Timeout for each engine process (default: 7200)
  --vllm-arg VALUE  Pass VALUE straight through to the vLLM server; repeatable,
                    for model-specific flags such as --engram-config.
  --precision-arg VALUE  Pass VALUE straight through to precision.py;
                    repeatable, for sampling flags such as --ignore-eos.
                    --correctness-arg is kept as a compatibility alias.
  --cudagraph-mode MODE  Graph-capture mode for the compiled tracks (for example
                    FULL_DECODE_ONLY).  Unset keeps the vLLM preset default.
  --inductor-emulate-precision-casts
                    Preserve intermediate BF16/FP16 casts on the Inductor track only.
  --max-num-seqs N  Sequences per scheduler iteration, for the offline engine and the
                    server alike (default: 32; the prompts are few, and the smaller value
                    also shortens graph capture at startup)
  -h, --help      Show this help
EOF
}

MODEL=
WORKSPACE=
ROOT=
DEVICES=0
TP=1
DP=1
CACHE_ROOT=
OPERATION=generate
PREFIX_CACHING=--no-enable-prefix-caching
EXTRA_ARGS=()
REPEATS=2
TIMEOUT=7200
VLLM_ARGS=()
PRECISION_ARGS=()
CUDAGRAPH_MODE=
INDUCTOR_EMULATE_PRECISION_CASTS=0
MAX_NUM_SEQS=32
while [[ $# -gt 0 ]]; do
  case $1 in
    --model) MODEL=$2; shift 2 ;;
    --workspace) WORKSPACE=$2; shift 2 ;;
    --results) ROOT=$2; shift 2 ;;
    --devices) DEVICES=$2; shift 2 ;;
    --tp) TP=$2; shift 2 ;;
    --dp) DP=$2; shift 2 ;;
    --cache-root) CACHE_ROOT=$2; shift 2 ;;
    --embedding) OPERATION=embedding; shift ;;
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
    --repeats) REPEATS=$2; shift 2 ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    --vllm-arg) VLLM_ARGS+=("$2"); shift 2 ;;
    --precision-arg|--correctness-arg) PRECISION_ARGS+=("$2"); shift 2 ;;
    --cudagraph-mode) CUDAGRAPH_MODE=$2; shift 2 ;;
    --inductor-emulate-precision-casts) INDUCTOR_EMULATE_PRECISION_CASTS=1; shift ;;
    --max-num-seqs) MAX_NUM_SEQS=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ -n $MODEL && -n $WORKSPACE && -n $ROOT ]] || { usage >&2; exit 2; }
[[ $ROOT = /* && ! -e $ROOT ]] || { echo 'Require a new absolute result directory' >&2; exit 2; }
[[ -f $MODEL/config.json ]] || { echo "Missing model config: $MODEL/config.json" >&2; exit 2; }
[[ -f $WORKSPACE/env.sh ]] || { echo "Missing workspace environment: $WORKSPACE/env.sh" >&2; exit 2; }
[[ $TP =~ ^[1-9][0-9]*$ && $DP =~ ^[1-9][0-9]*$ && $REPEATS =~ ^[1-9][0-9]*$ && $TIMEOUT =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid TP, DP, repeats or timeout' >&2; exit 2; }
[[ $DP -eq 1 || $OPERATION != embedding ]] || { echo '--embedding requires DP=1' >&2; exit 2; }
IFS=',' read -r -a CARDS <<< "$DEVICES"
[[ ${#CARDS[@]} -eq $((TP * DP)) ]] || { echo 'The number of devices must equal TP * DP' >&2; exit 2; }

SCRIPTS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$WORKSPACE/env.sh" || exit 2
PYTHON=${PY:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCHINDUCTOR_AUTOGRAD_CACHE=0
export VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-1} PYTHONUNBUFFERED=1
mkdir -p "$ROOT/correctness"
CACHE_ROOT=${CACHE_ROOT:-$ROOT/cache}
SERVER_PID=
BASE_URL=

"$PYTHON" "$SCRIPTS/../common/runtime.py" snapshot --workspace "$WORKSPACE" --out "$ROOT/environment.json" \
  --setting "max_num_seqs=$MAX_NUM_SEQS"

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
  local track=$1 port
  port=$(free_port)
  BASE_URL=http://127.0.0.1:$port
  local prefix=$ROOT/correctness/$track
  "$PYTHON" "$SCRIPTS/../common/runtime.py" exec --workspace "$WORKSPACE" \
    --cache-dir "$CACHE_ROOT/$track" \
    --out "$prefix.runtime.json" --timeout "$TIMEOUT" -- \
    "$PYTHON" "$SCRIPTS/../serving_performance/server.py" run --model "$MODEL" --track "$track" \
    --port "$port" --tp "$TP" --dp "$DP" --max-model-len 8192 "$PREFIX_CACHING" "${SERVER_EXTRA[@]+"${SERVER_EXTRA[@]}"}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}" \
    --metadata "$prefix.server.json" -- --seed 0 "${VLLM_ARGS[@]+"${VLLM_ARGS[@]}"}" > "$prefix.server.log" 2>&1 &
  SERVER_PID=$!
  "$PYTHON" "$SCRIPTS/../serving_performance/server.py" wait --base-url "$BASE_URL" --server-pid "$SERVER_PID" --timeout "$TIMEOUT"
}

for track in eager inductor; do
  # --cudagraph-mode is only meaningful for the compiled tracks.
  SERVER_EXTRA=()
  [[ -n $MAX_NUM_SEQS ]] && SERVER_EXTRA+=(--max-num-seqs "$MAX_NUM_SEQS")
  if [[ -n $CUDAGRAPH_MODE && $track != eager ]]; then
    SERVER_EXTRA+=(--cudagraph-mode "$CUDAGRAPH_MODE")
  fi
  if [[ $track == inductor && $INDUCTOR_EMULATE_PRECISION_CASTS -eq 1 ]]; then
    SERVER_EXTRA+=(--inductor-emulate-precision-casts)
  fi
  echo "PRECISION_START model=$MODEL track=$track devices=$DEVICES"
  if [[ $DP -eq 1 ]]; then
    "$PYTHON" "$SCRIPTS/../common/runtime.py" exec --workspace "$WORKSPACE" \
      --cache-dir "$CACHE_ROOT/$track" \
      --out "$ROOT/correctness/$track.runtime.json" --timeout "$TIMEOUT" -- \
      "$PYTHON" "$SCRIPTS/precision.py" "$OPERATION" --model "$MODEL" --track "$track" \
      --tp "$TP" --dp "$DP" --repeats "$REPEATS" --out "$ROOT/correctness/$track" "$PREFIX_CACHING" "${SERVER_EXTRA[@]+"${SERVER_EXTRA[@]}"}" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}" "${PRECISION_ARGS[@]+"${PRECISION_ARGS[@]}"}" \
      2>&1 | tee "$ROOT/correctness/$track.generation.log"
    continue
  fi
  start_server "$track"
  "$PYTHON" "$SCRIPTS/precision.py" generate --model "$MODEL" --track "$track" \
    --tp "$TP" --dp "$DP" --repeats "$REPEATS" --out "$ROOT/correctness/$track" \
    --base-url "$BASE_URL" --server-metadata "$ROOT/correctness/$track.server.json" \
    --request-timeout "$TIMEOUT" "${PRECISION_ARGS[@]+"${PRECISION_ARGS[@]}"}"
  stop_server
done

# Single-card runs use the offline engine, so the inductor log is the generation output
# saved by tee; with DP>1 it is the server log.
if [[ $DP -gt 1 ]]; then
  EVIDENCE_LOG=$ROOT/correctness/inductor.server.log
else
  EVIDENCE_LOG=$ROOT/correctness/inductor.generation.log
fi
"$PYTHON" "$SCRIPTS/../common/runtime.py" evidence \
  --run-config "$ROOT/correctness/inductor/run_config.json" \
  --log "$EVIDENCE_LOG" \
  --cache-dir "$CACHE_ROOT/inductor" --out "$ROOT/correctness/inductor_evidence.json"

TYPE=generation
FILE=acc_track.jsonl
if [[ $OPERATION == embedding ]]; then
  TYPE=embedding
  FILE=embeddings.json
fi
"$PYTHON" "$SCRIPTS/precision.py" compare --type "$TYPE" \
  --reference "$ROOT/correctness/eager/$FILE" \
  --candidate "$ROOT/correctness/inductor/$FILE" \
  --reference-label eager --candidate-label inductor \
  --out "$ROOT/correctness/compare.json"
"$PYTHON" "$SCRIPTS/../report/report.py" "$ROOT/correctness/compare.json" \
  "$ROOT/correctness/inductor_evidence.json" --out "$ROOT/correctness/SUMMARY.md"
cat "$ROOT/correctness/SUMMARY.md"
