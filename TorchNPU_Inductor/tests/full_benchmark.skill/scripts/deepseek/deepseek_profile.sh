#!/usr/bin/env bash
# Standalone kernel-level profiling for DeepSeek-V4.1-Flash-1017: default vs inductor.
#
# This is NOT part of the benchmark batch (run_all.sh / deepseek.sh do not call it).
# Run it on its own when the question is "where does the time go":
#     bash scripts/deepseek/deepseek_profile.sh            # picks four idle cards itself
#     DS_DEVICES=2,3,6,7 bash scripts/deepseek/deepseek_profile.sh
#
# /start_profile is only registered when the server is started with --profiler-config
# (vllm/entrypoints/serve/profile/api_router.py:60); without it the endpoint answers 404.
# Traces land as Ascend native *_ascend_pt directories, so they are exported with msprof
# into SQLite before scripts/analyze_profile.py aggregates them by kernel.
#
# Read the numbers as per-call kernel durations, not wall time: the profiler slows the host
# down and every DP rank then waits on its peers, which shows up as huge NOTIFY_WAIT_SQE
# entries. In the 2026-11-29 run the device kernels were only ~0.3 s out of an 8 s window.
set -uo pipefail
ORCH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$ORCH/../common/common.sh"

DS_MODEL=${DS_MODEL:-/mnt/weight/DeepSeek-V4.1-Flash-1017}
DS_CARDS=${DS_CARDS:-4}
DS_CTX=${DS_CTX:-40960}
DS_SEQS=${DS_SEQS:-16}
DS_GUTIL=${DS_GUTIL:-0.95}
DS_REQUESTS=${DS_REQUESTS:-16}
DS_CONCURRENCY=${DS_CONCURRENCY:-8}
DS_TOKENS=${DS_TOKENS:-32}
DS_OUT=${DS_OUT:-$V/results/deepseek_profile_$(date +%Y%m%d_%H%M%S)}
PY=${PY:-python}
MSPROF=${MSPROF:-/usr/local/Ascend/cann-9.3.0-beta.1/bin/msprof}

# --- cards: DS_DEVICES wins, otherwise scan 7 -> 0 for DS_CARDS idle ones ---------------
if [[ -z ${DS_DEVICES:-} ]]; then
  picked=()
  for card in 7 6 5 4 3 2 1 0; do
    (( ${#picked[@]} >= DS_CARDS )) && break
    "$PY" "$SCRIPTS/common/runtime.py" check-devices --devices "$card" >/dev/null 2>&1 && picked+=("$card")
  done
  (( ${#picked[@]} == DS_CARDS )) || { log "PROFILE_ABORT not_enough_idle_cards want=$DS_CARDS"; exit 75; }
  DS_DEVICES=$(IFS=,; echo "${picked[*]}")
fi
DS_DP=$(awk -F, '{print NF}' <<< "$DS_DEVICES")

shm_before=$(df -h --output=size /dev/shm | tail -1 | tr -d ' ')
if [[ $(df -h /dev/shm | tail -1 | awk '{print $2}') != 512G ]]; then
  mount -o remount,size=512G /dev/shm || { log "SHM_REMOUNT_FAILED"; exit 76; }
fi
restore() {
  local used
  used=$(df -B1 --output=used /dev/shm | tail -1 | tr -d ' ')
  if (( used > 0 )); then log "SHM_RESTORE_SKIPPED used=${used}B"; return 0; fi
  mount -o remount,size="$shm_before" /dev/shm && log "SHM_RESTORED size=$shm_before"
}
trap restore EXIT

export HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1600}
export HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=2040
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 OMP_PROC_BIND=false OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1

mkdir -p "$DS_OUT"
current_pid=
stop_server() {
  [[ -n ${current_pid:-} ]] || return 0
  kill -TERM "$current_pid" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$current_pid" 2>/dev/null || break; sleep 2; done
  kill -KILL "$current_pid" 2>/dev/null || true
  current_pid=
  for _ in $(seq 1 60); do
    "$PY" "$SCRIPTS/common/runtime.py" check-devices --devices "$DS_DEVICES" >/dev/null 2>&1 && return 0
    sleep 3
  done
}
trap 'stop_server; restore' EXIT

log "PROFILE_START devices=$DS_DEVICES dp=$DS_DP out=$DS_OUT"
for track in default inductor; do
  port=$("$PY" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')
  trace_dir="$DS_OUT/$track/trace"
  mkdir -p "$trace_dir"
  prof_cfg=$(printf '{"profiler":"torch","torch_profiler_dir":"%s","torch_profiler_activities":["CPU","PrivateUse1"]}' "$trace_dir")
  log "TRACK_START track=$track port=$port profiler_dir=$trace_dir"
  "$PY" "$SCRIPTS/serving_performance/server.py" run \
    --model "$DS_MODEL" --track "$track" --port "$port" --tp 1 --dp "$DS_DP" \
    --max-model-len "$DS_CTX" --max-num-seqs "$DS_SEQS" --gpu-memory-utilization "$DS_GUTIL" \
    --cudagraph-mode FULL_DECODE_ONLY --quantization deepseek_v4_fp8 \
    --tokenizer-mode deepseek_v41 --trust-remote-code --enable-expert-parallel \
    --no-enable-prefix-caching --metadata "$DS_OUT/$track/server.json" \
    -- --seed 0 --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
       --block-size 128 --max-num-batched-tokens 2048 --no-swa-bounded-replay \
       --profiler-config "$prof_cfg" \
    > "$DS_OUT/$track/server.log" 2>&1 &
  current_pid=$!
  if ! "$PY" "$SCRIPTS/serving_performance/server.py" wait --base-url "http://127.0.0.1:$port" --server-pid "$current_pid" --timeout 2400; then
    log "TRACK_SERVER_FAILED track=$track"
    tail -20 "$DS_OUT/$track/server.log"
    stop_server
    continue
  fi
  "$PY" "$ORCH/profile_driver.py" --base-url "http://127.0.0.1:$port" --model-name "$DS_MODEL" \
    --requests "$DS_REQUESTS" --concurrency "$DS_CONCURRENCY" --max-tokens "$DS_TOKENS" \
    --out "$DS_OUT/$track/timings.json" 2>&1 | tee "$DS_OUT/$track/driver.log"
  log "TRACK_END track=$track"
  stop_server
done

log "EXPORT_START"
for track in default inductor; do
  rank=$(find "$DS_OUT/$track/trace" -maxdepth 1 -type d -name 'dp0*_ascend_pt' | head -1)
  [[ -n $rank ]] || { log "EXPORT_SKIP track=$track reason=no_trace"; continue; }
  mkdir -p "$DS_OUT/export/$track"
  cp -r "$rank"/PROF_* "$DS_OUT/export/$track"/
  "$MSPROF" --export=on --output="$DS_OUT/export/$track" >"$DS_OUT/export/$track/msprof.log" 2>&1 \
    && log "EXPORTED track=$track" || log "EXPORT_FAILED track=$track"
done

if [[ -d $DS_OUT/export/default && -d $DS_OUT/export/inductor ]]; then
  "$PY" "$ORCH/analyze_profile.py" --default "$DS_OUT/export/default" \
    --inductor "$DS_OUT/export/inductor" | tee "$DS_OUT/analysis.txt"
fi
log "PROFILE_DONE out=$DS_OUT"
