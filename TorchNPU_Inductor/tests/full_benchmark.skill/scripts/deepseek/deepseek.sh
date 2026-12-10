#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1017 stage.
#
# Validated shape (2026-11-29, CANN 9.3.0-beta.1 + vllm-ascend 0e82ba34):
#   four cards, DP4/TP1/EP4, capture 32 with FULL_DECODE_ONLY, ctx 40960,
#   max-num-seqs 16, max-num-batched-tokens 2048, gpu-util 0.95.
#   - capture 1024 does not fit on four cards: the HCCL window needs ~8 GB while
#     weights take 73.6 GiB and ~17 GiB sits outside PyTorch (total 91.75 GiB/card).
#   - the preset FULL_AND_PIECEWISE crashes this model in warmup
#     ("No device metadata submission is in flight"), so decode-only is mandatory.
#   - VLLM_USE_BREAKABLE_CUDAGRAPH must be 0, otherwise vLLM injects breakable
#     cudagraph for DeepseekV41ForCausalLM and the inductor track silently runs unpatched.
#
# The 8-card DP8/EP8 shape is kept behind DS_CARDS=8 but has never completed in this
# environment (CANN 9.2 blocked on MoeDistributeDispatchV3 tiling); treat it as unproven.
#
# Optional extra stage after the perf run:
#   DS_CORRECTNESS=1  per-token eager-vs-inductor comparison (scripts/deepseek/deepseek_correctness.sh)
# Kernel-level profiling is a separate tool: scripts/deepseek/deepseek_profile.sh, not part of this stage.
set -uo pipefail
ORCH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$ORCH/../common/common.sh"

DS_MODEL=${DS_MODEL:-/mnt/weight/DeepSeek-V4.1-Flash-1017}
DS_CARDS=${DS_CARDS:-4}
DS_CTX=${DS_CTX:-40960}
DS_CAPTURE=${DS_CAPTURE:-32}
DS_SEQS=${DS_SEQS:-16}
DS_BATCHED=${DS_BATCHED:-2048}
DS_GUTIL=${DS_GUTIL:-0.95}
DS_QPS=${DS_QPS:-4,16,inf}
DS_CORRECTNESS=${DS_CORRECTNESS:-0}
DS_NAME=${DS_NAME:-DeepSeek-V4.1-Flash-1017}
PY=${PY:-python}

if [[ -n ${DRY_RUN:-} ]]; then log "DRY_RUN deepseek stage skipped"; exit 0; fi
mkdir -p "$BATCH/logs" "$BATCH/status"

export HCCL_OP_EXPANSION_MODE=CCU_SCHED HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1600}
export HCCL_CONNECT_TIMEOUT=1200 HCCL_EXEC_TIMEOUT=2040
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 OMP_PROC_BIND=false OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_BREAKABLE_CUDAGRAPH=0

log "DEEPSEEK_STAGE_START cards=$DS_CARDS capture=$DS_CAPTURE mode=FULL_DECODE_ONLY ctx=$DS_CTX seqs=$DS_SEQS"

# --- card selection: idle cards scanned 7 -> 0, no pre-assignment -----------------
idle_cards() {
  local n=$1 want=$2 card out=()
  for card in 7 6 5 4 3 2 1 0; do
    (( ${#out[@]} >= want )) && break
    if "$PY" "$SCRIPTS/common/runtime.py" check-devices --devices "$card" >/dev/null 2>&1; then out+=("$card"); fi
  done
  (( ${#out[@]} == want )) && { IFS=,; echo "${out[*]}"; }
}

DS_DEVICES=
for _ in $(seq 1 30); do
  DS_DEVICES=$(idle_cards 0 "$DS_CARDS")
  [[ -n $DS_DEVICES ]] && break
  sleep 20
done
if [[ -z $DS_DEVICES ]]; then
  log "DEEPSEEK_DEFERRED reason=not_enough_idle_cards want=$DS_CARDS"
  echo 75 > "$BATCH/status/deepseek.status"
  exit 75
fi
DS_DP=$DS_CARDS
log "DEEPSEEK_DEVICES devices=$DS_DEVICES dp=$DS_DP"

# --- Inductor track needs two torch fixes; without them run the default track only ------
# See patch_dsv41_inductor.py for what each edit fixes. The default track is unaffected.
DS_TRACKS="default inductor"
if ! "$PY" "$ORCH/patch_dsv41_inductor.py" --check >/dev/null 2>&1; then
  DS_TRACKS="default"
  log "DEEPSEEK_WARN torch patches missing; running the default track only"
  log "DEEPSEEK_WARN to compare tracks: $PY $ORCH/patch_dsv41_inductor.py --apply"
fi

# --- Engram host table needs a large /dev/shm -----------------------------------
shm_before=$(df -B1 --output=size /dev/shm | tail -1 | tr -d ' ')
if mount -o remount,size=512G /dev/shm 2>"$BATCH/logs/deepseek_shm.err"; then
  log "SHM_REMOUNTED before=${shm_before}B now=$(df -h /dev/shm | tail -1 | awk '{print $2}')"
else
  log "SHM_REMOUNT_FAILED $(cat "$BATCH/logs/deepseek_shm.err")"
  echo 76 > "$BATCH/status/deepseek.status"
  exit 76
fi
# tmpfs cannot shrink below its current usage; page release after a killed worker can
# lag, so only remount when the usage is really back to zero and report otherwise.
restore_shm() {
  local used
  used=$(df -B1 --output=used /dev/shm | tail -1 | tr -d ' ')
  if (( used > 0 )); then
    log "SHM_RESTORE_SKIPPED target=${shm_before}B used=${used}B"
    return 0
  fi
  mount -o remount,size="$shm_before" /dev/shm && log "SHM_RESTORED" || log "SHM_RESTORE_FAILED"
}
trap restore_shm EXIT

perf_loads() { ls "$BATCH/$DS_NAME"/perf/performance/default/*_repeat1.json 2>/dev/null | wc -l; }

log "DEEPSEEK_PERF_START"
bash "$SCRIPTS/common/npu_run.sh" run -n "$DS_CARDS" -d "$DS_DEVICES" -s 15 -w 1800 -t 0 -- \
  bash "$SCRIPTS/serving_performance/run_serving_performance.sh" --model "$DS_MODEL" --workspace "$WS" \
  --results "$BATCH/$DS_NAME/perf" --sharegpt "$SHAREGPT" \
  --devices '{devices}' --tp 1 --dp "$DS_DP" --enable-expert-parallel \
  --quantization deepseek_v4_fp8 --tokenizer-mode deepseek_v41 --trust-remote-code \
  --capture-size "$DS_CAPTURE" --cudagraph-mode FULL_DECODE_ONLY \
  --repeats 1 --timeout 14400 --qps "$DS_QPS" --load-retries 2 \
  --tracks "$DS_TRACKS" \
  --max-model-len "$DS_CTX" --max-num-seqs "$DS_SEQS" \
  --gpu-memory-utilization "$DS_GUTIL" \
  --vllm-arg --block-size --vllm-arg 128 \
  --vllm-arg --max-num-batched-tokens --vllm-arg "$DS_BATCHED" \
  --vllm-arg --engram-config --vllm-arg '{"cpu_offload":true,"dp_shared_memory":true}' \
  --vllm-arg --no-swa-bounded-replay \
  > "$BATCH/logs/perf_$DS_NAME.log" 2>&1
perf_rc=$?
echo "$perf_rc" > "$BATCH/status/perf_$DS_NAME.status"
log "DEEPSEEK_PERF_END rc=$perf_rc default_loads=$(perf_loads)/5"

rc=$perf_rc
if (( DS_CORRECTNESS )); then
  log "DEEPSEEK_CORRECTNESS_START"
  DS_DEVICES=$DS_DEVICES DS_CTX=$DS_CTX DS_SEQS=$DS_SEQS DS_GUTIL=$DS_GUTIL \
    bash "$ORCH/deepseek_correctness.sh" > "$BATCH/logs/correctness_$DS_NAME.log" 2>&1
  crc=$?
  log "DEEPSEEK_CORRECTNESS_END rc=$crc"
  (( crc != 0 && rc == 0 )) && rc=$crc
fi

echo "$rc" > "$BATCH/status/deepseek.status"
log "DEEPSEEK_STAGE_END rc=$rc"
exit "$rc"
