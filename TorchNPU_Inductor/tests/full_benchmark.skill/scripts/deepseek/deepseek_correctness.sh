#!/usr/bin/env bash
# Per-token correctness for DeepSeek-V4.1-Flash-1017: eager reference vs inductor candidate.
#
# Requires the full_benchmark precision runner with the four passthrough options used below
# (--vllm-arg, --correctness-arg, --cudagraph-mode, --max-num-seqs). Older copies reject them.
#
# Two facts this wrapper encodes:
#   * FULL_DECODE_ONLY is mandatory. With the preset FULL_AND_PIECEWISE the engine dies in
#     warmup on this model ("No device metadata submission is in flight").
#   * precision.py posts raw text to /v1/completions, so the instruction-style prompts make
#     the model emit EOS as its first token and the harness aborts on empty output.
#     --ignore-eos forces a fixed 1024-token continuation; both tracks then compare the same
#     positions, but the text is a forced continuation rather than a natural answer.
#
# Caveat recorded from the 2026-11-29 run: eager is not reproducible by itself (2 repeats
# matched on 4 of 8 prompts, one prompt diverged at position 0), so token-identical is not a
# usable pass criterion without a deterministic reference. Read compare.json per prompt.
set -uo pipefail
ORCH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$ORCH/../common/common.sh"

DS_MODEL=${DS_MODEL:-/mnt/weight/DeepSeek-V4.1-Flash-1017}
DS_DEVICES=${DS_DEVICES:?set DS_DEVICES to the comma-separated cards this stage owns}
DS_CTX=${DS_CTX:-40960}
DS_SEQS=${DS_SEQS:-16}
DS_GUTIL=${DS_GUTIL:-0.95}
DS_REPEATS=${DS_REPEATS:-2}
DS_OUT=${DS_OUT:-$BATCH/DeepSeek-V4.1-Flash-1017_correctness}
PY=${PY:-python}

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

DS_N=$(awk -F, '{print NF}' <<< "$DS_DEVICES")
rm -rf "$DS_OUT"
log "CORRECTNESS_START devices=$DS_DEVICES out=$DS_OUT"
bash "$SCRIPTS/common/npu_run.sh" run -n "$DS_N" -d "$DS_DEVICES" -s 15 -w 1800 -t 0 -- \
  bash "$SCRIPTS/precision/run_precision.sh" \
  --model "$DS_MODEL" --workspace "$WS" --results "$DS_OUT" \
  --devices '{devices}' --tp 1 --dp "$DS_N" \
  --enable-expert-parallel \
  --quantization deepseek_v4_fp8 --tokenizer-mode deepseek_v41 --trust-remote-code \
  --max-model-len "$DS_CTX" --gpu-memory-utilization "$DS_GUTIL" \
  --cudagraph-mode FULL_DECODE_ONLY --max-num-seqs "$DS_SEQS" \
  --repeats "$DS_REPEATS" --timeout 14400 \
  --vllm-arg --engram-config --vllm-arg '{"cpu_offload":true,"dp_shared_memory":true}' \
  --vllm-arg --block-size --vllm-arg 128 \
  --vllm-arg --max-num-batched-tokens --vllm-arg 2048 \
  --vllm-arg --no-swa-bounded-replay \
  --correctness-arg --ignore-eos
rc=$?
log "CORRECTNESS_DONE rc=$rc compare=$DS_OUT/correctness/compare.json"
exit "$rc"
