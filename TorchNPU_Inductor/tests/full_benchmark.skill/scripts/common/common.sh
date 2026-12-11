#!/usr/bin/env bash
# Every knob below can be overridden from the environment, e.g.
#   BATCH=... ROUNDS=2 MAX_CARDS=8 CAPTURE= bash ./run_all.sh
#   The DeepSeek stage is off by default; DEEPSEEK=1 after PHASE=serving_performance runs it.
V=${V:-/home/z00896543/validation/214build_20261120_1546}
WS=${WS:-$V/inductor-meta-worktree}
COMMON_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SCRIPTS=${SCRIPTS:-$(cd -- "$COMMON_DIR/.." && pwd)}
# results/<batch>; must be a new directory
BATCH=${BATCH:-$V/results/perf_YYYYMMDD_NN}
SHAREGPT=${SHAREGPT:-$V/datasets/ShareGPT_V3_unfiltered_cleaned_split.json}
# Capture cap for the serving phase; run_serving_performance.sh expands it into a size ladder.
# CAPTURE= (empty) leaves the choice to vLLM. The offline phase keeps vLLM's own choice.
CAPTURE=${CAPTURE-1024}
ROUNDS=${ROUNDS:-2}
MAX_CARDS=${MAX_CARDS:-4}
DEVICE_SETTLE=${DEVICE_SETTLE:-20}
DEVICE_WAIT=${DEVICE_WAIT:-1800}
PRECISION_REPEATS=${PRECISION_REPEATS:-${CORRECTNESS_REPEATS:-1}}
CORRECTNESS_REPEATS=${CORRECTNESS_REPEATS:-$PRECISION_REPEATS}
AISBENCH_HOME=${AISBENCH_HOME:-}
MMLU=${MMLU:-}
GSM8K=${GSM8K:-}
TASKS=${TASKS:-mmlu,gsm8k}
TASK_NUM_PROMPTS=${TASK_NUM_PROMPTS:-200}
FIXED_DATA_ROOT=${FIXED_DATA_ROOT:-$SCRIPTS/task_accuracy/data/fixed200}
# Scheduler candidate cards in preference order. Override this on a shared machine
# when some devices are reserved by another user; use the IDs visible in npu-smi.
CARD_ORDER=${CARD_ORDER:-"7 6 5 4 3 2 1 0"}
[[ -f /usr/share/zoneinfo/Asia/Shanghai ]] && export TZ=Asia/Shanghai
source "$WS/env.sh"
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1
log() { echo "$(date -Is) $*"; }
