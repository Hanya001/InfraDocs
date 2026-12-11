#!/usr/bin/env bash
# Master scheduler for one benchmark phase. It enforces the MAX_CARDS budget and
# records status/logs; npu_run.sh selects, holds and releases the devices.
set -uo pipefail
ORCH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$ORCH/common/common.sh"
PHASE=${PHASE:-serving_performance}
case $PHASE in
  performance|serving_performance) PHASE=serving_performance; RUNNER=run_serving_performance.sh ;;
  offline_performance|engine_performance) PHASE=engine_performance; RUNNER=run_engine_performance.sh ;;
  correctness|precision) PHASE=precision; RUNNER=run_precision.sh ;;
  accuracy|task_accuracy) PHASE=task_accuracy; RUNNER=run_task_accuracy.sh ;;
  *)
    echo "Invalid PHASE=$PHASE (expected serving_performance, engine_performance, precision or task_accuracy)" >&2
    exit 2
    ;;
esac
mkdir -p "$BATCH/logs" "$BATCH/status" "$BATCH/running"
exec 9> "$BATCH/.master.lock"
flock -n 9 || { echo "MASTER_ALREADY_RUNNING"; exit 1; }

if pgrep -f "$RUNNER.*$BATCH" >/dev/null; then
  echo "JOBS_STILL_RUNNING for $BATCH, refusing to start:" >&2
  pgrep -af "$RUNNER.*$BATCH" | cut -c1-200 >&2
  exit 1
fi
rm -rf "$BATCH"/running/*
cp "$ORCH/run_all.sh" "$ORCH/common/"*.sh "$ORCH/report/"*.py "$BATCH/" 2>/dev/null
(cd "$SCRIPTS" && find . -type f -print0 | sort -z | xargs -0 md5sum --) > "$BATCH/benchmark_scripts_md5.txt"

# Jobs come from JOBS_FILE (default: jobs.txt next to this script), one
# "name|model|tp|extra" per line; blank lines and #-comments are ignored.
JOBS_FILE=${JOBS_FILE:-$ORCH/jobs.txt}
# The batch keeps the list actually used, because validate_results.py reads BATCH/jobs.txt.
cp "$JOBS_FILE" "$BATCH/jobs.txt"
JOBS=()
while IFS= read -r line; do
  [[ -z $line || $line == \#* ]] && continue
  JOBS+=("$line")
done < "$JOBS_FILE"
(( ${#JOBS[@]} )) || { echo "no jobs in $JOBS_FILE" >&2; exit 2; }

CANDIDATES=$(echo "$CARD_ORDER" | tr -s ' ' ',')
declare -A RUNNING_TP=()
USED_TP=0

run_job() {
  local name=$1 model=$2 tp=$3 extra=$4 candidates=$5 rc
  local -a extra_args=() capture_args=() fixed_data_args=() emulate_args=()
  [[ -n $extra ]] && read -r -a extra_args <<< "$extra"
  [[ -n $CAPTURE ]] && capture_args=(--capture-size "$CAPTURE")
  [[ -n $FIXED_DATA_ROOT ]] && fixed_data_args=(--fixed-data-root "$FIXED_DATA_ROOT")
  [[ ${INDUCTOR_EMULATE_PRECISION_CASTS:-0} == 1 ]] && emulate_args=(--inductor-emulate-precision-casts)
  log "JOB_START phase=$PHASE name=$name model=$model tp=$tp candidates=$candidates"
  if [[ -n ${DRY_RUN:-} ]]; then
    sleep "$DRY_RUN"
    rc=0
  elif [[ $PHASE == serving_performance ]]; then
    # PIPESTATUS[0] preserves the benchmark runner's exit code through the live log pipeline.
    bash "$SCRIPTS/common/npu_run.sh" run -n "$tp" -d "$candidates" \
      -s "$DEVICE_SETTLE" -w "$DEVICE_WAIT" -t 0 -- \
      bash "$SCRIPTS/serving_performance/run_serving_performance.sh" --model "$model" --workspace "$WS" \
      --results "$BATCH/$name/perf" --sharegpt "$SHAREGPT" --devices '{devices}' --tp "$tp" \
      "${capture_args[@]+"${capture_args[@]}"}" --repeats "$ROUNDS" "${emulate_args[@]+"${emulate_args[@]}"}" "${extra_args[@]+"${extra_args[@]}"}" \
      2>&1 | sed -u "s|^|[$name] |" | tee -a "$BATCH/logs/serving_performance_$name.log"
    rc=${PIPESTATUS[0]}
  elif [[ $PHASE == engine_performance ]]; then
    bash "$SCRIPTS/common/npu_run.sh" run -n "$tp" -d "$candidates" \
      -s "$DEVICE_SETTLE" -w "$DEVICE_WAIT" -t 0 -- \
      bash "$SCRIPTS/engine_performance/run_engine_performance.sh" --model "$model" --workspace "$WS" \
      --results "$BATCH/$name/offline" --sharegpt "$SHAREGPT" --devices '{devices}' --tp "$tp" \
      --tests latency,throughput --repeats "$ROUNDS" "${emulate_args[@]+"${emulate_args[@]}"}" "${extra_args[@]+"${extra_args[@]}"}" \
      2>&1 | sed -u "s|^|[$name] |" | tee -a "$BATCH/logs/engine_performance_$name.log"
    rc=${PIPESTATUS[0]}
  elif [[ $PHASE == precision ]]; then
    bash "$SCRIPTS/common/npu_run.sh" run -n "$tp" -d "$candidates" \
      -s "$DEVICE_SETTLE" -w "$DEVICE_WAIT" -t 0 -- \
      bash "$SCRIPTS/precision/run_precision.sh" --model "$model" --workspace "$WS" \
      --results "$BATCH/$name/acc" --devices '{devices}' --tp "$tp" \
      --repeats "$PRECISION_REPEATS" "${extra_args[@]+"${extra_args[@]}"}" \
      2>&1 | sed -u "s|^|[$name] |" | tee -a "$BATCH/logs/precision_$name.log"
    rc=${PIPESTATUS[0]}
  else
    bash "$SCRIPTS/common/npu_run.sh" run -n "$tp" -d "$candidates" \
      -s "$DEVICE_SETTLE" -w "$DEVICE_WAIT" -t 0 -- \
      bash "$SCRIPTS/task_accuracy/run_task_accuracy.sh" --model "$model" --workspace "$WS" \
      --results "$BATCH/$name/task_accuracy" --devices '{devices}' --tp "$tp" \
      --aisbench-home "$AISBENCH_HOME" --mmlu "$MMLU" --gsm8k "$GSM8K" \
      --tasks "$TASKS" --num-prompts "$TASK_NUM_PROMPTS" "${fixed_data_args[@]+"${fixed_data_args[@]}"}" "${extra_args[@]+"${extra_args[@]}"}" \
      2>&1 | sed -u "s|^|[$name] |" | tee -a "$BATCH/logs/task_accuracy_$name.log"
    rc=${PIPESTATUS[0]}
  fi
  echo "$rc" > "$BATCH/status/${PHASE}_$name.status"
  rm -f "$BATCH/running/$name"
  log "JOB_END phase=$PHASE name=$name rc=$rc"
  return "$rc"
}

launch() {
  local name=$1 model=$2 tp=$3 extra=$4 candidates=$5
  echo "$tp" > "$BATCH/running/$name"
  ( run_job "$name" "$model" "$tp" "$extra" "$candidates" ) &
  RUNNING[$!]="$name"
  RUNNING_TP[$!]="$tp"
  USED_TP=$((USED_TP + tp))
}

declare -A RUNNING=()
pending=("${JOBS[@]+"${JOBS[@]}"}")
log "MASTER_START phase=$PHASE host=$(hostname) jobs=${#JOBS[@]} jobs_file=$JOBS_FILE max_cards=$MAX_CARDS candidates=$CANDIDATES capture=${CAPTURE:-default} rounds=$ROUNDS precision_repeats=$PRECISION_REPEATS"

while (( ${#pending[@]} || ${#RUNNING[@]} )); do
  for pid in "${!RUNNING[@]}"; do
    name=${RUNNING[$pid]}
    if [[ -f $BATCH/status/${PHASE}_$name.status ]] || ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null
      log "JOB_REAP phase=$PHASE name=$name rc=$(cat "$BATCH/status/${PHASE}_$name.status" 2>/dev/null || echo unknown)"
      tp=${RUNNING_TP[$pid]:-0}
      USED_TP=$((USED_TP - tp))
      unset "RUNNING[$pid]" "RUNNING_TP[$pid]"
    fi
  done
  launched=0
  if (( ${#pending[@]} )); then
    used=$USED_TP
    for ((i = 0; i < ${#pending[@]}; i++)); do
      IFS='|' read -r name model tp extra <<< "${pending[$i]}"
      (( used + tp > MAX_CARDS )) && continue
      pending=("${pending[@]:0:i}" "${pending[@]:i+1}")
      launch "$name" "$model" "$tp" "$extra" "$CANDIDATES"
      log "JOB_LAUNCH phase=$PHASE name=$name tp=$tp candidates=$CANDIDATES used=$((used + tp))/$MAX_CARDS pending=${#pending[@]} running=${#RUNNING[@]}"
      launched=1
      # npu_run decides a card is free by its process table, and a holder takes a few
      # seconds to show up there. Launching the next job right away makes every npu_run
      # see the same free card and fight over the same holder slot. Give the holder time.
      # It takes up to about 20 s from launch until the holder's row is confirmed in the
      # process table, so the gap has to be at least that long.
      sleep "${LAUNCH_STAGGER:-20}"
      break
    done
  fi
  (( launched )) || sleep 20
done

summary=""
for f in "$BATCH"/status/${PHASE}_*.status; do
  [[ -e $f ]] && summary+=" $(basename "$f" .status | sed "s/^${PHASE}_//")=$(cat "$f")"
done
log "PHASE_END phase=$PHASE$summary"

# The optional DeepSeek stage belongs to the serving performance phase only.
if [[ $PHASE == serving_performance && ${DEEPSEEK:-0} == 1 ]]; then
  bash "$ORCH/deepseek/deepseek.sh"
  log "MASTER_END deepseek_rc=$?"
elif [[ $PHASE == serving_performance ]]; then
  log "MASTER_END deepseek skipped (DEEPSEEK not 1)"
else
  log "MASTER_END deepseek skipped (PHASE=$PHASE)"
fi
