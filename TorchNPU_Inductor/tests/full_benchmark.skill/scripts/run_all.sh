#!/usr/bin/env bash
# Master scheduler for one benchmark phase.  It only enforces the MAX_CARDS
# budget and records status/logs; npu_run.sh wraps each runner, picks the cards
# from CARD_ORDER, waits for them, holds them, and releases them.
set -uo pipefail
ORCH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$ORCH/common.sh"
PHASE=${PHASE:-performance}
[[ $PHASE == performance || $PHASE == correctness || $PHASE == offline_performance ]] || {
  echo "Invalid PHASE=$PHASE (expected performance, correctness or offline_performance)" >&2
  exit 2
}
if [[ $PHASE == performance ]]; then
  RUNNER=run_performance.sh
elif [[ $PHASE == offline_performance ]]; then
  RUNNER=run_offline_performance.sh
else
  RUNNER=run_correctness.sh
fi
mkdir -p "$BATCH/logs" "$BATCH/status" "$BATCH/running"
exec 9> "$BATCH/.master.lock"
flock -n 9 || { echo "MASTER_ALREADY_RUNNING"; exit 1; }

if pgrep -f "$RUNNER.*$BATCH" >/dev/null; then
  echo "JOBS_STILL_RUNNING for $BATCH, refusing to start:" >&2
  pgrep -af "$RUNNER.*$BATCH" | cut -c1-200 >&2
  exit 1
fi
rm -rf "$BATCH"/running/*
cp "$ORCH"/*.sh "$ORCH/jobs.txt" "$ORCH/summarize.py" \
  "$ORCH/make_report_tables.py" "$ORCH/validate_results.py" "$BATCH/" 2>/dev/null
(cd "$SCRIPTS" && md5sum -- * .gitattributes .gitignore) > "$BATCH/benchmark_scripts_md5.txt"

# Jobs come from JOBS_FILE (default: jobs.txt next to this script), one
# "name|model|tp|extra" per line; blank lines and #-comments are ignored.
JOBS_FILE=${JOBS_FILE:-$ORCH/jobs.txt}
JOBS=()
while IFS= read -r line; do
  [[ -z $line || $line == \#* ]] && continue
  JOBS+=("$line")
done < "$JOBS_FILE"
(( ${#JOBS[@]} )) || { echo "no jobs in $JOBS_FILE" >&2; exit 2; }

# The scheduler tracks only how many cards the running jobs ask for.  It does not
# pick or check cards; it gives CARD_ORDER to npu_run.sh, which picks from whatever
# is actually free and then runs the runner.
CANDIDATES=$(echo "$CARD_ORDER" | tr -s ' ' ',')
declare -A RUNNING_TP=()
USED_TP=0

run_job() {
  local name=$1 model=$2 tp=$3 extra=$4 candidates=$5 rc
  local -a extra_args=() capture_args=()
  [[ -n $extra ]] && read -r -a extra_args <<< "$extra"
  [[ -n $CAPTURE ]] && capture_args=(--capture-size "$CAPTURE")
  log "JOB_START phase=$PHASE name=$name model=$model tp=$tp candidates=$candidates"
  if [[ -n ${DRY_RUN:-} ]]; then
    # dry run: stand in for the real job so assignment and the card budget can be checked
    sleep "$DRY_RUN"
    rc=0
  elif [[ $PHASE == performance ]]; then
    # Job output goes to its own log file and, with the job name as prefix, to this script's
    # stdout, so a caller that runs "bash ./run_all.sh 2>&1 | tee -a master.log" sees every job
    # log live. PIPESTATUS[0] keeps the benchmark runner's exit code.
    bash "$SCRIPTS/npu_run.sh" run -n "$tp" -d "$candidates" \
      -s "$DEVICE_SETTLE" -w "$DEVICE_WAIT" -t 0 -- \
      bash "$SCRIPTS/run_performance.sh" --model "$model" --workspace "$WS" \
      --results "$BATCH/$name/perf" --sharegpt "$SHAREGPT" --devices '{devices}' --tp "$tp" \
      "${capture_args[@]}" --repeats "$ROUNDS" "${extra_args[@]}" \
      2>&1 | sed -u "s|^|[$name] |" | tee -a "$BATCH/logs/performance_$name.log"
    rc=${PIPESTATUS[0]}
  elif [[ $PHASE == offline_performance ]]; then
    bash "$SCRIPTS/npu_run.sh" run -n "$tp" -d "$candidates" \
      -s "$DEVICE_SETTLE" -w "$DEVICE_WAIT" -t 0 -- \
      bash "$SCRIPTS/run_offline_performance.sh" --model "$model" --workspace "$WS" \
      --results "$BATCH/$name/offline" --sharegpt "$SHAREGPT" --devices '{devices}' --tp "$tp" \
      --tests latency,throughput --repeats "$ROUNDS" "${extra_args[@]}" \
      2>&1 | sed -u "s|^|[$name] |" | tee -a "$BATCH/logs/offline_performance_$name.log"
    rc=${PIPESTATUS[0]}
  else
    bash "$SCRIPTS/npu_run.sh" run -n "$tp" -d "$candidates" \
      -s "$DEVICE_SETTLE" -w "$DEVICE_WAIT" -t 0 -- \
      bash "$SCRIPTS/run_correctness.sh" --model "$model" --workspace "$WS" \
      --results "$BATCH/$name/acc" --devices '{devices}' --tp "$tp" \
      --repeats "$CORRECTNESS_REPEATS" "${extra_args[@]}" \
      2>&1 | sed -u "s|^|[$name] |" | tee -a "$BATCH/logs/correctness_$name.log"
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
pending=("${JOBS[@]}")
log "MASTER_START phase=$PHASE host=$(hostname) jobs=${#JOBS[@]} jobs_file=$JOBS_FILE max_cards=$MAX_CARDS candidates=$CANDIDATES capture=${CAPTURE:-default} rounds=$ROUNDS correctness_repeats=$CORRECTNESS_REPEATS"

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

# The optional DeepSeek stage belongs to the performance phase only.
if [[ $PHASE == performance && ${DEEPSEEK:-1} == 1 ]]; then
  bash "$ORCH/deepseek.sh"
  log "MASTER_END deepseek_rc=$?"
elif [[ $PHASE == performance ]]; then
  log "MASTER_END deepseek skipped (DEEPSEEK=0)"
else
  log "MASTER_END deepseek skipped (PHASE=$PHASE)"
fi
