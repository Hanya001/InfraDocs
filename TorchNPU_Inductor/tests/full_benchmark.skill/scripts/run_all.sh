#!/usr/bin/env bash
# Master scheduler for one benchmark phase.  It assigns distinct cards within
# MAX_CARDS; the runner reserves them through npu_run.sh, which waits for them,
# holds them, and releases them when the job exits.
set -uo pipefail
ORCH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$ORCH/common.sh"
PHASE=${PHASE:-performance}
[[ $PHASE == performance || $PHASE == correctness ]] || {
  echo "Invalid PHASE=$PHASE (expected performance or correctness)" >&2
  exit 2
}
if [[ $PHASE == performance ]]; then
  RUNNER=run_performance.sh
else
  RUNNER=run_correctness.sh
fi
mkdir -p "$BATCH/logs" "$BATCH/status" "$BATCH/cards"
exec 9> "$BATCH/.master.lock"
flock -n 9 || { echo "MASTER_ALREADY_RUNNING"; exit 1; }

if pgrep -f "$RUNNER.*$BATCH" >/dev/null; then
  echo "JOBS_STILL_RUNNING for $BATCH, refusing to start:" >&2
  pgrep -af "$RUNNER.*$BATCH" | cut -c1-200 >&2
  exit 1
fi
rm -rf "$BATCH"/cards/*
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

card_idle() { python "$SCRIPTS/runtime.py" check-devices --devices "$1" >/dev/null 2>&1; }

# The scheduler only assigns distinct cards and keeps the MAX_CARDS budget.  The
# runner it launches reserves those exact cards with npu_run.sh, waits for them if
# another tenant still holds one, and releases them when the job exits.
declare -A IN_USE=() JOB_CARDS=()
assign() {
  local need=$1 c
  CARDS=()
  for c in $CARD_ORDER; do
    (( ${#CARDS[@]} >= need )) && break
    [[ -n ${IN_USE[$c]:-} ]] && continue
    card_idle "$c" && CARDS+=("$c")
  done
  (( ${#CARDS[@]} >= need ))
}

run_job() {
  local name=$1 model=$2 tp=$3 extra=$4 cards=$5 rc
  local -a extra_args=()
  [[ -n $extra ]] && read -r -a extra_args <<< "$extra"
  log "JOB_START phase=$PHASE name=$name model=$model tp=$tp cards=$cards"
  if [[ -n ${DRY_RUN:-} ]]; then
    # dry run: stand in for the real job so assignment and the card budget can be checked
    sleep "$DRY_RUN"
    rc=0
  elif [[ $PHASE == performance ]]; then
    # Job output goes to its own log file and, with the job name as prefix, to this script's
    # stdout, so a caller that runs "bash ./run_all.sh 2>&1 | tee -a master.log" sees every job
    # log live. PIPESTATUS[0] keeps the benchmark runner's exit code.
    bash "$SCRIPTS/run_performance.sh" --model "$model" --workspace "$WS" \
      --results "$BATCH/$name/perf" --sharegpt "$SHAREGPT" --devices "$cards" --tp "$tp" \
      --capture-size "$CAPTURE" --repeats "$ROUNDS" "${extra_args[@]}" \
      2>&1 | sed -u "s|^|[$name] |" | tee -a "$BATCH/logs/performance_$name.log"
    rc=${PIPESTATUS[0]}
  else
    bash "$SCRIPTS/run_correctness.sh" --model "$model" --workspace "$WS" \
      --results "$BATCH/$name/acc" --devices "$cards" --tp "$tp" \
      --repeats "$CORRECTNESS_REPEATS" "${extra_args[@]}" \
      2>&1 | sed -u "s|^|[$name] |" | tee -a "$BATCH/logs/correctness_$name.log"
    rc=${PIPESTATUS[0]}
  fi
  echo "$rc" > "$BATCH/status/${PHASE}_$name.status"
  rm -f "$BATCH/cards/$name"
  log "JOB_END phase=$PHASE name=$name rc=$rc"
  return "$rc"
}

launch() {
  local name=$1 model=$2 tp=$3 extra=$4 cards=$5 c
  for c in ${cards//,/ }; do IN_USE[$c]="$name"; done
  echo "$cards" > "$BATCH/cards/$name"
  ( run_job "$name" "$model" "$tp" "$extra" "$cards" ) &
  RUNNING[$!]="$name"
  JOB_CARDS[$!]="$cards"
}

declare -A RUNNING=()
pending=("${JOBS[@]}")
log "MASTER_START phase=$PHASE host=$(hostname) jobs=${#JOBS[@]} jobs_file=$JOBS_FILE max_cards=$MAX_CARDS capture=$CAPTURE rounds=$ROUNDS correctness_repeats=$CORRECTNESS_REPEATS"

while (( ${#pending[@]} || ${#RUNNING[@]} )); do
  for pid in "${!RUNNING[@]}"; do
    name=${RUNNING[$pid]}
    if [[ -f $BATCH/status/${PHASE}_$name.status ]] || ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null
      log "JOB_REAP phase=$PHASE name=$name rc=$(cat "$BATCH/status/${PHASE}_$name.status" 2>/dev/null || echo unknown)"
      cards=${JOB_CARDS[$pid]:-}
      for c in ${cards//,/ }; do unset "IN_USE[$c]"; done
      unset "RUNNING[$pid]" "JOB_CARDS[$pid]"
    fi
  done
  launched=0
  if (( ${#pending[@]} )); then
    used=${#IN_USE[@]}
    for ((i = 0; i < ${#pending[@]}; i++)); do
      IFS='|' read -r name model tp extra <<< "${pending[$i]}"
      (( used + tp > MAX_CARDS )) && continue
      if assign "$tp"; then
        # CANN rejects a descending ASCEND_RT_VISIBLE_DEVICES, so hand over ascending ids
        cards=$(printf '%s\n' "${CARDS[@]}" | sort -n | paste -sd,)
        pending=("${pending[@]:0:i}" "${pending[@]:i+1}")
        launch "$name" "$model" "$tp" "$extra" "$cards"
        log "JOB_LAUNCH phase=$PHASE name=$name tp=$tp cards=$cards used=$((used + tp))/$MAX_CARDS pending=${#pending[@]} running=${#RUNNING[@]}"
        launched=1
        break
      fi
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
