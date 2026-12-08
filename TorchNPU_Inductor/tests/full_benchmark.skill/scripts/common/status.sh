#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh" 2>/dev/null
echo "NOW $(date -Is)"
echo "== FINISHED (rc)"
for f in "$BATCH"/status/*.status; do
  [[ -e $f ]] && echo "  $(basename "$f" .status) rc=$(cat "$f")"
done
echo "== RUNNING JOBS (tp)"
for f in "$BATCH"/running/*; do
  [[ -e $f ]] && echo "  $(basename "$f") tp=$(cat "$f")"
done
echo "== MASTER LOG (last 10, scheduler lines only)"
grep -E '^[0-9]{4}-' "$BATCH/logs/master.log" 2>/dev/null | tail -n 10
echo "== JOB LOG PROGRESS (running jobs)"
for f in $(ls -t "$BATCH"/logs/serving_performance_*.log "$BATCH"/logs/engine_performance_*.log \
    "$BATCH"/logs/precision_*.log "$BATCH"/logs/task_accuracy_*.log \
    "$BATCH"/logs/performance_*.log "$BATCH"/logs/offline_performance_*.log \
    "$BATCH"/logs/correctness_*.log "$BATCH"/logs/accuracy_*.log \
    "$BATCH"/logs/perf_*.log 2>/dev/null | head -6); do
  name=$(basename "$f" .log)
  if [[ -f $BATCH/status/$name.status ]]; then continue; fi
  alias=${name/perf_/performance_}
  [[ -f $BATCH/status/$alias.status ]] && continue
  echo "--- $name mtime=$(date -r "$f" +%m-%dT%H:%M:%S) size=$(stat -c %s "$f")"
  grep -E '^(\[[^]]*\] )?(SERVING_PERFORMANCE_START|ENGINE_PERFORMANCE_START|PRECISION_START|TASK_ACCURACY_START|PERFORMANCE_START|CORRECTNESS_START|OFFLINE_PERFORMANCE_START|ACCURACY_START|DEVICES_|SUPERVISOR_STOP|Timed out|Traceback)' \
    "$f" | tail -n 3 | cut -c1-220
  grep -cE '^(\[[^]]*\] )?(SERVING_PERFORMANCE_START|ENGINE_PERFORMANCE_START|PRECISION_START|TASK_ACCURACY_START|PERFORMANCE_START|CORRECTNESS_START|OFFLINE_PERFORMANCE_START|ACCURACY_START)' "$f" \
    | sed 's/^/  phase_starts=/'
  tail -n 1 "$f" | cut -c1-220
done
echo "== FILES_TOUCHED_LAST_30MIN=$(find "$BATCH" -type f -newermt '-30 minutes' 2>/dev/null | grep -v '/cache/' | wc -l)"
echo "== NPU (memory and test processes; capacity is not assumed)"
npu-smi info | grep -E '[0-9]+ +/ +[0-9]+|python|VLLM|No running'
echo "== TEST PROCESSES=$(pgrep -fc 'run_serving_performance.sh|run_engine_performance.sh|run_precision.sh|run_task_accuracy.sh|run_correctness.sh|run_performance.sh|run_offline_performance.sh|run_accuracy.sh|npu_run.sh|vllm.entrypoints.openai.api_server|vllm bench serve|vllm bench latency|vllm bench throughput' 2>/dev/null || true)"
