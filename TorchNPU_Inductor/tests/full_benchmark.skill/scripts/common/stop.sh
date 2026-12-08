#!/usr/bin/env bash
# Stop the batch started by run_all.sh: SIGKILL the scheduler's whole process tree, then verify.
# Processes are matched by script name (run_all.sh and all four phase runners,
# npu_run.sh, deepseek.sh) whatever their path; the bracketed patterns never match this script's
# own shell.
# Test servers are killed outright: an aborted measurement needs no graceful shutdown, and waiting
# only slows this down. This stops every such batch in the container, not just one batch.
ORCH=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$ORCH/common.sh" 2>/dev/null
descendants() {
  local child
  for child in $(ps -o pid= --ppid "$1" 2>/dev/null); do echo "$child"; descendants "$child"; done
}
# The caller's own shell often mentions these script names in its command line (for example
# "md5sum .../run_all.sh; bash ./stop.sh"), so never treat an ancestor of this script as a root.
ancestors=" $$ "
p=$$
while (( p > 1 )); do
  p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  [[ -n $p ]] || break
  ancestors="$ancestors$p "
done
roots=""
for pid in $(ps -eo pid=,args= | grep -E "[r]un_all\.sh|[r]un_serving_performance\.sh|[r]un_engine_performance\.sh|[r]un_precision\.sh|[r]un_task_accuracy\.sh|[r]un_performance\.sh|[r]un_offline_performance\.sh|[r]un_correctness\.sh|[r]un_accuracy\.sh|[n]pu_run\.sh|[d]eepseek\.sh" | awk '{print $1}'); do
  [[ $ancestors == *" $pid "* ]] || roots="$roots $pid"
done
roots=${roots# }
if [[ -z $roots ]]; then
  echo "NO_RUNNING_BATCH"
else
  list=$(for p in $roots; do echo "$p"; descendants "$p"; done | sort -un | tr '\n' ' ')
  echo "KILLING $(echo $list | wc -w) processes (roots: $(echo $roots | tr '\n' ' '))"
  kill -KILL $list 2>/dev/null
  sleep 3
  left=$(ps -eo pid=,args= | grep -E "[r]un_serving_performance\.sh|[r]un_engine_performance\.sh|[r]un_precision\.sh|[r]un_task_accuracy\.sh|[r]un_performance\.sh|[r]un_offline_performance\.sh|[r]un_correctness\.sh|[r]un_accuracy\.sh|[n]pu_run\.sh|[h]older\.py|[v]llm\.entrypoints|[E]ngineCore|[s]erver\.py run|[r]untime\.py exec|[v]llm bench serve|[v]llm bench latency|[v]llm bench throughput" | awk '{print $1}' | tr '\n' ' ')
  echo "LEFT: ${left:-none}"
fi
rm -rf "$BATCH"/running/*
echo "NPU_HBM_USED_TOTAL_MB: $(npu-smi info | grep -oE '[0-9]+ +/ +[0-9]+' | awk -F'/' '{gsub(/ /,"",$1); gsub(/ /,"",$2); printf "%s/%s ", $1, $2}')"
# The DeepSeek stage enlarges /dev/shm.  Restore the size recorded for this environment;
# SHM_RESTORE_SIZE can be overridden when the container was not created with the default.
SHM_RESTORE_SIZE=${SHM_RESTORE_SIZE:-16G}
shm_bytes=$(df -B1 --output=size /dev/shm | tail -1 | tr -d " ")
if (( shm_bytes > 34359738368 )); then
  mount -o remount,size="$SHM_RESTORE_SIZE" /dev/shm \
    && echo "SHM_RESTORED_$SHM_RESTORE_SIZE" || echo "SHM_RESTORE_FAILED"
fi
