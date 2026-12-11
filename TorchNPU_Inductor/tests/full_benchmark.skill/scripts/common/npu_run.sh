#!/usr/bin/env bash
# npu_run.sh —— 共享 NPU 机器上的闸门：等空闲 → 占位 → 静置复核 → 运行命令
#
# 背景：共享 NPU 机器由多个容器共用，别的任务也用 npu-smi 进程表判断"卡是否空闲"。
# 本脚本确认空闲后，先在每张选中的卡上挂一个空闲占位进程（进程表立刻有行，别的闸门会看到"忙"），
# 静置若干秒复核没有外来进程，再真正运行命令；命令退出后占位随之退出。
#
# 用法：
#   npu_run.sh [run] [选项] -- <命令...>
#       从候选卡里按序挑 n 张空闲卡，等到空闲后挂占位、静置复核，再运行 <命令>。
#       选中的卡通过三种方式交给命令：
#         环境变量  ASCEND_RT_VISIBLE_DEVICES=4,5,6,7（torch / torchrun 自动生效）
#                   NPU_RUN_DEVICES=4,5,6,7   NPU_RUN_COUNT=4   以及 -e 指定的变量
#         占位符    命令行里的 {devices} / {ndev} 替换成卡列表 / 卡数
#       例：npu_run.sh run -n 4 -- torchrun --nproc_per_node={ndev} bench.py --devices {devices}
#           npu_run.sh -n 8 -w 0 -- true        # 只探测：8 张卡现在是否全空，不等待
#   npu_run.sh status [-w 秒数]
#       每卡一行（HBM、利用率、进程数、状态），末尾 free= / busy= / warming=；-w > 0 时每 5 秒输出一行
#
# 选项（run）：
#   -n 卡数            需要的卡数（缺省 = 候选卡数量）
#   -d 4,5,6,7         候选卡列表（缺省 0,1,2,3,4,5,6,7），按顺序从中挑空闲卡
#   -w 秒              闸门最长等待（缺省 3600；0 = 不等待，现在不够就退出 99）
#   -s 秒              占位就位后的静置（缺省 15）
#   -t 秒              命令超时（缺省 1800；0 = 不限；超时后命令退出码 124）
#   -m MB              判定空闲的 HBM 上限（缺省 6000；空闲基线约 4.8–5.2 GB，共租户接管后很快超过 6 GB）
#   -e 变量名          额外把卡列表放进该环境变量（可重复）
#   -v                 闸门每次轮询打印快照
# 环境变量：
#   ABORT_ON_FOREIGN=1      运行期发现外来 NPU 进程时中止自己的命令（缺省只记录，结果 exclusive=0）
#   NPU_RUN_PYTHON          占位进程用的 python（缺省 python3；占位优先走 libascendcl，失败才需要 torch_npu）
#   NPU_RUN_HOLDER          占位方式：auto（缺省，先 acl 再 torch）/ acl / torch
#   NPU_RUN_NO_HOLDER=1     不挂占位（不建议）
#   NPU_RUN_COOL_SECONDS    占位打不开的卡回避多久（缺省 180）
# 退出码：0 成功（RESULT 行区分 ok=全程独占 / shared=完成但期间有外来进程）；1 命令失败（真实退出码见 RESULT 行）；
#        2 运行期出现外来进程且已中止；99 等待超时（没启动任何设备任务）；124 命令超时；64 用法错误；130/143 被 Ctrl-C / TERM 打断
#
# 说明：[npu_run] 前缀的行和末尾的 RESULT 行都写到 stderr，命令自身的输出原样透传。
#       只按自己记下的 PID / 进程组杀进程，从不按名字 pkill。占位进程绑定了 PDEATHSIG，
#       本脚本被 kill -9 或 ssh 断开时占位会随之退出。
set -u

PY=${NPU_RUN_PYTHON:-python3}
ABORT=${ABORT_ON_FOREIGN:-0}
NO_HOLDER=${NPU_RUN_NO_HOLDER:-0}
COOL_SECONDS=${NPU_RUN_COOL_SECONDS:-180}
HOLD_UP=60      # 等占位进程就位的上限秒数（import torch 要几秒）
MON=6           # 运行期采样间隔秒

log() { printf '[npu_run] %s %s\n' "$(date -Is)" "$*" >&2; }
usage() { sed -n '2,/^[^#]/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' >&2; }

declare -A HBM=() UTIL=() ROWS=() NSPID=() MEM=() HPID=() COOL=()
declare -a CANDS=() CHOSEN=() FREE_LIST=() ENVNAMES=() ARR=() LAUNCH_ARGS=()
NEED=""; WAIT=3600; SETTLE=20; MAXS=1800; IDLE_MB=6000; VERBOSE=0
CARDS_CSV=""; NSMODE=unknown; PGID=""; CMD=""; MONPID=""; TMP=""
RC=0

# ---------- npu-smi 快照 ----------
# 第一张表每卡两行：首行 "| 0 | Ascend950DT | OK | 功率 温度 | hugepages |"，
# 次行 "| | | NA | 利用率 内存已用/总量 HBM已用/总量 |"（后三列之间没有竖线，只能按空白切数字）。
# 进程表每行 "| 卡号 | 宿主机 PID | 进程名 | 显存 | 容器内 PID |"。
snapshot() {
  npu-smi info 2>/dev/null | awk -F'|' '
    function trim(s) { gsub(/^ +| +$/, "", s); return s }
    NF >= 6 && $3 ~ /^ *[0-9]+ *$/ { c6 = trim($6); print "PROC", trim($2), trim($3), (c6 == "" ? "-" : c6), trim($5); next }
    $2 ~ /^ *[0-9]+ *$/ && $3 !~ /^ *$/ { card = trim($2); next }
    card != "" && $4 ~ /NA/ {
      k = 0; n = split($5, t, " ")
      for (i = 1; i <= n; i++) if (t[i] ~ /^[0-9]+$/) num[++k] = t[i]
      print "CARD", card, num[1] + 0, num[4] + 0; card = ""; next }
  '
}

# npu-smi 一次要 3～4 秒，所以每次取快照都解析好放进 HBM/UTIL/ROWS/NSPID，后续判定复用，不要重复取
refresh() { parse_snap "$(snapshot)"; }

parse_snap() {
  HBM=(); UTIL=(); ROWS=(); NSPID=(); MEM=()
  local tag a b d e
  while read -r tag a b d e _; do
    case $tag in
      CARD) UTIL[$a]=$b; HBM[$a]=$d ;;
      PROC) ROWS[$a]="${ROWS[$a]:-}${ROWS[$a]:+,}$b"; NSPID[$b]=$d; MEM[$b]=${e:-0} ;;
    esac
  done <<<"$1"
}

split_csv() { ARR=(); local IFS=,; read -r -a ARR <<<"${1:-}"; }

card_free() {
  local c=$1
  [ -z "${ROWS[$c]:-}" ] || return 1
  [ "${HBM[$c]:-999999}" -lt "$IDLE_MB" ] || return 1
  [ -z "${COOL[$c]:-}" ] || [ $(( $(date +%s) - COOL[$c] )) -ge "$COOL_SECONDS" ] || return 1
  return 0
}

# ---------- 闸门：挑卡 ----------
# 每次扫描一行：时间戳、空闲卡、各卡 HBM、各卡最大进程显存
scan_line() {
  local c p m maxm lh="" lp=""
  for c in "${CANDS[@]}"; do
    lh="$lh${HBM[$c]:-?} "
    split_csv "${ROWS[$c]:-}"; maxm=0
    for p in "${ARR[@]}"; do m=${MEM[$p]:-0}; [ "$m" -gt "$maxm" ] && maxm=$m; done
    lp="$lp$maxm "
  done
  echo "$(date -Is) SCAN free=[${FREE_LIST[*]:-}] hbm=[$lh] proc=[$lp]" >&2
}

busy_desc() {
  local c out="" n
  for c in "${CANDS[@]}"; do
    case " ${FREE_LIST[*]:-} " in *" $c "*) continue ;; esac
    split_csv "${ROWS[$c]:-}"; n=${#ARR[@]}
    if [ "$n" -gt 0 ]; then out="$out $c(${n}个进程,${HBM[$c]:-?}MB)"
    elif [ "${HBM[$c]:-0}" -ge "$IDLE_MB" ]; then out="$out $c(无进程但HBM=${HBM[$c]}MB)"
    else out="$out $c(回避中)"; fi
  done
  echo "$out"
}

gate_pick() {
  local start=$SECONDS last=-999 nfree i c line
  while :; do
    refresh
    [ "${#HBM[@]}" -gt 0 ] || { log "npu-smi 没有返回卡片信息"; exit 1; }
    FREE_LIST=()
    for i in "${CANDS[@]}"; do card_free "$i" && FREE_LIST+=("$i"); done
    nfree=${#FREE_LIST[@]}
    if [ "$VERBOSE" = 1 ]; then
      line=""
      for c in "${CANDS[@]}"; do split_csv "${ROWS[$c]:-}"; line="$line $c:${#ARR[@]}p/${HBM[$c]:-?}MB"; done
      log "快照:$line"
    fi
    if [ "$nfree" -ge "$NEED" ]; then
      CHOSEN=()
      for ((i = 0; i < NEED; i++)); do CHOSEN+=("${FREE_LIST[$i]}"); done
      CARDS_CSV=$(IFS=,; echo "${CHOSEN[*]}")
      return 0
    fi
    if [ $((SECONDS - start)) -ge "$WAIT" ]; then
      log "等待超时：${WAIT}s 内空闲卡不够（需要 ${NEED}，现有 ${nfree} 张：${FREE_LIST[*]:-}）$(busy_desc)"
      return 1
    fi
    if [ $((SECONDS - last)) -ge "${SCAN_EVERY:-30}" ]; then
      scan_line
      last=$SECONDS
    fi
    sleep 5
  done
}

# ---------- 占位 ----------
write_holder() {
  cat >"$TMP/holder.py" <<'PY'
import ctypes
import glob
import os
import signal
import sys
import time

dev = int(sys.argv[1])
mode = os.environ.get("NPU_RUN_HOLDER", "auto")  # auto: 先 acl，失败退回 torch
try:  # PR_SET_PDEATHSIG：父进程（npu_run.sh）没了就收到 SIGTERM，不会留下孤儿占位
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0)
except OSError:
    pass


def hold_with_acl():
    # 直接用 CANN 的运行时接口开设备、建 context、挂 16 MB，不用导入 torch（导入要几十秒）
    names = ["libascendcl.so"]
    names += sorted(glob.glob("/usr/local/Ascend/ascend-toolkit/*/lib64/libascendcl.so"))
    names += sorted(glob.glob("/usr/local/Ascend/*/lib64/libascendcl.so"))
    acl = None
    for n in names:
        try:
            acl = ctypes.CDLL(n)
            break
        except OSError:
            continue
    if acl is None:
        raise RuntimeError("libascendcl.so not found")
    if acl.aclInit(None) != 0:
        raise RuntimeError("aclInit failed")
    if acl.aclrtSetDevice(dev) != 0:
        raise RuntimeError(f"aclrtSetDevice({dev}) failed")
    ctx = ctypes.c_void_p()
    if acl.aclrtCreateContext(ctypes.byref(ctx), dev) != 0:
        raise RuntimeError("aclrtCreateContext failed")
    ptr = ctypes.c_void_p()
    if acl.aclrtMalloc(ctypes.byref(ptr), ctypes.c_size_t(16 << 20), 2) != 0:  # ACL_MEM_MALLOC_NORMAL_ONLY
        raise RuntimeError("aclrtMalloc failed")
    return "acl"


def hold_with_torch():
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(dev)
    torch.empty(16 << 20, dtype=torch.uint8, device=f"npu:{dev}")
    return "torch"


how = None
if mode in ("auto", "acl"):
    try:
        how = hold_with_acl()
    except Exception as e:  # noqa: BLE001
        print(f"[holder] acl 方式失败：{e}", flush=True)
if how is None and mode in ("auto", "torch"):
    try:
        how = hold_with_torch()
    except Exception as e:  # noqa: BLE001
        print(f"[holder] torch 方式失败：{e}", flush=True)
        sys.exit(2)
if how is None:
    sys.exit(2)
if os.getppid() == 1:
    sys.exit(3)
print(f"[holder] pid={os.getpid()} device={dev} {how} OK", flush=True)
while True:
    time.sleep(1)
PY
}

start_holders() {
  local mode=${1:-auto} c f i ok bad p miss
  for c in "${CHOSEN[@]}"; do
    # 占位进程不能带 ASCEND_RT_VISIBLE_DEVICES，否则卡号会被重映射
    env -u ASCEND_RT_VISIBLE_DEVICES NPU_RUN_HOLDER=$mode "$PY" "$TMP/holder.py" "$c" >"$TMP/holder.$c.log" 2>&1 &
    HPID[$c]=$!
  done
  bad=""
  for ((i = 1; i <= HOLD_UP; i++)); do
    ok=0; bad=""
    for c in "${CHOSEN[@]}"; do
      f="$TMP/holder.$c.log"
      if grep -q ' OK$' "$f" 2>/dev/null; then ok=$((ok + 1)); continue; fi
      if grep -qE 'ModuleNotFoundError|ImportError|No module named' "$f" 2>/dev/null; then
        log "占位进程 import 失败（$PY 里没有 torch_npu？），退出："
        tail -n 5 "$f" >&2
        kill_holders
        exit 1
      fi
      kill -0 "${HPID[$c]}" 2>/dev/null || bad="$bad $c"
    done
    [ "$ok" -eq "${#CHOSEN[@]}" ] && break
    [ -n "$bad" ] && break
    sleep 1
  done
  if [ -z "$bad" ]; then
    # 占位的意义在于 npu-smi 进程表里有行，所以还要确认每张选中卡上确实出现了进程行
    # （驱动登记要一点时间，每次 npu-smi 又要 3～4 秒，所以先等 1 秒，最多查 4 次）
    sleep 1
    miss=""
    for ((i = 1; i <= 4; i++)); do
      refresh
      miss=""
      for c in "${CHOSEN[@]}"; do split_csv "${ROWS[$c]:-}"; [ "${#ARR[@]}" -gt 0 ] || miss="$miss $c"; done
      [ -n "$miss" ] || break
      sleep 2
    done
    if [ -n "$miss" ] && [ "$mode" = auto ]; then
      log "占位进程在卡[$miss ]上已启动，但进程表里没有行，改用 torch 占位重试："
      for c in $miss; do tail -n 2 "$TMP/holder.$c.log" >&2; done
      kill_holders
      sleep 2
      start_holders torch
      return $?
    fi
    [ -n "$miss" ] && log "警告：卡[$miss ]上的占位进程在进程表里没有行，占位可能不起作用"
    return 0
  fi
  for c in $bad; do COOL[$c]=$(date +%s); done
  log "占位没能在卡[$bad ]上就位（设备正被接管或打不开），回避 ${COOL_SECONDS}s 后重试"
  for c in $bad; do grep -vE '^\s*$' "$TMP/holder.$c.log" 2>/dev/null | tail -n 3 >&2; done
  kill_holders
  sleep 3
  return 1
}

kill_holders() {
  local c p i alive
  local pids=()
  for c in "${!HPID[@]}"; do pids+=("${HPID[$c]}"); done
  [ "${#pids[@]}" -gt 0 ] || return 0
  kill "${pids[@]}" 2>/dev/null
  for ((i = 1; i <= 10; i++)); do
    alive=0
    for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    sleep 0.5
  done
  for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && kill -9 "$p" 2>/dev/null; done
  wait "${pids[@]}" 2>/dev/null
  HPID=()
}

# ---------- 外来进程判定 ----------
# npu-smi 的进程行可能是宿主机 PID（在容器里跑时），用占位进程自己那一行探一下：
#   own   PID 列就是本命名空间的 PID；cpid  "容器内 PID" 列是本命名空间的；unknown 对不上，无法判定
probe_ns() {
  NSMODE=unknown
  local c p
  [ "${#HPID[@]}" -gt 0 ] || return 0   # 用调用方刚取的快照，这里不再调 npu-smi
  for c in "${CHOSEN[@]}"; do
    split_csv "${ROWS[$c]:-}"
    for p in "${ARR[@]}"; do
      [ -n "$p" ] || continue
      [ "$p" = "${HPID[$c]}" ] && { NSMODE=own; return 0; }
      [ "${NSPID[$p]:-}" = "${HPID[$c]}" ] && { NSMODE=cpid; return 0; }
    done
  done
  return 0
}

# A supervised command may spawn children in their own session (runtime.py does
# this so it can kill a server tree without killing itself). Those children share
# neither the holder PID nor the command's process group, so walk the parent chain
# before calling them foreign.
descendant_of() {
  local x=$1 target=$2 i stat rest
  for ((i = 0; i < 64; i++)); do
    [ "$x" = "$target" ] && return 0
    [ -n "$x" ] && [ "$x" != 0 ] && [ "$x" != 1 ] || return 1
    stat=$(cat "/proc/$x/stat" 2>/dev/null) || return 1
    rest=${stat##*) }        # strip "pid (comm) "; rest starts with the state
    read -r _ x _ <<<"$rest" # state then ppid
    [ -n "$x" ] || return 1
  done
  return 1
}

is_own() {
  local p=$1 q c
  [ "$NSMODE" = unknown ] && return 0
  if [ "$NSMODE" = cpid ]; then q=${NSPID[$p]:-}; else q=$p; fi
  [ -n "$q" ] || return 1
  for c in "${CHOSEN[@]}"; do [ "$q" = "${HPID[$c]:-}" ] && return 0; done
  [ -n "$PGID" ] && [ "$(ps -o pgid= -p "$q" 2>/dev/null | tr -d ' ')" = "$PGID" ] && return 0
  [ -n "$CMD" ] && descendant_of "$q" "$CMD" && return 0
  return 1
}

foreign_on_chosen() {
  local c p out=""
  for c in "${CHOSEN[@]}"; do
    split_csv "${ROWS[$c]:-}"
    for p in "${ARR[@]}"; do
      [ -n "$p" ] || continue
      is_own "$p" || out="$out $c:$p"
    done
  done
  echo "$out"
}

settle_verify() {
  local f c how=""
  # Read only the current selection's holder logs; earlier retry attempts leave
  # their own holder.<card>.log in TMP and must not leak into this line.
  for c in "${CHOSEN[@]}"; do
    how+="$(grep -ho '[a-z]* OK$' "$TMP/holder.$c.log" 2>/dev/null) "
  done
  log "选中卡 [${CARDS_CSV}]，占位方式 [${how% } ]，静置 ${SETTLE}s 后复核"
  sleep "$SETTLE"
  refresh
  if [ "${#HPID[@]}" -gt 0 ]; then
    for c in "${CHOSEN[@]}"; do
      kill -0 "${HPID[$c]}" 2>/dev/null || { log "卡 $c 上的占位进程消失了"; return 1; }
    done
  fi
  probe_ns
  case $NSMODE in
    own) log "npu-smi 进程表的 PID 列是本命名空间的，运行期可判定外来进程" ;;
    cpid) log "npu-smi 进程表的 PID 列是宿主机的，改用容器内 PID 列判定外来进程" ;;
    unknown) log "提示：无法把 npu-smi 的进程行对应到本进程，运行期不判定外来进程（exclusive=unknown）" ;;
  esac
  echo "$NSMODE" >"$TMP/nsmode"
  f=$(foreign_on_chosen)
  [ -z "$f" ] && return 0
  log "静置期出现外来进程：$f → 释放占位，重新等待"
  return 1
}

# ---------- 运行 ----------
launch_cmd() {
  export ASCEND_RT_VISIBLE_DEVICES="$CARDS_CSV" NPU_RUN_DEVICES="$CARDS_CSV" NPU_RUN_COUNT="${#CHOSEN[@]}"
  local v a
  for v in ${ENVNAMES[@]+"${ENVNAMES[@]}"}; do export "$v=$CARDS_CSV"; done
  LAUNCH_ARGS=()
  for a in "$@"; do
    a=${a//\{devices\}/$CARDS_CSV}
    a=${a//\{ndev\}/${#CHOSEN[@]}}
    LAUNCH_ARGS+=("$a")
  done
  if [ "$MAXS" -gt 0 ]; then
    setsid timeout -k 15 "${MAXS}s" "${LAUNCH_ARGS[@]}" &
  else
    setsid "${LAUNCH_ARGS[@]}" &
  fi
  CMD=$!
  PGID=$(ps -o pgid= -p "$CMD" 2>/dev/null | tr -d ' ')
  [ -n "$PGID" ] || PGID=$CMD
  log "启动（进程组 $PGID，超时 ${MAXS}s）：${LAUNCH_ARGS[*]:0:300}"
}

monitor_loop() {
  local f prev="" first=1 c p q
  while kill -0 "$CMD" 2>/dev/null; do
    if [ "$first" = 1 ]; then first=0; else sleep "$MON"; kill -0 "$CMD" 2>/dev/null || break; fi
    refresh
    echo $(( $(cat "$TMP/samples" 2>/dev/null || echo 0) + 1 )) >"$TMP/samples"
    if [ "$NSMODE" = unknown ] && [ -n "$PGID" ]; then
      # 命令已经在卡上了，再探一次：有谁的进程组等于本命令的进程组，就说明那一列是本命名空间的
      for c in "${CHOSEN[@]}"; do
        split_csv "${ROWS[$c]:-}"
        for p in "${ARR[@]}"; do
          [ -n "$p" ] || continue
          if [ "$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')" = "$PGID" ]; then NSMODE=own; echo own >"$TMP/nsmode"; fi
          q=${NSPID[$p]:-}
          if [ -n "$q" ] && [ "$(ps -o pgid= -p "$q" 2>/dev/null | tr -d ' ')" = "$PGID" ]; then NSMODE=cpid; echo cpid >"$TMP/nsmode"; fi
        done
      done
    fi
    f=$(foreign_on_chosen)
    [ -n "$f" ] && echo "$f" >"$TMP/foreign"
    if [ "$f" != "$prev" ]; then
      [ -n "$f" ] && log "运行期出现外来 NPU 进程：$f"
      prev="$f"
    fi
    if [ -n "$f" ] && [ "$ABORT" = 1 ]; then
      log "ABORT_ON_FOREIGN=1 → 终止自己的命令（进程组 $PGID）"
      echo 1 >"$TMP/aborted"
      kill -TERM -- "-$PGID" 2>/dev/null
      sleep 10
      kill -KILL -- "-$PGID" 2>/dev/null
      break
    fi
  done
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM HUP
  [ -n "$MONPID" ] && kill "$MONPID" 2>/dev/null
  if [ -n "$CMD" ] && kill -0 "$CMD" 2>/dev/null; then
    log "收尾：终止命令进程组 ${PGID:-$CMD}"
    kill -TERM -- "-${PGID:-$CMD}" 2>/dev/null
    sleep 5
    kill -KILL -- "-${PGID:-$CMD}" 2>/dev/null
  fi
  kill_holders
  [ -n "$TMP" ] && rm -rf "$TMP"
  exit "$rc"
}

run_main() {
  local rc result excl waited start
  [ "$NEED" -ge 1 ] && [ "$NEED" -le "${#CANDS[@]}" ] || { log "-n 必须在 1..${#CANDS[@]} 之间"; exit 64; }
  TMP=$(mktemp -d /tmp/npu_run.XXXXXX) || exit 1
  write_holder
  trap cleanup EXIT
  trap 'log "收到 INT（Ctrl-C），收尾"; exit 130' INT
  trap 'log "收到 TERM/HUP，收尾"; exit 143' TERM HUP

  # 每张卡一把文件锁：同一容器里可能有多个 run_all 并行，各自调用 npu_run。
  # 扫到空闲卡后先非阻塞地锁这张卡，锁住了才做静置复核；复核期间持锁，别的 npu_run
  # 想选同一张卡会立刻失败、转去下一张，于是不会再出现两个进程同时占同一张卡。
  # 锁在卡这一级，不是全局：锁不同卡的两个任务可以并行。
  LOCKDIR=${NPU_RUN_LOCK_DIR:-/tmp/npu_run_locks}
  mkdir -p -m 0777 "$LOCKDIR" 2>/dev/null || true
  declare -A LOCKFD=()

  lock_cards() {
    local c fd
    for c in "${CHOSEN[@]}"; do
      exec {fd}>>"$LOCKDIR/card-$c.lock" || { unlock_cards; return 1; }
      chmod 0666 "$LOCKDIR/card-$c.lock" 2>/dev/null || true
      if ! flock -n "$fd"; then
        exec {fd}>&-
        unlock_cards
        return 1
      fi
      LOCKFD[$c]=$fd
    done
    return 0
  }

  unlock_cards() {
    local c
    for c in "${!LOCKFD[@]}"; do
      flock -u "${LOCKFD[$c]}" 2>/dev/null
      eval "exec ${LOCKFD[$c]}>&-"
    done
    LOCKFD=()
  }

  start=$SECONDS
  while :; do
    gate_pick || { RC=99; return; }
    if ! lock_cards; then
      log "选中的卡正被别人选（$CARDS_CSV），重新选卡"
      sleep 2
      continue
    fi
    # 持锁后再看一遍：扫卡到上锁之间，卡可能已经被别人占了
    refresh
    taken=""
    for c in "${CHOSEN[@]}"; do card_free "$c" || taken="$taken $c"; done
    if [ -n "$taken" ]; then
      log "上锁后发现卡被占（$taken），重新选卡"
      unlock_cards
      sleep 2
      continue
    fi
    if [ "$NO_HOLDER" != 1 ]; then
      if ! start_holders; then unlock_cards; continue; fi
    fi
    # 静置复核在持锁期间做：别的 npu_run 在这段时间里选不到这几张卡
    if ! settle_verify; then
      kill_holders
      unlock_cards
      sleep 20
      continue
    fi
    unlock_cards
    break
  done
  waited=$((SECONDS - start))

  launch_cmd "$@"
  monitor_loop &
  MONPID=$!
  wait "$CMD"
  rc=$?
  kill "$MONPID" 2>/dev/null
  wait "$MONPID" 2>/dev/null
  kill_holders

  if [ "$(cat "$TMP/aborted" 2>/dev/null)" = 1 ]; then
    excl=0; result=abort; RC=2
  else
    if [ -s "$TMP/foreign" ]; then excl=0
    elif [ ! -s "$TMP/nsmode" ] || [ "$(cat "$TMP/nsmode")" = unknown ]; then excl=unknown
    else excl=1; fi
    case $rc in
      0) result=ok; RC=0 ;;
      124) result=cmd-timeout; RC=124 ;;
      *) result=fail; RC=1 ;;
    esac
    [ "$rc" = 0 ] && [ "$excl" = 0 ] && result=shared
  fi
  log "RESULT=$result devices=$CARDS_CSV waited=${waited}s settle=${SETTLE}s exclusive=$excl rc=$rc"
}

# ---------- status ----------
status_once() {
  local c st names p
  printf '%-4s %10s %8s %6s  %-8s %s\n' 卡号 "HBM(MB)" "利用率%" 进程数 状态 "进程(容器内PID)" >&2
  for c in $(printf '%s\n' "${!HBM[@]}" | sort -n); do
    split_csv "${ROWS[$c]:-}"
    st=free; names=""
    if [ "${#ARR[@]}" -gt 0 ]; then
      st=busy
      for p in "${ARR[@]}"; do names="$names $p(${NSPID[$p]:-?})"; done
    elif [ "${HBM[$c]}" -ge "$IDLE_MB" ]; then
      st=warming
    fi
    printf '%-4s %10s %8s %6s  %-8s %s\n' "$c" "${HBM[$c]}" "${UTIL[$c]}" "${#ARR[@]}" "$st" "$names" >&2
  done
  status_summary
}

status_summary() {
  local c nfree=0 nbusy=0 nwarm=0 bl="" wl=""
  for c in $(printf '%s\n' "${!HBM[@]}" | sort -n); do
    split_csv "${ROWS[$c]:-}"
    if [ "${#ARR[@]}" -gt 0 ]; then nbusy=$((nbusy + 1)); bl="$bl $c(${#ARR[@]}p,${HBM[$c]}MB)"
    elif [ "${HBM[$c]}" -ge "$IDLE_MB" ]; then nwarm=$((nwarm + 1)); wl="$wl $c(${HBM[$c]}MB)"
    else nfree=$((nfree + 1)); fi
  done
  log "free=${nfree} busy=${nbusy} warming=${nwarm}  busy:[${bl} ]  warming:[${wl} ]"
}

status_main() {
  local watch=0 start=$SECONDS
  while getopts "w:m:" opt; do
    case $opt in
      w) watch=$OPTARG ;;
      m) IDLE_MB=$OPTARG ;;
      *) usage; exit 64 ;;
    esac
  done
  if [ "$watch" -le 0 ]; then
    refresh
    [ "${#HBM[@]}" -gt 0 ] || { log "npu-smi 没有返回卡片信息"; exit 1; }
    status_once
    return 0
  fi
  while :; do
    refresh
    [ "${#HBM[@]}" -gt 0 ] && printf '[%s] ' "$(date +%T)" >&2 && status_summary
    [ $((SECONDS - start)) -ge "$watch" ] && break
    sleep 5
  done
}

# ---------- 入口 ----------
SUB=run
case "${1:-}" in
  run | status) SUB=$1; shift ;;
  -h | --help | help) usage; exit 0 ;;
esac
if [ "$SUB" = status ]; then
  status_main "$@"
  exit $?
fi
[ $# -ge 1 ] || { usage; exit 64; }
while getopts "n:d:w:s:t:m:e:v" opt; do
  case $opt in
    n) NEED=$OPTARG ;;
    d) CANDS_I=$OPTARG ;;
    w) WAIT=$OPTARG ;;
    s) SETTLE=$OPTARG ;;
    t) MAXS=$OPTARG ;;
    m) IDLE_MB=$OPTARG ;;
    e) [[ $OPTARG =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || { log "-e 的值不是合法变量名：$OPTARG"; exit 64; }; ENVNAMES+=("$OPTARG") ;;
    v) VERBOSE=1 ;;
    *) usage; exit 64 ;;
  esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || { usage; exit 64; }
IFS=, read -r -a CANDS <<<"${CANDS_I:-0,1,2,3,4,5,6,7}"
NEED=${NEED:-${#CANDS[@]}}
run_main "$@"
exit "$RC"
