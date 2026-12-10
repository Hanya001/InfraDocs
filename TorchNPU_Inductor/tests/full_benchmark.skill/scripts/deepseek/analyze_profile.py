#!/usr/bin/env python3
"""Aggregate an exported msprof database by compute op and by HCCL op."""
import argparse
import collections
import glob
import os
import sqlite3


def find_db(root):
    hits = glob.glob(os.path.join(root, "**", "msprof_*.db"), recursive=True)
    if not hits:
        hits = glob.glob(os.path.join(root, "**", "*.db"), recursive=True)
    if not hits:
        raise SystemExit(f"no exported db under {root}")
    return sorted(hits)[0]


def table_exists(cur, name):
    return cur.execute(
        "select count(*) from sqlite_master where type='table' and name=?", (name,)
    ).fetchone()[0] > 0


def summarize(db):
    con = sqlite3.connect(db)
    cur = con.cursor()
    compute = collections.Counter()
    compute_n = collections.Counter()
    comm = collections.Counter()
    comm_n = collections.Counter()

    if table_exists(cur, "COMPUTE_TASK_INFO"):
        for name, n, total in cur.execute(
            "select coalesce(s.value, 'unknown'), count(*), sum(t.endNs - t.startNs) "
            "from TASK t join COMPUTE_TASK_INFO c on t.globalTaskId = c.globalTaskId "
            "left join STRING_IDS s on c.name = s.id group by 1"
        ):
            compute[name] += total or 0
            compute_n[name] += n
    if table_exists(cur, "COMMUNICATION_OP"):
        for name, n, total in cur.execute(
            "select coalesce(s.value, 'unknown'), count(*), sum(o.endNs - o.startNs) "
            "from COMMUNICATION_OP o left join STRING_IDS s on o.opName = s.id group by 1"
        ):
            comm[name] += total or 0
            comm_n[name] += n

    span = cur.execute("select min(startNs), max(endNs) from TASK").fetchone()
    wall_ns = (span[1] - span[0]) if span and span[0] is not None else 0
    busy_ns = sum(compute.values())
    return compute, compute_n, comm, comm_n, wall_ns, busy_ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--default", required=True, help="exported default-track dir")
    ap.add_argument("--inductor", required=True, help="exported inductor-track dir")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    data = {}
    for label, root in (("default", args.default), ("inductor", args.inductor)):
        db = find_db(root)
        compute, compute_n, comm, comm_n, wall, busy = summarize(db)
        data[label] = (compute, compute_n, comm, comm_n, wall, busy)
        print(f"== {label}: db={os.path.basename(db)} window={wall/1e9:.2f}s "
              f"compute_busy={busy/1e9:.2f}s comm={sum(comm.values())/1e9:.2f}s "
              f"ops={sum(compute_n.values())}")

    d_c, d_n, d_comm, d_comm_n, d_wall, _ = data["default"]
    i_c, i_n, i_comm, i_comm_n, i_wall, _ = data["inductor"]
    d_total = d_wall or 1
    i_total = i_wall or 1

    print()
    print(f"{'compute op':56s} {'default_ms':>11s} {'share':>7s} {'ind_ms':>10s} {'share':>7s} {'n_d':>6s} {'n_i':>6s}")
    for name, us in d_c.most_common(args.top):
        i_us = i_c.get(name, 0)
        print(f"{name[:56]:56s} {us/1e6:11.1f} {us/d_total*100:6.1f}% {i_us/1e6:10.1f} {i_us/i_total*100:6.1f}% {d_n[name]:6d} {i_n.get(name,0):6d}")

    print()
    print(f"{'HCCL op':56s} {'default_ms':>11s} {'ind_ms':>10s} {'n_d':>6s} {'n_i':>6s}")
    for name, us in d_comm.most_common(10):
        i_us = i_comm.get(name, 0)
        print(f"{name[:56]:56s} {us/1e6:11.1f} {i_us/1e6:10.1f} {d_comm_n[name]:6d} {i_comm_n.get(name,0):6d}")

    print()
    print("== ops that grew the most (inductor - default, ms)")
    delta = []
    for name in set(d_c) | set(i_c):
        delta.append((i_c.get(name, 0) - d_c.get(name, 0), name))
    for diff, name in sorted(delta, reverse=True)[:15]:
        print(f"   {name[:60]:60s} {diff/1e6:+9.1f}")


if __name__ == "__main__":
    main()
