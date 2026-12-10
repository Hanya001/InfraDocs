#!/usr/bin/env python3
"""Apply the two torch fixes that DeepSeek-V4.1 needs before its inductor track can compile.

Background (2026-11-29, torch_npu 2.13.0.post1 / CANN 9.3.0-beta.1):

1. AOTAutograd's stream wrapper (torch/_functorch/_aot_autograd/streams.py,
   wrap_all_sync_nodes_with_control_deps) hands ``control_deps`` a dependency tuple built
   from every node on the stream, including multi-output HOPs whose runtime value is a
   container. ``decompose_triton_kernel_wrapper_functional`` later replaces such a node with
   a dict, and the direct ``control_deps`` use cannot be rewritten:
   ``AttributeError: 'immutable_dict' object has no attribute 'name'``.
2. ``pattern_matcher.replace`` handles a ``None`` replacement by calling
   ``old.replace_all_uses_with(None)``, but FX's API only accepts a node:
   ``AttributeError: 'NoneType' object has no attribute 'name'``. The getitem involved is the
   void return of ``dsa_v41_forward``, pinned alive only by the dependency tuple.

Usage:
    python patch_dsv41_inductor.py --check     # 0 when every fix is present
    python patch_dsv41_inductor.py --apply     # idempotent, keeps *.orig_dsv41 backups
    python patch_dsv41_inductor.py --revert    # restore the backups

Set TORCH_DIR to override the detected torch package directory.
"""
import argparse
import os
import pathlib
import shutil
import subprocess
import sys

HELPER = '''_UNKNOWN = object()


def _resolve_container_deps(
    dep_nodes: list[fx.Node], graph: fx.Graph, dependent_node: fx.Node
) -> list[fx.Node]:
    """Keep only dependencies that can be expressed as a node value.

    ``control_deps`` takes ``additional_deps`` as a tuple of tensors, and every
    entry has to survive the graph rewrites that run after this point.  Two
    kinds of node do not:

    * a packed multi-output node (``auto_functionalized``,
      ``triton_kernel_wrapper_functional``) whose value is a container: later
      passes decompose it into individual tensors, and a container cannot be
      substituted into the dependency tuple.  Depend on the ``getitem`` users
      that unpack it instead.
    * a node whose value is ``None``, e.g. the ``getitem`` of the void return
      of an in-place custom op.  It carries no work to order against, and the
      decomposition replaces it with the literal ``None``.

    ``getitem`` users are only accepted when they precede ``dependent_node``, so
    the rewritten tuple stays valid in graph order.
    """
    order = {node: i for i, node in enumerate(graph.nodes)}
    limit = order[dependent_node]
    resolved: list[fx.Node] = []
    seen: OrderedSet[fx.Node] = OrderedSet()
    for dep in dep_nodes:
        if "val" in dep.meta:
            val = dep.meta["val"]
        elif "example_value" in dep.meta:
            val = dep.meta["example_value"]
        else:
            val = _UNKNOWN
        if val is None:
            continue
        packed = isinstance(val, (dict, list, tuple)) or (
            val is _UNKNOWN and isinstance(dep.target, HigherOrderOperator)
        )
        unpacked = None
        if packed:
            unpacked = [
                user
                for user in dep.users
                if user.op == "call_function"
                and user.target is operator.getitem
                and order.get(user, limit) < limit
            ]
        # No unpacking users: keep the node as-is rather than silently dropping
        # an ordering constraint that we cannot otherwise express.
        for node in unpacked or [dep]:
            if node not in seen:
                seen.add(node)
                resolved.append(node)
    return resolved


'''

IMPORT_OLD = """    from torch._inductor.fx_passes.control_dependencies import (
        _create_subgraph_for_node,
        control_deps,
        get_subgraph_name,
    )"""
IMPORT_NEW = """    from torch._inductor.fx_passes.control_dependencies import (
        _create_subgraph_for_node,
        _resolve_container_deps,
        control_deps,
        get_subgraph_name,
    )"""

DEPS_OLD = "                tuple(deps_before_sync),  # additional_deps (all deps for ordering)"
DEPS_NEW = (
    "                # Deps must be tensors: a packed multi-output node cannot survive the\n"
    "                # later triton-kernel decomposition.\n"
    "                tuple(_resolve_container_deps(deps_before_sync, graph, sync_node)),"
)

NONE_OLD = """                    old.replace_all_uses_with(
                        None,  # type: ignore[arg-type]
                        delete_user_cb=filter_nodes_in_newly_added_nodes,
                    )"""
NONE_NEW = """                    for user in list(old.users.keys()):
                        if not filter_nodes_in_newly_added_nodes(user):
                            continue
                        user.args = torch.fx.node.map_arg(
                            user.args, lambda n: None if n is old else n
                        )
                        user.kwargs = torch.fx.node.map_arg(
                            user.kwargs, lambda n: None if n is old else n
                        )"""

UPDATED_OLD = "        updated_dep_nodes = [replacements.get(dep, dep) for dep in dep_nodes]"
UPDATED_NEW = (
    "        updated_dep_nodes = _resolve_container_deps(\n"
    "            [replacements.get(dep, dep) for dep in dep_nodes], graph, dependent_node\n"
    "        )"
)


def torch_dir():
    env = os.environ.get("TORCH_DIR")
    if env:
        return pathlib.Path(env)
    out = subprocess.check_output([sys.executable, "-c", "import torch, os; print(os.path.dirname(torch.__file__))"])
    return pathlib.Path(out.decode().strip())


def targets(root):
    return {
        "control_dependencies": root / "_inductor/fx_passes/control_dependencies.py",
        "streams": root / "_functorch/_aot_autograd/streams.py",
        "pattern_matcher": root / "_inductor/pattern_matcher.py",
    }


def patched(path, marker):
    return marker in path.read_text()


def backup(path):
    bak = path.with_suffix(path.suffix + ".orig_dsv41")
    if not bak.exists():
        shutil.copy2(path, bak)


def check(paths):
    ok = True
    cd = paths["control_dependencies"]
    st = paths["streams"]
    pm = paths["pattern_matcher"]
    for name, path, marker in (
        ("control_dependencies helper", cd, "def _resolve_container_deps("),
        ("control_dependencies call", cd, "updated_dep_nodes = _resolve_container_deps("),
        ("streams helper import", st, "        _resolve_container_deps,"),
        ("streams dep tuple", st, "tuple(_resolve_container_deps(deps_before_sync, graph, sync_node))"),
        ("pattern_matcher none branch", pm, "user.args = torch.fx.node.map_arg("),
    ):
        state = "ok" if patched(path, marker) else "missing"
        ok = ok and state == "ok"
        print(f"[{state}] {name}: {path}")
    return ok


def apply(paths):
    cd = paths["control_dependencies"]
    st = paths["streams"]
    pm = paths["pattern_matcher"]

    src = cd.read_text()
    if "def _resolve_container_deps(" not in src:
        backup(cd)
        if "\nimport operator\n" not in src:
            src = src.replace("from operator import attrgetter\n",
                              "import operator\nfrom operator import attrgetter\n", 1)
        src = src.replace(
            "from torch._C import DispatchKey",
            "from torch._C import DispatchKey\nfrom torch._ops import HigherOrderOperator", 1)
        marker = "\n\ndef preserve_node_ordering("
        if marker not in src:
            raise SystemExit(f"anchor not found in {cd}: preserve_node_ordering")
        src = src.replace(marker, "\n\n" + HELPER + "def preserve_node_ordering(", 1)
        if UPDATED_OLD not in src:
            raise SystemExit(f"anchor not found in {cd}: updated_dep_nodes")
        src = src.replace(UPDATED_OLD, UPDATED_NEW, 1)
        cd.write_text(src)
        print(f"patched {cd}")

    src = st.read_text()
    if "_resolve_container_deps" not in src:
        backup(st)
        if IMPORT_OLD not in src:
            raise SystemExit(f"anchor not found in {st}: control_dependencies import")
        src = src.replace(IMPORT_OLD, IMPORT_NEW, 1)
        if DEPS_OLD not in src:
            raise SystemExit(f"anchor not found in {st}: deps_before_sync tuple")
        src = src.replace(DEPS_OLD, DEPS_NEW, 1)
        st.write_text(src)
        print(f"patched {st}")

    src = pm.read_text()
    if "user.args = torch.fx.node.map_arg(" not in src:
        backup(pm)
        if NONE_OLD not in src:
            raise SystemExit(f"anchor not found in {pm}: replace_all_uses_with(None)")
        src = src.replace(NONE_OLD, NONE_NEW, 1)
        pm.write_text(src)
        print(f"patched {pm}")


def revert(paths):
    for name, path in paths.items():
        bak = path.with_suffix(path.suffix + ".orig_dsv41")
        if bak.exists():
            shutil.copy2(bak, path)
            print(f"reverted {name}: {path}")
        else:
            print(f"no backup for {name}: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()
    paths = targets(torch_dir())
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit("torch files not found: " + ", ".join(missing))
    if args.revert:
        revert(paths)
        return 0
    if args.apply:
        apply(paths)
    return 0 if check(paths) else 1


if __name__ == "__main__":
    sys.exit(main())
