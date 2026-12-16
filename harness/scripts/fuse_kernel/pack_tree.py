"""A milestone's tree for a node, as one tarball, checked before it leaves: the tree a branch holds and the skill's
tools in it.

  fuse_kernel pack-tree --repo DIR --ref REF [--harness-repo DIR] [--harness-ref REF] --out FILE.tgz
                        [--base REF] [--hazard-python PY] [--hazard-path DIR[:DIR...]] [--mfma-mode log|gate]
                        [--mfma-allow WHY]

The tree is `ref`'s, taken whole with git archive (no .git: `gpu_task.sh box` makes it a repository of one commit).
The skill's tools run on the node from the tree (`gpu_task.sh`, `pair.sh`, `serve_trace.sh`, `route-check`), and a
branch of main has none of them: `--harness-ref` lays that ref's `harness/` over the tree (from `--harness-repo`,
else `--repo`). The tree is then checked: the tools a node runs are there, and `python -m fuse_kernel route-check
--help` imports from it; a tree that fails is not written (exit 2), and says which ref to give. TREE_INFO at its root
names both refs and their commits; the tarball's md5 is printed, for the node's script to check. MiniMax-M3.1's
second milestone tree, archived from a branch of main without the skill's harness, would have stopped at its pod's
first step.

Before it is written, `fuse_kernel mfma-hazard` reads the FlyDSL and Triton schemas `ref` adds or changes since it
left --base (origin/main by default: what serves today), each workload compiled on the CPU with no device visible: a
c-written failure (LLVM's own rule) off the known exceptions (mfma_hazard_exceptions.json) writes no tarball (exit
2) in --mfma-mode gate, the default, unless --mfma-allow WHY is given, and TREE_INFO keeps the reason and what it
let through; log says it and holds nothing. Over 1,973 ISAs right on validate c-written read no false positive and
one true one, which validate's 20 dB bound passed at 35-38 dB (the known exception). TREE_INFO also says what the
scan read, the empirical rules' warnings (scale-written, which Kimi-K3.1's layer_post disproved; c-shifted-in), its
hints counted, and each schema it could not read and why, printed too: none of them holds the tree (a schema not
read here is most often the host's library a stand-in, aiter.ops.triton missing, not the kernel). --hazard-python is
a Python with FlyDSL and torch (this one by default), --hazard-path goes after the tree on its PYTHONPATH (that
Python's site-packages, a stand-in for a library the host lacks); the scan's log lands beside the tarball. A
kernel's last word is still its bits against the reference, or the SQNR bound, on a card.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import mfma_hazard, pr_lint

NEEDED = (
    "harness/scripts/fuse_kernel/__main__.py",
    "harness/scripts/fuse_kernel/gpu_task.sh",
    "harness/scripts/fuse_kernel/pair.sh",
    "harness/scripts/fuse_kernel/serve_trace.sh",
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _archive(repo: Path, ref: str, dest: Path, *paths: str) -> None:
    archive = subprocess.Popen(["git", "-C", str(repo), "archive", ref, *paths], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(dest)], stdin=archive.stdout, check=True)
    if archive.wait():
        raise subprocess.CalledProcessError(archive.returncode, f"git archive {ref} {' '.join(paths)}")


def problems(tree: Path) -> list[str]:
    """What a node would miss in `tree`: the skill's tools, and an import of fuse_kernel from it."""
    missing = [f"no {p}" for p in NEEDED if not (tree / p).is_file()]
    if missing:
        return missing
    env = {
        **os.environ,
        "PYTHONPATH": f"{tree}{os.pathsep}{tree / 'harness' / 'scripts'}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    p = subprocess.run(
        [sys.executable, "-m", "fuse_kernel", "route-check", "--help"],
        cwd=tree,
        env=env,
        capture_output=True,
        text=True,
    )
    return (
        []
        if p.returncode == 0
        else [f"fuse_kernel does not import from the tree: {(p.stderr or p.stdout)[-300:]}"]
    )


def hazard(repo: Path, ref: str, tree: Path, log: Path, scan: dict) -> list[str]:
    """mfma-hazard on the schemas `ref` adds or changes since it left scan["base"], read in `tree`: TREE_INFO's
    lines. Raises SystemExit(2) where c-written fails under scan["mode"] gate and scan["allow"] gives no reason;
    everything else is said."""
    schemas = [
        f for f in mfma_hazard.scannable(pr_lint.changed(repo, scan["base"], ref)) if (tree / f).is_file()
    ]
    if not schemas:
        return [f"mfma-hazard: no FlyDSL or Triton schema changed since {scan['base']}"]
    with tempfile.TemporaryDirectory(prefix="pack_tree_mfma_") as tmp:
        result = mfma_hazard.run_scan(
            tree, schemas, Path(tmp), scan.get("python") or sys.executable, scan.get("path", "")
        )
        log.write_text((Path(tmp) / "scan.log").read_text() if (Path(tmp) / "scan.log").is_file() else "")
    mode = scan.get("mode") or mfma_hazard.DEFAULT_MODE
    read = (
        f"mfma-hazard: {len(schemas)} schemas changed since {scan['base']}, mode {mode}: "
        f"{mfma_hazard.describe(result)}"
    )
    held, said = mfma_hazard.gate_lines(result, mode, scan.get("allow", ""))
    for line in said:  # a schema not read here is most often the host's stand-in for a library
        print(f"pack-tree: mfma-hazard {line}")
    said = [f"mfma-hazard {line}" for line in said]
    if held:
        print(f"pack-tree: {ref}: " + read, file=sys.stderr)
        for line in held:
            print(f"  {line}", file=sys.stderr)
        print(
            f"  (the scan's log: {log}; --mfma-allow <why> packs it anyway, the reason kept)", file=sys.stderr
        )
        raise SystemExit(2)
    if mode == "gate" and scan.get("allow") and mfma_hazard.held(result):
        return [read, f"mfma-hazard allowed: {scan['allow']}", *said]
    return [read, *said]


def pack(
    repo: Path,
    ref: str,
    out: Path,
    harness_repo: Path | None = None,
    harness_ref: str = "",
    scan: dict | None = None,
) -> str:
    """The tarball at `out` (see the module's doc); its md5. Raises SystemExit(2) on a tree a node would fail, or
    one mfma-hazard holds. `scan`: {"base", "python", "path", "allow"}, None for no scan (TREE_INFO says so)."""
    with tempfile.TemporaryDirectory(prefix="pack_tree_") as tmp:
        tree = Path(tmp) / "tree"
        tree.mkdir()
        _archive(repo, ref, tree)
        info = [f"tree {ref} {_git(repo, 'rev-parse', ref)}"]
        if harness_ref:
            source = harness_repo or repo
            _archive(source, harness_ref, tree, "harness")
            info.append(f"harness {harness_ref} {_git(source, 'rev-parse', harness_ref)}")
        found = problems(tree)
        if found:
            hint = (
                ""
                if harness_ref
                else "; give --harness-ref <the skill's branch> to lay its harness/ over the tree"
            )
            print(f"pack-tree: {ref} is no tree for a node: " + "; ".join(found) + hint, file=sys.stderr)
            raise SystemExit(2)
        if scan is None:
            info.append("mfma-hazard: not run")
        else:
            info += hazard(repo, ref, tree, Path(f"{out}.mfma_hazard.log"), scan)
        (tree / "TREE_INFO").write_text("\n".join(info) + "\n")
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-czf", str(out), "-C", str(tree), "."], check=True)
    return hashlib.md5(out.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fuse_kernel pack-tree", description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ref", required=True, help="the milestone's branch or commit")
    ap.add_argument("--harness-repo", type=Path, help="where --harness-ref is (default --repo)")
    ap.add_argument("--harness-ref", default="", help="the skill's branch: its harness/ over the tree")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--base", default="origin/main", help="what serves today: the schemas changed since are scanned"
    )
    ap.add_argument(
        "--hazard-python", default=sys.executable, help="the Python mfma-hazard compiles with (FlyDSL, torch)"
    )
    ap.add_argument("--hazard-path", default="", help="after the tree on mfma-hazard's PYTHONPATH")
    ap.add_argument(
        "--mfma-mode",
        choices=mfma_hazard.MODES,
        default=mfma_hazard.DEFAULT_MODE,
        help="gate (default): a c-written failure off the known exceptions writes no tarball; log: said, not held",
    )
    ap.add_argument(
        "--mfma-allow",
        default="",
        metavar="WHY",
        help="pack it though mfma-hazard holds it, the reason in TREE_INFO",
    )
    args = ap.parse_args(argv)
    known = subprocess.run(
        ["git", "-C", str(args.repo), "rev-parse", "-q", "--verify", f"{args.base}^{{commit}}"],
        capture_output=True,
    )
    if known.returncode:
        ap.error(f"--base {args.base} is not in {args.repo}: give the ref that serves today (fetch it first)")
    scan = {
        "base": args.base,
        "python": args.hazard_python,
        "path": args.hazard_path,
        "allow": args.mfma_allow,
        "mode": args.mfma_mode,
    }
    md5 = pack(args.repo.resolve(), args.ref, args.out, args.harness_repo, args.harness_ref, scan)
    print(f"{args.out} md5 {md5} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0
