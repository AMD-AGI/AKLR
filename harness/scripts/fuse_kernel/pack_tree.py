"""A milestone's tree for a node, as one tarball, checked before it leaves: the tree a branch holds and the skill's
tools in it.

  fuse_kernel pack-tree --repo DIR --ref REF [--harness-repo DIR] [--harness-ref REF] --out FILE.tgz

The tree is `ref`'s, taken whole with git archive (no .git: `gpu_task.sh box` makes it a repository of one commit).
The skill's tools run on the node from the tree (`gpu_task.sh`, `pair.sh`, `serve_trace.sh`, `route-check`), and a
branch of main has none of them: `--harness-ref` lays that ref's `harness/` over the tree (from `--harness-repo`,
else `--repo`). The tree is then checked: the tools a node runs are there, and `python -m fuse_kernel route-check
--help` imports from it; a tree that fails is not written (exit 2), and says which ref to give. TREE_INFO at its root
names both refs and their commits; the tarball's md5 is printed, for the node's script to check. MiniMax-M3.1's
second milestone tree, archived from a branch of main without the skill's harness, would have stopped at its pod's
first step.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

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


def pack(repo: Path, ref: str, out: Path, harness_repo: Path | None = None, harness_ref: str = "") -> str:
    """The tarball at `out` (see the module's doc); its md5. Raises SystemExit(2) on a tree a node would fail."""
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
    args = ap.parse_args(argv)
    md5 = pack(args.repo.resolve(), args.ref, args.out, args.harness_repo, args.harness_ref)
    print(f"{args.out} md5 {md5} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0
