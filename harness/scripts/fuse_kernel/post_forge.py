"""The step after a forge: the tree a branch's new kernel is served from, and its validate on a card.

  fuse_kernel post-forge schemas  --repo DIR --base REF --branch REF
  fuse_kernel post-forge tree     --repo DIR --base REF --branch REF [--branch REF ...] [--merge REF ...] --name NAME
                                  --out DIR [--harness-ref REF] [--main-base REF] [--no-checks] [--no-pack]
  fuse_kernel post-forge validate --tree TGZ --schemas FILE --work DIR --out DIR --gpu N[,N...] --image IMAGE
                                  --recipe JSON [--side PATH,...] [--extra FILE,...] [--also PATH,...]
                                  [--start-kernel DIR] [--jit-seed DIR | --cold-jit] [--measured-base TGZ]

``schemas``: the impl schema files a branch adds or changes since it left the tree it is merged into: three dots
(``base...branch``), the branch's own commits. Two dots would read a tree that moved on past the branch as the branch's
change: a branch behind the tree (a PR's head a milestone after its tree) lists the tree's newer copy of every schema
the tree changed since. A branch that adds none is refused by name.

``tree``: a worktree of ``--base`` with each ``--branch`` merged in (``--no-ff``, in the order given) and then each
``--merge`` ref (a ref with no schema of its own: a fix, a tool), by the repository's own git identity; the branches'
schemas listed (``tree_NAME.schemas``: ``<branch> <path>`` a line), audited against ``--base`` and the export map
checked, the tree packed with ``pack-tree`` (``tree_NAME.tgz``, the skill's harness at ``--harness-ref`` laid over it)
and its commit and tarball md5 named in ``tree_NAME.info``. A merge that conflicts stops (exit 1) naming the ref and
the files. The commit stays local, kept by ``refs/post-forge/NAME``; nothing goes to a remote. The worktree is
``<out>/wt``, replaced by the next run of the same name.

``validate``: ``fuse_kernel post-forge validate --help`` says each option and what it leaves in ``--out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

IMPL = re.compile(r"/impls/.*\.json$")


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=check)


def branch_schemas(repo: Path, base: str, branch: str) -> list[str]:
    """The impl schema files ``branch`` added or changed since it left ``base``, sorted: three dots, so what ``base`` did
    after the branch forked is not the branch's."""
    done = _git(repo, "diff", "--name-only", "--diff-filter=AM", f"{base}...{branch}")
    return sorted(path for path in done.stdout.splitlines() if IMPL.search(path))


def _schemas(args: argparse.Namespace) -> int:
    paths = branch_schemas(args.repo, args.base, args.branch)
    if not paths:
        print(f"post-forge: {args.branch} adds no impl schema over {args.base}", file=sys.stderr)
        return 2
    print("\n".join(paths))
    return 0


def _merge(worktree: Path, ref: str, message: str) -> str | None:
    """Merge ``ref`` into the worktree's HEAD; the files in conflict, or None."""
    done = _git(worktree, "merge", "--no-ff", "-q", "-m", message, ref, check=False)
    if done.returncode == 0:
        return None
    conflicted = _git(worktree, "diff", "--name-only", "--diff-filter=U").stdout.split()
    _git(worktree, "merge", "--abort", check=False)
    return " ".join(conflicted) or done.stderr.strip()[:200]


def _checks(worktree: Path, repo: Path, base: str, paths: list[str]) -> str:
    """The schemas audited against ``base`` and the export map checked, on the CPU; "" or what failed."""
    env = {**os.environ, "PYTHONPATH": f"{worktree}:{repo / 'harness' / 'scripts'}"}
    audit = subprocess.run(
        [sys.executable, "-m", "aklr", "validate", "--validators", "audit", "--base", base, *paths],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if audit.returncode:
        return "audit: " + " ".join((audit.stdout + audit.stderr).strip().splitlines()[-3:])
    export = subprocess.run(
        [sys.executable, "-m", "aklr", "export", "check"],
        cwd=worktree,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    return (
        "export check: " + " ".join((export.stdout + export.stderr).strip().splitlines()[-3:])
        if export.returncode
        else ""
    )


def _tree(args: argparse.Namespace) -> int:
    repo, name, out = args.repo, args.name, args.out
    branches = args.branch
    own = {}
    for branch in branches:
        own[branch] = branch_schemas(repo, args.base, branch)
        if not own[branch]:
            print(f"post-forge: {branch} adds no impl schema over {args.base}", file=sys.stderr)
            return 2
    out.mkdir(parents=True, exist_ok=True)
    worktree = out / "wt"
    _git(repo, "worktree", "remove", "--force", str(worktree), check=False)
    shutil.rmtree(worktree, ignore_errors=True)
    _git(repo, "worktree", "prune")
    _git(repo, "worktree", "add", "--detach", "-q", str(worktree), args.base)
    for ref in [*branches, *args.merge]:
        conflicted = _merge(worktree, ref, f"Merge {ref} into the {name} tree")
        if conflicted is not None:
            print(f"post-forge: merging {ref} stopped: {conflicted}", file=sys.stderr)
            return 1
        print(f"post-forge {name}: merged {ref} {_git(repo, 'rev-parse', '--short', ref).stdout.strip()}")
    commit = _git(worktree, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "update-ref", f"refs/post-forge/{name}", commit)
    lines = [f"{branch} {path}" for branch in branches for path in own[branch]]
    (out / f"tree_{name}.schemas").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not args.no_checks:
        failed = _checks(worktree, repo, args.base, [line.split(" ", 1)[1] for line in lines])
        if failed:
            print(f"post-forge {name}: {failed}", file=sys.stderr)
            return 1
        print(f"post-forge {name}: audit ({len(lines)} schemas) and export check passed")
    info = [
        f"{name}: branches {' '.join(branches)}" + (f", merged {' '.join(args.merge)}" if args.merge else "")
    ]
    info.append(f"base {args.base}; commit {commit}; harness {args.harness_ref or 'the tree its own'}")
    if not args.no_pack:
        from . import pack_tree

        tarball = out / f"tree_{name}.tgz"
        argv = ["--repo", str(repo), "--ref", commit, "--out", str(tarball)]
        if args.harness_ref:
            argv += ["--harness-repo", str(repo), "--harness-ref", args.harness_ref]
        if args.main_base:
            argv += ["--base", args.main_base]
        for flag, value in (
            ("--hazard-python", args.hazard_python),
            ("--hazard-path", args.hazard_path),
            ("--mfma-mode", args.mfma_mode),
            ("--mfma-allow", args.mfma_allow),
        ):  # pack-tree's mfma-hazard scan: its own defaults where none is given
            if value:
                argv += [flag, value]
        code = pack_tree.main(argv)
        if code:
            return code
        info.append(f"tree_{name}.tgz md5 {hashlib.md5(tarball.read_bytes()).hexdigest()[:8]}")
    (out / f"tree_{name}.info").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join(info))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fuse_kernel post-forge",
        description=__doc__.split("\n\n")[0],
        epilog="validate (a tree's new schemas on a card) has its own options: fuse_kernel post-forge validate --help",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("schemas", help="the impl schema files a branch adds or changes over the tree")
    s.add_argument("--repo", type=Path, required=True)
    s.add_argument("--base", required=True)
    s.add_argument("--branch", required=True)
    t = sub.add_parser("tree", help="the branches merged into the base tree, audited and packed")
    t.add_argument("--repo", type=Path, required=True)
    t.add_argument("--base", required=True, help="the tree the branches are merged into")
    t.add_argument(
        "--branch", action="append", required=True, help="a branch with schemas of its own (repeat it)"
    )
    t.add_argument(
        "--merge", action="append", default=[], help="a ref merged after the branches, none of its own"
    )
    t.add_argument("--name", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--harness-ref", default="", help="the skill's harness laid over the tree (pack-tree's)")
    t.add_argument("--main-base", default="", help="what serves today, for pack-tree's mfma-hazard scan")
    t.add_argument(
        "--hazard-python",
        default="",
        help="pack-tree's: the Python mfma-hazard compiles with (FlyDSL, torch)",
    )
    t.add_argument(
        "--hazard-path", default="", help="pack-tree's: after the tree on mfma-hazard's PYTHONPATH"
    )
    t.add_argument("--mfma-mode", default="", help="pack-tree's: gate (its default) or log")
    t.add_argument(
        "--mfma-allow", default="", help="pack-tree's: pack it though mfma-hazard holds it, the reason kept"
    )
    t.add_argument("--no-checks", action="store_true", help="skip the audit and the export check")
    t.add_argument("--no-pack", action="store_true", help="stop before pack-tree")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["validate"]:
        return validate_main(argv[1:])
    args = _parser().parse_args(argv)
    return _schemas(args) if args.command == "schemas" else _tree(args)


VALIDATE_DOC = """validate: aklr validate (audit, bench) of a post-forge tree's new schemas on one card (or several, for an op of several
ranks) in a box from the serving image, under gpulock; the box and the runs are gpu_task.sh's (the tree's own).

- ``--side PATH,...``: schema files of the tree, the served impl, validated in the same run beside the new ones.
- ``--extra FILE,...``: schema files on the host, the forge's start, copied into the first new schema's impl directory
  of this run's unpacked tree alone (never into the tarball, never committed) and validated in the same run. Each is
  timed against the contract's baseline, so the ratios between the new, the served and the start are one round's.
- ``--also PATH,...``: after validate, ``opcheck`` of each new schema with these beside it (``--also``), its gain read
  against the first (``--start``, opcheck's name for an ``--also`` file: the stem's first 8 characters), on cold
  copies, one task and lock a schema; ``--start-kernel DIR`` times the forge's start kernel beside them too.
  opcheck times one process: not for an op of several ranks, whose ratios come from validate's own round.
- ``--jit-seed DIR``: AITER's compiled modules for the box (gpu_task.sh's: copied into the box's JIT cache before its
  install, never over a module there); ``--cold-jit`` accepts the compile instead. With neither, the box's own rule
  (a stack AITER with no compiled module stops before it starts) decides.
- ``--framework`` (vllm here; ``gpu_task.sh box`` itself defaults to sglang), ``--name`` (the box's name, and the name of
  ``measured_<name>.tgz``), ``--ro`` and ``--memory`` (the box's read-only mounts and host memory cap), ``--minutes``
  (25: the validate's lock, at most) and ``--gpu-task`` (another gpu_task.sh than the tree's). The image is always
  pulled where the node has none (``box --pull``).
- ``--measured-base TGZ``: a milestone's measured copies; the new schemas' measured copies are laid over them into
  ``measured_<name>.tgz`` (the served impl's and the start's are not).

Out, in ``--out``: STATUS (a line a step, ending VALIDATE_OVER), report.md and the measured schemas (``val/aklr_validation/``),
measured.txt (each schema's workloads: accuracy, speedup, microseconds), opcheck logs and opcheck.jsonl with --also.
Exit 0; 2 for a file or setting it cannot use; 1 for a box that did not start; 3 for a validate that failed (its
results are kept).
"""

CARDS = re.compile(r"^[0-7](,[0-7])*$")


def _validate_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fuse_kernel post-forge validate",
        description=VALIDATE_DOC,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--tree", type=Path, required=True, help="the post-forge tree's tarball (tree --name N's)")
    p.add_argument("--schemas", type=Path, required=True, help="its tree_NAME.schemas")
    p.add_argument(
        "--work", type=Path, required=True, help="the box's work directory (mounted at the same path)"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--gpu", required=True, help="a card, or several comma-separated for an op of several ranks"
    )
    p.add_argument("--image", required=True)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--name", default="post_forge_validate", help="the box's name")
    p.add_argument("--framework", choices=("sglang", "vllm"), default="vllm")
    p.add_argument("--side", default="")
    p.add_argument("--extra", default="")
    p.add_argument("--also", default="")
    p.add_argument("--start-kernel", default="")
    p.add_argument("--jit-seed", default="")
    p.add_argument("--cold-jit", action="store_true")
    p.add_argument("--measured-base", type=Path)
    p.add_argument("--ro", default="", help="directories the box mounts read-only (gpu_task.sh box --ro)")
    p.add_argument("--memory", default="", help="the box's host memory cap (gpu_task.sh box --memory)")
    p.add_argument("--minutes", type=int, default=25, help="the validate's lock, at most")
    p.add_argument("--gpu-task", default="", help="gpu_task.sh (the tree's own by default)")
    return p


def _split(value: str) -> list[str]:
    return [part for part in value.split(",") if part]


def _stem8(path: str) -> str:
    return Path(path).stem[:8]


MEASURED = (
    Path("aklr_validation") / "schemas"
)  # where validate writes its measured copies, under the schema's path


def _measured_lines(kept: Path, paths: list[str]) -> list[str]:

    lines = []
    for path in paths:
        measured = kept / MEASURED / path
        if not measured.is_file():
            lines.append(f"{path}: no measured copy")
            continue
        for w in json.loads(measured.read_text(encoding="utf-8"))["workloads"]:
            lines.append(
                f"{Path(path).parent.name} {w['axes']}: accuracy {w.get('accuracy')} x{w.get('speedup')} "
                f"{w.get('microseconds')} us"
            )
    return lines


def _lay_over(base: Path, kept: Path, paths: list[str], out: Path) -> int:
    """``base``'s measured copies with each of ``paths``' measured copy of ``kept`` laid over: ``out``'s tarball."""

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with tarfile.open(base) as tar:
            try:
                tar.extractall(root, filter="data")
            except TypeError:  # an interpreter before the filters
                tar.extractall(root)
        laid = 0
        for path in paths:
            if (kept / MEASURED / path).is_file():
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(kept / MEASURED / path, root / path)
                laid += 1
        if laid:
            partial = out.with_name(out.name + ".part")
            with tarfile.open(partial, "w:gz") as tar:
                for entry in sorted(root.iterdir()):
                    tar.add(entry, arcname=entry.name)
            partial.replace(out)
    return laid


def validate_main(argv: list[str]) -> int:

    args = _validate_parser().parse_args(argv)
    out, work = args.out, args.work
    out.mkdir(parents=True, exist_ok=True)
    (work / "logs").mkdir(parents=True, exist_ok=True)

    def say(message: str) -> None:
        with (out / "STATUS").open("a", encoding="utf-8") as status:
            status.write(
                f"{time.strftime('%m-%d %H:%M:%S')} {socket.gethostname().split('.')[0]} {message}\n"
            )

    def stop(message: str, code: int) -> int:
        say(message)
        say("VALIDATE_OVER")
        print(f"post-forge validate: {message}", file=sys.stderr)
        return code

    if not CARDS.match(args.gpu):
        return stop(f"--gpu is a card 0-7, or several comma-separated: {args.gpu}", 2)
    if args.jit_seed and args.cold_jit:
        return stop("--jit-seed and --cold-jit together: seed the box or accept the compile, not both", 2)
    for label, path in (("--tree", args.tree), ("--schemas", args.schemas), ("--recipe", args.recipe)):
        if not path.is_file():
            return stop(f"{label}: no {path}", 2)
    new = [line.split()[-1] for line in args.schemas.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not new:
        return stop(f"{args.schemas} lists no schema", 2)
    tree = work / "T"
    shutil.rmtree(tree, ignore_errors=True)
    tree.mkdir(parents=True)

    with tarfile.open(args.tree) as tar:
        try:
            tar.extractall(tree, filter="data")
        except TypeError:
            tar.extractall(tree)
    for path in new:
        if not (tree / path).is_file():
            return stop(f"the tree has no {path}", 2)
    run_these = list(new)
    for path in _split(args.side):
        if not (tree / path).is_file():
            return stop(f"--side: the tree has no {path}", 2)
        run_these.append(path)
    for file in _split(args.extra):
        if not Path(file).is_file():
            return stop(f"--extra: no {file}", 2)
        directory = Path(new[0]).parent
        shutil.copyfile(file, tree / directory / Path(file).name)
        run_these.append(f"{directory}/{Path(file).name}")
    if len(run_these) > len(new):
        say(f"validate beside the new: {' '.join(run_these[len(new) :])}")
    say(
        f"begin: card {args.gpu}; {len(new)} schema(s); tree md5 {hashlib.md5(args.tree.read_bytes()).hexdigest()[:8]}"
    )
    gpu_task = args.gpu_task or str(tree / "harness" / "scripts" / "fuse_kernel" / "gpu_task.sh")
    if not Path(gpu_task).is_file():
        return stop(f"no gpu_task.sh at {gpu_task}", 2)

    def task(*words: str, cwd: Path | None = None, log: Path | None = None) -> int:
        with (log or (work / "logs" / "post_forge.out")).open("a") as sink:
            return subprocess.run(
                ["bash", gpu_task, *words], cwd=cwd, stdout=sink, stderr=subprocess.STDOUT, check=False
            ).returncode

    def remove_box() -> None:
        if shutil.which("docker"):
            subprocess.run(["docker", "rm", "-f", args.name], capture_output=True, check=False)
            say(f"box removed: {args.name}")

    box = ["box", "--name", args.name, "--work", str(work), "--gpu", args.gpu, "--tree", str(tree)]
    box += ["--recipe", str(args.recipe), "--framework", args.framework, "--new", ",".join(new)]
    box += ["--image", args.image, "--pull"]
    box += ["--ro", args.ro] if args.ro else []
    box += ["--memory", args.memory] if args.memory else []
    box += ["--jit-seed", args.jit_seed] if args.jit_seed else (["--cold-jit"] if args.cold_jit else [])
    rc = task(*box, log=work / "logs" / "box.log")
    say(f"box rc={rc}")
    if rc:
        remove_box()
        return stop("the box did not start (logs/box.log in the work directory)", 1)
    code = 0
    run_args = [
        "--name",
        args.name,
        "--work",
        str(work),
        "--gpu",
        args.gpu,
        "--tree",
        str(tree),
        "--recipe",
        str(args.recipe),
    ]
    rc = task(
        "run", *run_args, "--tag", "val", "--minutes", str(args.minutes), "--wait", "--",
        "python3", "-m", "aklr", "validate", "--base", "base", "--validators", "audit,bench", *run_these,
        cwd=tree, log=out / "val.run.out",
    )  # fmt: skip
    kept = out / "val"
    shutil.rmtree(kept, ignore_errors=True)
    task(
        "keep", "--work", str(work), "--tag", "val", "--tree", str(tree), "--to", str(kept)
    )  # the tree's own paths
    report = kept / "aklr_validation" / "report.md"
    headline = (
        next((x for x in report.read_text().splitlines() if x.startswith("## AKLR validation")), "")
        if report.is_file()
        else ""
    )
    say(f"validate rc={rc}: {headline}")
    if rc:
        code = 3
    also = _split(args.also)
    if also:
        (work / "opcheck.jsonl").unlink(missing_ok=True)
        for n, path in enumerate(new):
            command = ["python3", "-m", "fuse_kernel", "opcheck", "--schema", path, "--also", ",".join(also)]
            command += ["--kernel", args.start_kernel] if args.start_kernel else []
            command += [
                "--start",
                _stem8(also[0]),
                "--cold",
                "--cold-min-mb",
                "1",
                "--repeat",
                "2",
                "--json",
                str(work / "opcheck.jsonl"),
            ]
            orc = task(
                "run", *run_args, "--tag", f"opc{n}", "--minutes", "20", "--wait", "--", *command, cwd=tree
            )
            log = work / "logs" / f"opc{n}.log"
            if log.is_file():
                shutil.copyfile(log, out / f"opcheck_{n}.log")
            say(f"opcheck {Path(path).parent.name} against {Path(also[0]).name} rc={orc}")
        if (work / "opcheck.jsonl").is_file():
            shutil.copyfile(work / "opcheck.jsonl", out / "opcheck.jsonl")
    lines = _measured_lines(kept, run_these)
    (out / "measured.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    say(f"measured: {'; '.join(lines)[:900]}")
    if args.measured_base:
        laid = _lay_over(args.measured_base, kept, new, out / f"measured_{args.name}.tgz")
        say(f"measured_{args.name}.tgz: {laid} measured copies laid over {args.measured_base.name}")
    remove_box()
    say("VALIDATE_OVER")
    return code


if __name__ == "__main__":
    sys.exit(main())
