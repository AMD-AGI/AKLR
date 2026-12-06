"""The schemas a request can mean, at `<op_dir>/impls/<language>/<name>/<file>.json`.

Run at the repository root.

`targets.py list --commit <main SHA> [--schema <path or name>...] [--kind kernel-less|with-kernel|any]
[--op <op>...] [--model <model>...] [--backend <language>...] [--order path|gap|calls] [--min-gap-us <n>]`
prints `{commit, targets, skipped}`. A target is `{path, name, op, backend, has_kernel, schema_sha256,
models, calls}`, with `gap_us` and its per-workload `gaps` where the schema has a kernel and a roofline
formula: the microseconds its workloads' published times, or the baseline's where faster, are over the
roofline's (roofline.py), each times the calls of the named models (model_calls.py; of every model when
none is named), summed over the workloads at least `--min-gap-us` over.

Without `--schema` every schema file under aklr/plugins/aiter/provider is read and filtered; a schema
whose workloads are all served by a sibling's kernel is not kernel-less and is left out; one with some of them
served has `served`, those Points' axes. With it, only
the named ones are read (a name is the schema's directory name), and a filter that drops one is reported
in `skipped` with its reason. `--order path` (default) sorts by path; `gap` puts the kernel-less first,
then the most `gap_us` first; `calls` the most called first. The models' call tables are this checkout's.
Exit 2: error.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I imports no sibling module otherwise
from model_calls import ModelCalls  # noqa: E402
from roofline import Roofline  # noqa: E402

OPS = PurePosixPath("aklr/plugins/aiter/provider")


def git(*args, stdin=None):
    return subprocess.run(["git", *args], input=stdin, capture_output=True, check=True).stdout


def workload_key(workload):
    """What a workload is, without what was measured on it (accuracy, speedup)."""
    return json.dumps({k: workload.get(k) for k in ("axes", "scalars")}, sort_keys=True)


def is_schema_path(path):
    parts = PurePosixPath(path).parts
    return len(parts) >= 5 and parts[-4] == "impls" and path.endswith(".json")


def blobs_at(commit, paths):
    """Contents of each path at the commit, None when it is missing there."""
    batch = git("cat-file", "--batch", stdin="".join(f"{commit}:{p}\n" for p in paths).encode())
    blobs, at = {}, 0
    for path in paths:
        header_end = batch.index(b"\n", at)
        header = batch[at:header_end].split()
        if header[-1] == b"missing":
            blobs[path], at = None, header_end + 1
            continue
        size = int(header[2])
        blobs[path] = batch[header_end + 1 : header_end + 1 + size]
        at = header_end + 1 + size + 1
    return blobs


def listed(commit, named=(), kind="any", ops=(), models=(), backends=(), order="path", min_gap_us=0.0):
    tree = [
        path
        for path in git("ls-tree", "-r", "--name-only", commit, "--", str(OPS)).decode().splitlines()
        if is_schema_path(path)
    ]
    skipped, wanted = [], tree
    if named:
        wanted = []
        for name in named:
            found = (
                [name] if is_schema_path(name) else [p for p in tree if PurePosixPath(p).parts[-2] == name]
            )
            if not found:
                skipped.append({"path": name, "reason": "no schema of this name at this commit"})
            wanted += [path for path in found if path not in wanted]
    blobs = blobs_at(commit, sorted(set(tree) | set(wanted)))
    # The workloads a kernel already serves, by schema directory (one name and language).
    served = {}
    for path, blob in blobs.items():
        try:
            schema = json.loads(blob)
            if schema["kernel"]["sources"]:
                served.setdefault(PurePosixPath(path).parent, set()).update(
                    workload_key(w) for w in schema["workloads"]
                )
        except (ValueError, TypeError, KeyError, AttributeError):
            continue  # No kernel, or unreadable: it serves nothing.
    calls, roofline, targets = ModelCalls.load("HEAD"), Roofline(), []

    def skip(path, reason):
        # A scan reports nothing for what its filters leave out: only a named schema is owed a reason.
        if named:
            skipped.append({"path": path, "reason": reason})

    for path in wanted:
        blob, parts = blobs.get(path), PurePosixPath(path).parts
        if blob is None:
            skipped.append({"path": path, "reason": "missing at this commit"})
            continue
        try:
            schema = json.loads(blob)
            kernel = schema.get("kernel") or {}
            backend = kernel.get("language") or parts[-3]
            workloads = schema.get("workloads") or []
        except (ValueError, AttributeError):
            # One unreadable file on main must not hide every other target.
            skipped.append({"path": path, "reason": "not a schema: a JSON object whose kernel is an object"})
            continue
        op_dir = PurePosixPath(path).parents[3]
        entry = {
            "path": path,
            "name": parts[-2],
            "op": op_dir.name if op_dir.parent == OPS else None,
            "backend": backend,
            "has_kernel": bool(kernel.get("sources")),
            "schema_sha256": hashlib.sha256(blob).hexdigest(),
        }
        if not entry["has_kernel"]:
            siblings = served.get(PurePosixPath(path).parent, set())
            keys = {workload_key(w) for w in workloads if isinstance(w, dict)}
            if keys and keys <= siblings and not named:
                continue  # Every workload is served by a sibling's kernel.
            # The Points a sibling's kernel serves: a kernel for one of them is measured against that kernel.
            taken = [w.get("axes") for w in workloads if isinstance(w, dict) and workload_key(w) in siblings]
            if taken:
                entry["served"] = taken
        if kind != "any" and entry["has_kernel"] != (kind == "with-kernel"):
            skip(path, f"not {kind}")
            continue
        if ops and entry["op"] not in ops:
            skip(path, "op not asked for")
            continue
        if backends and backend not in backends:
            skip(path, "language not asked for")
            continue
        callers = calls.callers(entry["name"])
        if models:
            callers = [model for model in callers if model in models]
            if not callers:
                skip(path, "no model asked for calls it")
                continue
        entry["models"] = callers
        entry["calls"] = sum(calls.calls(callers, entry["name"], w["axes"]) for w in workloads if "axes" in w)
        if entry["has_kernel"]:
            try:
                gaps = [
                    {
                        "axes": axes,
                        "gap_us": round(gap, 2),
                        "calls": calls.calls(callers, entry["name"], axes),
                    }
                    for axes, gap in roofline.gaps_us(schema)
                ]
                entry["gaps"] = gaps
                entry["gap_us"] = round(
                    sum(g["gap_us"] * g["calls"] for g in gaps if g["gap_us"] >= min_gap_us), 1
                )
            except (ValueError, KeyError, TypeError) as exc:
                entry["no_roofline"] = str(exc)
        targets.append(entry)
    if order == "gap":
        targets.sort(key=lambda t: (t["has_kernel"], -t.get("gap_us", 0.0), t["path"]))
    elif order == "calls":
        targets.sort(key=lambda t: (-t["calls"], t["path"]))
    else:
        targets.sort(key=lambda t: t["path"])
    return {"commit": commit, "targets": targets, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list the targets at a commit")
    listing.add_argument("--commit", required=True)
    listing.add_argument("--schema", nargs="+", default=[])
    listing.add_argument("--kind", choices=("kernel-less", "with-kernel", "any"), default="any")
    listing.add_argument("--op", nargs="+", default=[])
    listing.add_argument("--model", nargs="+", default=[])
    listing.add_argument("--backend", nargs="+", default=[])
    listing.add_argument("--order", choices=("path", "gap", "calls"), default="path")
    listing.add_argument("--min-gap-us", type=float, default=0.0)
    args = parser.parse_args()
    try:
        result = listed(
            args.commit,
            args.schema,
            args.kind,
            args.op,
            args.model,
            args.backend,
            args.order,
            args.min_gap_us,
        )
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    json.dump(result, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
