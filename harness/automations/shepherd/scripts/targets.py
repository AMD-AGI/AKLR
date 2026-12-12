import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import PurePosixPath

OPS = PurePosixPath("aklr/plugins/aiter/provider")


def git(*args, stdin=None):
    return subprocess.run(["git", *args], input=stdin, capture_output=True, check=True).stdout


def workload_key(workload):
    return json.dumps({k: workload.get(k) for k in ("axes", "scalars")}, sort_keys=True)


def is_schema_path(path):
    parts = PurePosixPath(path).parts
    return len(parts) >= 5 and parts[-4] == "impls" and path.endswith(".json")


def blobs_at(commit, paths):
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


def listed(commit, named=(), kind="any", ops=(), backends=()):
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
    served = {}
    for path, blob in blobs.items():
        try:
            schema = json.loads(blob)
            if schema["kernel"]["sources"]:
                served.setdefault(PurePosixPath(path).parent, set()).update(
                    workload_key(w) for w in schema["workloads"]
                )
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    targets = []

    def skip(path, reason):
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
                continue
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
        targets.append(entry)
    targets.sort(key=lambda t: t["path"])
    return {"commit": commit, "targets": targets, "skipped": skipped}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list the targets at a commit")
    listing.add_argument("--commit", required=True)
    listing.add_argument("--schema", nargs="+", default=[])
    listing.add_argument("--kind", choices=("kernel-less", "with-kernel", "any"), default="any")
    listing.add_argument("--op", nargs="+", default=[])
    listing.add_argument("--backend", nargs="+", default=[])
    args = parser.parse_args()
    try:
        result = listed(args.commit, args.schema, args.kind, args.op, args.backend)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    json.dump(result, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
