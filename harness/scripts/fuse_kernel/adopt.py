"""Turn a kernel variant into a schema file beside the committed one it came from (step 8 to step 9): a directory of
sources `sweep` made, or one edited by hand, run by opcheck and stress as `--kernel DIR`, becomes a file validate can
measure and serving can list.

    python3 -m fuse_kernel adopt --schema COMMITTED.json --kernel DIR --rows 8,16 [--axis n_tokens]
    python3 -m fuse_kernel adopt --schema COMMITTED.json --kernel DIR --workload n_seqs=2,n_tokens=10,n_slots=11

The new file is the committed one with the variant's sources and only the --rows workloads, unmeasured: validate
measures them, CI's bot writes the measurement, and the committed file is not touched and goes on serving its rows.
Its name is the one AKLR gives the schema (`relative_path()`: its scenario's directory and a uuid of what it holds),
and its text is what AKLR's parser dumps. A variant whose sources are the committed file's own is a listing: use
`relist`. Run with the checkout's `aklr` importable (PYTHONPATH=<checkout>); needs no GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

_AXES = ("m", "n_tokens", "n_rows", "batch", "n_requests")


def run(args) -> int:
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.contract.spec._sources import SourceFile

    registry = ContractRegistry.default()
    path = Path(args.schema)
    schema = registry.parse_schema(path.read_bytes(), str(path))
    kernel_dir = Path(args.kernel)
    sources = tuple(
        SourceFile(path=f.name, content=f.read_text())
        for f in sorted(kernel_dir.glob("*.py"))
        if f.name != "__init__.py"
    )
    if not sources:
        raise SystemExit(f"no .py sources in {kernel_dir}")
    entry = schema.kernel.entry_point
    if entry.split("::")[0] not in {s.path for s in sources}:
        raise SystemExit(
            f"{kernel_dir} has no {entry.split('::')[0]}, the committed file's entry point ({entry})"
        )
    kernel = schema.kernel.model_copy(update={"sources": sources})
    kernel.__dict__.pop("content_hash", None)  # cached on the committed kernel
    if kernel.content_hash == schema.kernel.content_hash:
        raise SystemExit(
            "the variant's sources are the committed file's own: a listing (fuse_kernel relist), not a new file"
        )
    template = schema.workloads[0]
    axis = args.axis or next((a for a in _AXES if a in template.axes), None)
    if axis is None or axis not in template.axes:
        raise SystemExit(f"name the row axis with --axis: {', '.join(template.axes)}")
    unmeasured = {"accuracy": None, "speedup": None, "microseconds": None}
    # a row the committed file lists keeps its axes; a new one changes the row axis alone where it is the only one
    # that varies. Where others vary with it (Kimi-K3's kda_core: n_seqs, n_tokens = 5 n_seqs, n_slots = n_tokens + 1),
    # copying them from another workload made a point outside the contract: give each such row's axes in full
    varying = [a for a, spec in json.loads(path.read_text())["axes"].items() if spec.get("type") == "var"]
    listed = {w.axes[axis]: w for w in schema.workloads}
    axes_of = []
    for r in [int(r) for r in str(args.rows or "").split(",") if r]:
        if r in listed:
            axes_of.append(dict(listed[r].axes))
        elif len(varying) <= 1:
            axes_of.append({**template.axes, axis: r})
        else:
            raise SystemExit(
                f"{axis}={r} is not listed and {', '.join(varying)} vary together: give its axes in full with "
                f"--workload {','.join(f'{a}=...' for a in varying)}"
            )
    for given in args.workload or []:
        values = dict(item.split("=", 1) for item in given.split(",") if "=" in item)
        if unknown := sorted(set(values) - set(template.axes)):
            raise SystemExit(
                f"--workload {given}: no axis {', '.join(unknown)}; the axes are {', '.join(template.axes)}"
            )
        if missing := [
            a for a in varying if a not in values
        ]:  # copied from the first workload: another shape
            raise SystemExit(f"--workload {given}: give {', '.join(missing)} too, the axes that vary")
        axes_of.append(
            {**template.axes, **{a: int(v) if v.lstrip("-").isdigit() else v for a, v in values.items()}}
        )
    if not axes_of:
        raise SystemExit("give --rows or --workload")
    workloads = tuple(template.model_copy(update={"axes": axes} | unmeasured) for axes in axes_of)
    fresh = schema.model_copy(update={"kernel": kernel, "workloads": workloads})
    op_dir = path.parents[3]  # <op>/impls/<language>/<scenario>/<uuid>.json
    target = op_dir / fresh.relative_path()
    if target.exists():
        print(f"{target} exists already: left alone")
        return 0
    # the committed text is what a parse of it dumps: once through the parser settles the order
    text = registry.parse_schema(fresh.schema_text().encode(), str(target)).schema_text()
    target.write_text(text)
    print(f"{axis} {[a.get(axis) for a in axes_of]} -> {target}")
    print(
        f"next: python -m aklr validate --base base --validators audit,bench {target} (both readings: alone, and "
        "after a copy of a costlier committed file saved as a new file)"
    )
    return 0
