"""Turn a listing audit into workload lists: add, to the kernel files the audit names, the rows they are right and
fast at but not listed for. Nothing is measured here: the added workloads carry no accuracy and no speedup, and
AKLR's CI measures them (a workload without a measurement is not served; the dispatcher then serves, per row, the
file with the highest speedup among those that list it).

    python3 -m fuse_kernel relist RECORDS.jsonl... [--root CHECKOUT] [--apply]

RECORDS are `opcheck --also all --json` files. For every scenario in them:
  gap     a row nothing lists, where a committed kernel is right and at least `--gap` (1.08) times the baseline on
          validate's clock: the row goes to the fastest such kernel's file
  better  a row whose listed kernel another committed kernel beats by 5% in a replay and by `--better` (3%) on
          validate's clock: the row goes to the faster kernel's file as well (the slower file keeps it)
Without --apply the plan is printed. With it each kernel gets a new file beside the committed one, holding the same
kernel and only the new rows, written with AKLR's own serializer: the committed file is not touched, keeps its
measurements and goes on serving its rows (a file's workloads are all measured or none, only CI's bot writes a
measurement, and a file's name hashes its workloads, so editing the committed file would unlist its rows until
the bot has run).
Run from anywhere with the checkout's `aklr` importable (PYTHONPATH=<checkout>); needs no GPU.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .opcheck import by_row, listing, slower_listed, wrong_listed


def plan(records, gap: float = 1.08, better: float = 0.03):
    """{(scenario, kernel file's first eight characters): {row: (axes, why)}} from audit records."""
    wanted = defaultdict(dict)
    by_scenario = defaultdict(list)
    for record in records:
        by_scenario[record["scenario"]].append(record)
    for scenario, rows in sorted(by_scenario.items()):
        # a record without its axes (an audit older than the field) can only stand for a one-axis workload
        # the rows a listing reads (not --set's points); a settled record of a dead process may carry no axis
        axes = {
            row: r.get("axes") or {r["axis"]: row}
            for row, found in by_row(rows).items()
            for r in found
            if r.get("axes") or r.get("axis")
        }
        gaps, faster = listing(rows, min_speedup=gap)
        for g in gaps:
            wanted[scenario, g["kernel"]][g["row"]] = (
                axes[g["row"]],
                f"unlisted: {g['validate']:.2f}x validate, {g['replay']:.2f}x replay, {g['saved_us']:.1f} us a call",
            )
        for b in faster:
            if b["kernel_us"][0] <= b["listed_us"][0] * (1 - better):
                wanted[scenario, b["kernel"]][b["row"]] = (
                    axes[b["row"]],
                    f"beats the listed {b['listed']}: {b['kernel_us'][0]:.1f} / {b['kernel_us'][1]:.1f} us against "
                    f"{b['listed_us'][0]:.1f} / {b['listed_us'][1]:.1f}, {b['saved_us']:.1f} us a call",
                )
    return wanted


_INPUT_BOUND = ("moe", "expert", "topk", "top_k", "router", "routing", "sparse", "indexer")


def _input_bound(scenario: str, raw: dict) -> bool:
    """Whether a kernel's time follows its inputs' values, not their shapes: the experts a routing reads, a top-k's
    data, a sparse attention's indices. A contract's sampled inputs price it wrong (uniform routing reads more
    experts than a request's verify tokens share)."""
    text = " ".join([scenario, raw.get("contract_id", ""), raw.get("op_type", "")]).lower()
    return any(word in text for word in _INPUT_BOUND)


def find(root: Path, scenario: str, stem: str) -> Path | None:
    """The kernel file of a scenario whose name starts with `stem`, in any language."""
    found = sorted(root.glob(f"aklr/plugins/**/impls/*/{scenario}/{stem}*.json"))
    return found[0] if len(found) == 1 else None


def apply(root: Path, wanted, write: bool, served: dict | None = None) -> list[str]:
    """Print the plan; with `write`, rewrite each file with its added workloads at its new name. Returns the lines."""
    lines = []
    registry = None
    served = served or {}  # {(scenario, row): True} where the audit timed serving's captured inputs
    for (scenario, stem), rows in sorted(wanted.items()):
        path = find(root, scenario, stem)
        if path is None:
            lines.append(f"{scenario} {stem}: no such kernel file under {root}: skipped")
            continue
        raw = json.loads(path.read_text())
        listed = {json.dumps(w["axes"], sort_keys=True) for w in raw["workloads"]}
        new = {row: axes for row, (axes, _) in rows.items() if json.dumps(axes, sort_keys=True) not in listed}
        lines.append(f"{path.relative_to(root)}: +{len(new)} rows {sorted(new)}")
        lines += [f"    {row}: {why}" for row, (_, why) in sorted(rows.items()) if row in new]
        if _input_bound(scenario, raw) and not all(served.get((scenario, row)) for row in new):
            lines.append(
                "    (!) a kernel whose speed follows its inputs' values (routing, top-k, lengths): the audit timed "
                "the contract's inputs, not serving's. Not written: audit it with opcheck --inputs (captured "
                "served calls) or prove each row in a served arm first "
                "(DeepSeek-V4.1's MoE read 1.14-1.18x here and made the decode step 15% slower at 48 rows)"
            )
            continue
        if not write or not new:
            continue
        if registry is None:
            from aklr.core.contract.registry import ContractRegistry

            registry = ContractRegistry.default()
        schema = registry.parse_schema(path.read_bytes(), str(path))
        template = schema.workloads[0]
        unmeasured = {"accuracy": None, "speedup": None, "microseconds": None}
        fitting = {row: axes for row, axes in new.items() if set(axes) == set(template.axes)}
        if len(fitting) < len(new):
            lines.append(
                f"    left out (the record does not carry the workload's axes): {sorted(set(new) - set(fitting))}"
            )
        if not fitting:
            continue
        new = fitting
        added = tuple(template.model_copy(update={"axes": new[row]} | unmeasured) for row in sorted(new))
        # a new file with the same kernel and only the new rows: the committed file keeps its measurements and
        # goes on serving its rows, and the new one is measured by CI (a file's workloads are all measured or
        # none, and only CI's bot writes a measurement)
        fresh = schema.model_copy(update={"workloads": added})
        op_dir = path.parents[3]  # <op>/impls/<language>/<scenario>/<uuid>.json
        try:
            target = op_dir / fresh.relative_path()
            if target.exists():
                lines.append(f"    {target.relative_to(root)} exists already: left alone")
                continue
            # the committed text is what a parse of it dumps: once through the parser settles the order
            text = registry.parse_schema(fresh.schema_text().encode(), str(target)).schema_text()
        except Exception as error:  # noqa: BLE001 -- one file's rows outside its contract do not stop the rest
            lines.append(f"    not written: {type(error).__name__}: {str(error)[:160]}")
            continue
        target.write_text(text)
        lines.append(f"    -> {target.relative_to(root)}")
    return lines


def run(args) -> int:
    from .opcheck import settle

    records = settle(
        [json.loads(line) for path in args.records for line in path.read_text().splitlines() if line]
    )
    wanted = plan(records, args.gap, args.better)
    served = {(r["scenario"], r["row"]): True for r in records if r.get("inputs") == "served"}
    lines = apply(Path(args.root), wanted, args.apply, served)
    scenarios = defaultdict(list)
    for record in records:
        scenarios[record["scenario"]].append(record)
    for scenario, found in sorted(
        scenarios.items()
    ):  # left alone: which kernel serves there is a person's call
        for row, kernel, ratio, _ in slower_listed(found):
            lines.append(
                f"    (!) {scenario} row {row}: the listed kernel {kernel} is {ratio:.2f}x the baseline on serving's "
                "inputs: not unlisted here (a person's call: drop the row from its file, or fix the kernel)"
            )
        for row, kernel, check in wrong_listed(found):
            lines.append(
                f"    (!) {scenario} row {row}: the listed kernel {kernel} is not right ({check}): not moved, fix it first"
            )
    print("\n".join(lines))
    rows = sum(len(v) for v in wanted.values())
    print(
        f"{rows} rows for {len(wanted)} kernel files"
        + ("" if args.apply else " (plan only: --apply writes them)")
    )
    return 0
