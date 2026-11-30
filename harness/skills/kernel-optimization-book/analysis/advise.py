#!/usr/bin/env python3
"""What the book knows about one task, by its shapes: run this before planning or writing a kernel.

    python analysis/advise.py <schema.json> [--times times.json] [--top 5]

Prints, for the op and workloads of an AKLR schema:

1. the lower bound of each workload and which term sets it (`roofline.py`), with attainment when ``--times``
   gives measured times: where the headroom is, and of which kind (bytes, compute, launches);
2. the delivered kernels of the same op nearest to this shape, nearest first: what to read for a starting
   structure, and what differs from this task (a kernel tuned at another shape carries that shape's constants);
3. the comparisons measured near this shape, by the decision they inform (`checks/maps/points.jsonl`): which
   structure won at which shape, by how much, and the test case that shows it. A decision measured only far from
   this task is listed as open: one to measure, not to take from a page.

Distances are in octaves: the sum over the axes two shapes share of |log2 of their ratio|.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOK = HERE.parent
sys.path.insert(0, str(HERE))
import roofline  # noqa: E402


def repository_root() -> Path:
    for folder in BOOK.parents:
        if (folder / "aklr" / "plugins").is_dir():
            return folder
    raise SystemExit("no AKLR repository above the book: pass a schema of a checked-out AKLR")


def octaves(a: dict, b: dict) -> float:
    """Distance between two places over the numeric axes both have; inf when they share none."""
    def positive(value) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0

    shared = [name for name in a if name in b and positive(a[name]) and positive(b[name])]
    if not shared:
        return math.inf
    return sum(abs(math.log2(a[name] / b[name])) for name in shared)


def constant_axes(raw: dict) -> dict:
    return {name: axis["value"] for name, axis in raw.get("axes", {}).items() if axis.get("type") == "const"}


def named_axes(raw: dict) -> dict:
    """The constant axes a schema's name spells out (``inter_dim512``): the independent ones. A schema also carries
    axes derived from them (``inter_blocks``, ``gate_up_rows``), and a distance over all of them counts one difference
    several times. Every constant axis when the name spells none."""
    axes = constant_axes(raw)
    named = {name: value for name, value in axes.items() if f"{name}{value}" in raw.get("name", "")}
    return named or axes


def variant(raw: dict) -> str:
    """A schema's name without the axes it spells out: the variant of the op (``fused_moe_shuffled_16x16``)."""
    name = raw.get("name", "")
    for axis, value in constant_axes(raw).items():
        name = name.replace(f"_{axis}{value}", "")
    return name


def traits(raw: dict) -> dict:
    """What a kernel is written for beyond its axes: the attrs and each operand's dtype."""
    found = {f"attr {name}": value for name, value in raw.get("attrs", {}).items()}
    for group in ("inputs", "outputs"):
        for name, spec in raw.get(group, {}).items():
            found[f"{name} dtype"] = spec.get("dtype") if isinstance(spec, dict) else None
    return found


def workload_span(raw: dict) -> str:
    varying = [name for name, axis in raw.get("axes", {}).items() if axis.get("type") != "const"]
    if not varying or not raw.get("workloads"):
        return ""
    values = [workload["axes"].get(varying[0]) for workload in raw["workloads"]]
    numbers = [value for value in values if isinstance(value, (int, float))]
    return f"{varying[0]} {min(numbers)}..{max(numbers)} ({len(values)} workloads)" if numbers else varying[0]


def nearest_kernels(schema: dict, root: Path, top: int) -> list[tuple[float, dict, Path]]:
    """Delivered kernels of the schema's op, those of its own variant first, then by distance over the named axes."""
    mine = named_axes(schema)
    found = []
    for path in sorted(root.glob("aklr/**/impls/**/*.json")):
        try:
            raw = json.loads(path.read_text())
        except ValueError:
            continue
        if raw.get("contract_id") != schema["contract_id"] or not raw.get("kernel", {}).get("sources"):
            continue
        if raw.get("name") == schema.get("name"):
            continue
        found.append((octaves(mine, named_axes(raw)), raw, path))
    return sorted(found, key=lambda item: (variant(item[1]) != variant(schema), item[0]))[:top]


def nearest_points(places: list[dict], op: str) -> list[tuple[float, str, list[tuple[float, dict]]]]:
    """The measured comparisons of the op by decision: (distance of its nearest place to the task, decision, its
    places nearest first), decisions nearest first. Probe kernels are left out: `roofline.py` carries their floors."""
    file = BOOK / "checks" / "maps" / "points.jsonl"
    by_decision: dict[str, list[tuple[float, dict]]] = {}
    if not file.exists():
        return []
    for line in file.read_text().splitlines():
        point = json.loads(line)
        if point["op"] != op or not point.get("decision") or point["check"].startswith("checks/probe__"):
            continue
        distance = min(octaves(mine, point["place"]) for mine in places)
        by_decision.setdefault(point["decision"], []).append((distance, point))
    ranked = [(min(d for d, _ in items), name, sorted(items, key=lambda item: item[0]))
              for name, items in by_decision.items()]
    return sorted(ranked, key=lambda item: item[0])


def outcome(point: dict) -> str:
    """Who won a measured comparison and by how much, in words."""
    a, b = point["labels"]
    if point["winner"] == "tie":
        return f"no difference between \"{a}\" and \"{b}\""
    winner, loser = (a, b) if point["winner"] == "a" else (b, a)
    gain = point["ratio"] - 1 if point["winner"] == "a" else 1 / point["ratio"] - 1
    small = " (a small gap: it can differ by GPU, time it at your shape)" if gain < 0.05 else ""
    return f"\"{winner}\" {100 * gain:.1f}% faster than \"{loser}\"{small}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("schema", type=Path)
    parser.add_argument("--times", type=Path)
    parser.add_argument("--top", type=int, default=5, help="how many delivered kernels to list")
    parser.add_argument("--within", type=float, default=2.0, help="how near a measured place must be, in octaves")
    parser.add_argument("--decisions", type=int, default=20, help="how many decisions to list")
    args = parser.parse_args()
    schema = json.loads(args.schema.read_text())
    op = schema["contract_id"].split("@")[0]

    print(f"# {schema.get('name', args.schema.name)} ({schema['contract_id']})\n")
    print("## 1. The floor of each workload\n")
    sys.argv = [sys.argv[0], str(args.schema)] + (["--times", str(args.times)] if args.times else [])
    roofline.main()
    rows = roofline.bounds(args.schema)
    by_cause: dict[str, list[str]] = {}
    for row in rows:
        by_cause.setdefault(row["set_by"], []).append(row["workload"].split(",")[0])
    for cause, names in by_cause.items():
        print(f"- the floor is set by {cause} at: {', '.join(names)}")
    near = [row["workload"].split(",")[0] for row in rows if row["floor_us"] < roofline.KERNEL_US + 2.0]
    if near:
        print(f"- within 2 us of the timer's cost of one kernel ({roofline.KERNEL_US} us) at: {', '.join(near)}: there "
              "one launch is the whole budget; a second launch, or anything that delays the first load, costs as "
              "much as the work itself. The floor there is an estimate, not a bound (real kernels have read under "
              "it): do not stop on a workload for being near it. Time a kernel that only reads the call's bytes at "
              "your shape, and the fastest public kernel of the op on the same ruler (for a bf16 GEMM at small m, "
              "the column-strip kernel of cases/bf16_n2560_k5120_whole_k_strip.md and aiter's FlyDSL skinny kernel: "
              "gemm/small_m.md, scope), and judge against the faster of the two")

    print("\n## 2. Nearest delivered kernels of this op\n")
    root = repository_root()
    mine, mine_traits = named_axes(schema), traits(schema)
    for distance, raw, path in nearest_kernels(schema, root, args.top):
        differs = {name: value for name, value in named_axes(raw).items() if mine.get(name) != value}
        theirs = traits(raw)
        other = {name: theirs.get(name) for name in sorted(set(mine_traits) | set(theirs))
                 if mine_traits.get(name) != theirs.get(name)}
        notes = [f"axes: {differs}" if differs else "the same axes"]
        if variant(raw) != variant(schema):
            notes.append("another variant of the op")
        if other:
            notes.append(f"attrs and dtypes: {other}")
        print(f"- {raw['name']} [{raw['kernel']['language']}], {distance:.1f} octaves away; {workload_span(raw)}; "
              f"differs in {'; '.join(notes)}\n  {path.relative_to(root)}")
    print("Each of these is a starting structure to time, not the answer: port the nearest ones with their constants "
          "changed, and the op's fastest kernel in the container's aiter (the op card names it; for a bf16 GEMM at "
          "small m, gemm/small_m.md, scope), and time them side by side in the first round (their launch counts and "
          "reductions differ, and one "
          "launch costs what the floor table says). A kernel that is octaves away was tuned for other bytes and "
          "another grid: expect its tables to be wrong here.")

    print(f"\n## 3. Comparisons measured within {args.within:g} octaves of this shape\n")
    places = [{"op": op, **row["axes"]} for row in rows]
    ranked = nearest_points(places, op)
    near = [item for item in ranked if item[0] <= args.within]
    if not ranked:
        print("No measured comparison of this op is recorded (checks/maps/points.jsonl): every structure choice is "
              "open, time the candidates.")
    for _, name, items in near[: args.decisions]:
        page = next((point.get("page") for _, point in items if point.get("page")), "")
        print(f"- **{name}**" + (f" ({page})" if page else ""))
        for gap, point in [item for item in items if item[0] <= args.within][:3]:
            axes = " ".join(f"{k}={v}" for k, v in point["place"].items() if k != "op" and isinstance(v, (int, float)))
            print(f"    {gap:.1f} oct, {axes}: {outcome(point)} [{point['check']}]")
    if len(near) > args.decisions:
        print(f"({len(near) - args.decisions} more decisions measured this near: --decisions {len(near)})")
    far = [item for item in ranked if item[0] > args.within][:8]
    if far:
        print(f"\nMeasured only farther than {args.within:g} octaves from this shape (open here: a result that far "
              "away does not decide it, time both candidates):")
        for distance, name, _ in far:
            print(f"- {name}: nearest measurement {distance:.1f} octaves away")
    return 0


if __name__ == "__main__":
    sys.exit(main())
