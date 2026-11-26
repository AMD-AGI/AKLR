#!/usr/bin/env python3
"""What the book knows about one task, by its shapes: run this before planning or writing a kernel.

    python analysis/advise.py <schema.json> [--times times.json] [--top 5]

Prints, for the op and workloads of an AKLR schema:

1. the lower bound of each workload and which term sets it (`roofline.py`), with attainment when ``--times``
   gives measured times: where the headroom is, and of which kind (bytes, compute, launches);
2. the delivered kernels of the same op nearest to this shape, nearest first: what to read for a starting
   structure, and what differs from this task (a kernel tuned at another shape carries that shape's constants);
3. the comparisons measured nearest to this shape, by the decision they inform (`checks/maps/points.jsonl`):
   which structure won at which shape, by how much, and the test case that shows it. A decision with no measured
   place near this task is a decision to measure, not to take from a page.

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


def workload_span(raw: dict) -> str:
    varying = [name for name, axis in raw.get("axes", {}).items() if axis.get("type") != "const"]
    if not varying or not raw.get("workloads"):
        return ""
    values = [workload["axes"].get(varying[0]) for workload in raw["workloads"]]
    numbers = [value for value in values if isinstance(value, (int, float))]
    return f"{varying[0]} {min(numbers)}..{max(numbers)} ({len(values)} workloads)" if numbers else varying[0]


def nearest_kernels(schema: dict, root: Path, top: int) -> list[tuple[float, dict, Path]]:
    mine = constant_axes(schema)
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
        found.append((octaves(mine, constant_axes(raw)), raw, path))
    return sorted(found, key=lambda item: item[0])[:top]


def nearest_points(places: list[dict], op: str, top: int) -> dict[str, list[tuple[float, dict]]]:
    """The measured comparisons of the op, by decision, each with its distance to the nearest of ``places``."""
    file = BOOK / "checks" / "maps" / "points.jsonl"
    by_decision: dict[str, list[tuple[float, dict]]] = {}
    if not file.exists():
        return by_decision
    for line in file.read_text().splitlines():
        point = json.loads(line)
        place = point.get("place", {})
        if not isinstance(place, dict) or place.get("op") != op:
            continue
        distance = min(octaves(mine, place) for mine in places)
        by_decision.setdefault(point.get("decision") or "(no decision named)", []).append((distance, point))
    return {name: sorted(items, key=lambda item: item[0])[:top] for name, items in sorted(by_decision.items())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("schema", type=Path)
    parser.add_argument("--times", type=Path)
    parser.add_argument("--top", type=int, default=5)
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
    near = [row["workload"].split(",")[0] for row in rows if row["floor_us"] < roofline.KERNEL_US + 1.0]
    if near:
        print(f"- within 1 us of the timer's cost of one kernel ({roofline.KERNEL_US} us) at: {', '.join(near)}: there "
              "one launch is the whole budget; a second launch, or anything that delays the first load, costs as "
              "much as the work itself")

    print("\n## 2. Nearest delivered kernels of this op\n")
    root = repository_root()
    mine = constant_axes(schema)
    for distance, raw, path in nearest_kernels(schema, root, args.top):
        differs = {name: value for name, value in constant_axes(raw).items() if mine.get(name) != value}
        print(f"- {raw['name']} [{raw['kernel']['language']}], {distance:.1f} octaves away; {workload_span(raw)}; "
              f"differs in {differs or 'nothing'}\n  {path.relative_to(root)}")
    print("A kernel that is octaves away was tuned for other bytes and another grid: take its structure as one "
          "candidate, price it against the bound above, and expect its tables to be wrong here.")

    print("\n## 3. Comparisons measured nearest to this shape\n")
    places = [{"op": op, **row["axes"]} for row in rows]
    decisions = nearest_points(places, op, 3)
    if not decisions:
        print("No measured comparison of this op is recorded yet (checks/maps/points.jsonl).")
    for name, items in decisions.items():
        print(f"- {name}")
        for distance, point in items:
            a, b = point["labels"]
            winner = {"a": a, "b": b, "tie": "no difference shown"}[point["winner"]]
            place = " ".join(f"{k}={v}" for k, v in point["place"].items() if k != "op")
            print(f"    {distance:4.1f} octaves: at {place}: {a} against {b}: {winner} "
                  f"({b} over {a} = {point['ratio']:.3f}, {point['ratio_low']:.3f}-{point['ratio_high']:.3f}; "
                  f"{point.get('check', '')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
