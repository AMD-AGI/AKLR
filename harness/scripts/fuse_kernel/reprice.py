"""An op's points read again once it has passed validate: its measured ratio at each level's rows against the time
the kernels it replaces take in that level's served step, against the points it was priced at before.

  fuse_kernel reprice --price C8.json [--price C16.json ...] --families NAME[,NAME...] --measured FILE.json
      [--rows-per-request 8] [--f C=F,...] [--old C=POINTS,...] [--over 0.3]

--price: `fuse_kernel price --json`'s level (one a level, its concurrency in it): each line's families with the time
each runs alone a served step. --families: the kernels the op replaces, every one of them (MiniMax-M3.1's indexer CP op
replaces the score kernel and the top-k one: priced on the score kernel alone, 5.5% of c8's step where the two take
7.4%). --measured: the op's measured file (validate's), its workloads' ratios to the framework's code; a level reads the
workload at its rows (requests x --rows-per-request, else the nearest). --f: the decode steps' share of each level's
wall (price.served_share; a level's own decode_share where its JSON holds one, else 1). A level's points: the saving r
= the families' share of the step x (1 - 1/ratio), the throughput 1/(1 - f r) - 1. --old: the points it was priced at
(a forge's brief, an estimate); a level where the new reading differs from it by more than --over (30%) of it is named.
The indexer CP op at c8: priced +0.9-1.4 before its forge, read again on its measured 2.218x and both kernels +2.6-3.3.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _pairs(text: str) -> dict[int, float]:
    out = {}
    for part in filter(None, text.split(",")):
        c, v = part.split("=")
        out[int(c.lstrip("c"))] = float(v)
    return out


def ratio_at(measured: dict, rows: int) -> tuple[float, int] | None:
    """The measured ratio of the workload at `rows` (its row axis: n_tokens, batch, m or num_tokens), else the
    nearest workload's; (ratio, the rows read). None where no workload holds a ratio."""
    found = []
    for w in measured.get("workloads", []):
        axes = w.get("axes") or {}
        n = next((axes[k] for k in ("n_tokens", "batch", "m", "num_tokens", "n_reqs") if k in axes), None)
        if n is not None and w.get("speedup"):
            found.append((abs(int(n) - rows), int(n), float(w["speedup"])))
    if not found:
        return None
    _, n, r = min(found)
    return r, n


def level(price: dict, families: list[str], ratio: float, f: float) -> dict:
    """A level's reading: the families' share of its served step, the saving and the points."""
    step_us = float(price["step_ms"]) * 1e3
    taken = {}
    for line in price.get("lines", []):
        for name, us in (line.get("families") or {}).items():
            if any(fam in name for fam in families):
                taken[name] = taken.get(name, 0.0) + float(us)
    share = sum(taken.values()) / step_us if step_us else 0.0
    saving = share * (1 - 1 / ratio) if ratio > 0 else 0.0
    return {
        "share": share,
        "families": taken,
        "saving": saving,
        "points": 100 * (1 / (1 - f * saving) - 1),
    }


def render(rows: list[dict], over: float) -> str:
    out = [
        "| level | rows read | ratio | kernels replaced (share of the step) | saving | f | points | priced before | |"
    ]
    out.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        kernels = (
            ", ".join(f"{k} {100 * v / r['step_us']:.1f}%" for k, v in r["families"].items()) or "none found"
        )
        old = r.get("old")
        flag = ""
        if old is not None:
            far = abs(r["points"] - old) > over * max(abs(old), 1e-9)
            flag = f"(!) {r['points'] - old:+.1f} points off" if far else "within"
        out.append(
            f"| c{r['c']} | {r['rows']} | {r['ratio']:.3f}x | {kernels} ({100 * r['share']:.1f}%) | "
            f"{100 * r['saving']:.2f}% | {r['f']:.2f} | {r['points']:+.1f} | "
            f"{'-' if old is None else f'{old:+.1f}'} | {flag} |"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fuse_kernel reprice", description=__doc__.split("\n\n")[0])
    ap.add_argument("--price", type=Path, action="append", required=True, help="a level's price --json")
    ap.add_argument("--families", required=True, help="the kernels the op replaces, comma-separated")
    ap.add_argument("--measured", type=Path, required=True, help="the op's measured file (validate's)")
    ap.add_argument("--rows-per-request", type=int, default=8)
    ap.add_argument("--f", default="", help="C=F,...: the decode steps' share of each level's wall")
    ap.add_argument("--old", default="", help="C=POINTS,...: the points it was priced at before")
    ap.add_argument("--over", type=float, default=0.3, help="a relative difference that is named")
    a = ap.parse_args(argv)
    families = [x for x in a.families.split(",") if x]
    measured = json.loads(a.measured.read_text())
    fs, olds = _pairs(a.f), _pairs(a.old)
    rows = []
    for path in a.price:
        price = json.loads(path.read_text())
        c = int(price["concurrency"])
        got = ratio_at(measured, c * a.rows_per_request)
        if got is None:
            print(f"c{c}: the measured file holds no ratio")
            continue
        ratio, n = got
        f = fs.get(c, float(price.get("decode_share") or 1.0))
        r = level(price, families, ratio, f)
        rows.append(
            r
            | {
                "c": c,
                "rows": n,
                "ratio": ratio,
                "f": f,
                "old": olds.get(c),
                "step_us": price["step_ms"] * 1e3,
            }
        )
    print(render(sorted(rows, key=lambda r: r["c"]), a.over))
    return 0 if rows else 1
