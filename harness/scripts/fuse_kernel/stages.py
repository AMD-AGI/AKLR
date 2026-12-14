"""python3 -m fuse_kernel stages: a whole-layer kernel's time by stage, from the clock stamps the kernel writes
itself (its timeline build), against the card's bandwidth ceiling.

On the GPUs (one process a rank, the adapter's TP), in the framework's image, from the checkout's root with
PYTHONPATH=harness/scripts:

    torchrun --nproc-per-node <TP> -m fuse_kernel stages --model KEY --rows 6,12,48 --layers r2,r2i,r1 \\
        --distinct 19,29,71 --iters 20 --out DIR

On the CPU, the saved stamps again (no GPU, no framework):

    python3 -m fuse_kernel stages --report DIR [--against DIR2]

A candidate instead of the framework's kernel (an adapter with KERNELS = True builds its launches from the
candidate's sources): `--kernel DIR` (kernel.py and its siblings) or `--kernel SCHEMA.json` (a schema file's
kernel sources). `--report DIR --against DIR2` reads two runs of the same cases (a candidate's and the starting
kernel's) and prints each stage's end and time on both sides: where a change took its time from. The starting
kernel's run goes the same way, `--kernel` with its committed schema file, where the framework's own launch is
built otherwise than the carried one. A record narrower than the adapter's points (a candidate that changed its
stage layout) stops the run after its first step, and says which points.

What this file does, for any model: the run loop (a gloo group, a barrier and a GPU sleep before each step so the
host has every launch queued before the first one runs, an untimed step on another copy of the weights that lines
the ranks up as the previous layer would, then the measured step between CUDA events, the stamps read back); the
stamps of each launch reduced per point to the earliest, median and latest CTA (us from the launch's own start,
stamps older than the step's first launch or never written left out), then the median over the iterations; the
stage table; and these flags:

- gap: the stretch before a large weight-reading stage (from the previous large one, or the launch's start) reads
  under --gap-bw of the ceiling and lasts over --gap-share of the launch: weights that could stream meanwhile;
- tail: a stage's latest CTA ends more than --tail of the stage's time, and --tail-min-us, after its 90th-percentile
  CTA (a few CTAs hold the rest up; the median would count the CTAs with no task in the stage). When the same few
  CTAs are the late ones (nearer the latest than the 90th percentile in --tail-steps of the steps) and the others
  are not late by the same measure, the tail names them ("CTA 162 alone ends ...");
- side: such a tail's CTAs end after the next stage's 90th-percentile CTA: most of the next stage did not wait for
  them, they are a branch off the chain, and the stage's time by its latest CTA is not the chain's;
- fence: a stage's earliest CTA ends after the previous stage's latest one: its consumers waited for every producer;
- imbalance: the CTAs' own times in a stage fall in heaps. A CTA's own time is its stamp at the stage's end minus
  its stamp at the end of the stage before (the last earlier stage it wrote, or its start), the median over the
  steps; a CTA under --idle-us had no task there and is counted apart. The heaps (2 to 4, each at least
  --balance-share of the CTAs and 2, the split with the least spread within them) count when the upper heap's
  median is at least --balance-ratio x the lowest's and every adjacent two are apart: --tail-min-us between their
  medians, and the spread between them at least --balance-sep of the two heaps' spread (an even spread cut in two
  reaches 0.75). Printed with each heap's 10th-90th percentile ("68 of 256 CTAs take 35.1-36.3 us, 188 take
  15.5-17.8 us"): tasks dealt unevenly (324 over 256 CTAs: 68 take two), or CTAs that do another stage's work
  there. A CTA's own time holds its wait for its inputs too: a heap can be CTAs that waited longer, not ones that
  worked longer.

A stage runs from the previous stage's latest CTA (the launch's start for the first) to its own latest CTA; its
bytes over that time are its bandwidth. Over 100% of the ceiling means it overlapped the stage before. Beside it,
p90 and dur90: the stage from the previous stage's 90th-percentile CTA to its own, the time most of the grid
spent, which a tail or a side branch does not stretch; lastCTA: the CTA latest at the stage's end in most steps.
report.json holds each stage's CTAs too (balance: the heaps, the CTAs with no task; last_cta and its share of
the steps), whether its data crosses ranks (xrank), and each launch's start (launch_start_us); --against puts
each stage's dur90 beside the other run's. `fuse_kernel triage` reads report.json into structure, tuning and
side-branch items.

The ceiling (--ceiling-tbs, 6.2 TB/s) is MI355X's HBM read rate as a kernel gets it: a kernel that only loads
(buffer_load straight into LDS, no arithmetic), 256 workgroups each reading its own 2 MB from HBM, moved about
24 GB/s a CU, 6.2 TB/s the card, within 3% over wave and stage counts; a HIP graph of plain reads of cold buffers
read 6.0-6.3 TB/s (7.1-7.6 TB/s with the data in the 256 MB MALL).

The model's side is an adapter, fuse_kernel/adapters/<KEY>.py:

    TP: int                      ranks a run takes (torchrun's --nproc-per-node)
    NO_TIMELINE: str | None      why the kernel cannot be split into stages (no stamps), or None
    CLOCK_MHZ: float             the stamps' clock
    LAYERS, ROWS: tuple          default layer kinds and step rows
    EXPERTS, TOPK: int           the routing (--routes reads e<EXPERTS>_k<TOPK>/r<rows>/)
    INJECTS_ROUTES: bool         whether a case can take recorded per-token routes (case.inject(record))
    KERNELS: bool                whether Session builds a candidate's launches from ctx.kernel (a directory of its
                                 sources; None: the framework's own kernel), so --kernel can time it;
                                 kernel_package(ctx.kernel) imports the directory as a package
    OPTIONS: dict                the adapter's own settings and defaults (--opt NAME=VALUE)
    points(meta) -> {launch: [(index, key, description), ...]}   launches in order, the first point the start
    stages(meta, distinct) -> {launch: [{"name", "end", "bytes", "weights"[, "xrank"]}, ...]}   "end" a point
                                 key; "xrank" True where the stage's data crosses ranks (a push, a reduce over the
                                 link), which `fuse_kernel triage` reads
    legacy(doc) -> dict | None   read a run saved by an earlier tool of the model (--report)
    Session(ctx)                 GPU side: .case(layer, rows) -> a case with
        .meta (JSON, what points() and stages() take), .copies, .run(copy, timed), .stamps() ->
        {launch: int64 [ctas, points]}, .distinct(), .route(target) (collective: every rank, same target)

What is left to a person: the adapter (its points, stages and bytes come from reading the kernel's source), and
the reading of the flags into a forge direction.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED = ("TP", "NO_TIMELINE", "CLOCK_MHZ", "LAYERS", "ROWS", "points", "stages")
CEILING_TBS = 6.2


class NoAdapter(Exception):
    pass


def load_adapter(key: str):
    """The adapter module of model `key`; NoAdapter when there is none (no fallback)."""
    if not re.fullmatch(r"[a-z0-9_]+", key or ""):
        raise NoAdapter(f"no adapter for model {key!r}: a model key is lower-case letters, digits and _")
    name = f"{__package__}.adapters.{key}"
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name in (name, f"{__package__}.adapters"):
            raise NoAdapter(
                f"no adapter for model {key!r}: this model has no fuse_kernel/adapters/{key}.py "
                "(stages.py's docstring lists what one gives)"
            ) from None
        raise
    missing = [f for f in REQUIRED if not hasattr(module, f)]
    if missing:
        raise NoAdapter(f"the adapter of {key!r} lacks {', '.join(missing)}")
    return module


def cannot_split(adapter, key: str) -> str | None:
    if adapter.NO_TIMELINE:
        return f"cannot split {key}'s whole-layer kernel into stages: {adapter.NO_TIMELINE}"
    return None


# ---------------------------------------------------------------- stamps -> per point


def per_iteration(stamps: dict, points: dict, clock_mhz: float) -> list[dict]:
    """stamps {launch: int64 [iters, ctas, points]} -> per iteration {"start": {launch: us after the first
    launch's start}, "points": {launch: {key: (n, first, median, last, p90)}}, "ctas": {launch: {key: float64
    [ctas], each CTA's us, NaN where left out}}}, us from each launch's own start."""
    import numpy as np

    launches = [launch for launch in points if launch in stamps]
    iters = stamps[launches[0]].shape[0]
    out = []
    for i in range(iters):
        p0 = points[launches[0]][0][0]
        col = stamps[launches[0]][i][:, p0]
        col = col[col > 0]
        rec: dict = {"start": {}, "points": {}, "ctas": {}}
        if not col.size:
            out.append(rec)
            continue
        step0 = int(col.min())
        for launch in launches:
            a = stamps[launch][i]
            ok = (a >= step0) & (a > 0)
            sp = points[launch][0][0]
            starts = a[ok[:, sp], sp]
            if not starts.size:
                continue
            ls = int(starts.min())
            rec["start"][launch] = (ls - step0) / clock_mhz
            pts, each = {}, {}
            for index, key, _ in points[launch]:
                if index >= a.shape[1]:
                    continue
                v = a[ok[:, index], index]
                if v.size:
                    rel = (v.astype(np.float64) - ls) / clock_mhz
                    pts[key] = (
                        int(v.size),
                        float(rel.min()),
                        float(np.median(rel)),
                        float(rel.max()),
                        float(np.percentile(rel, 90)),
                    )
                    each[key] = np.full(a.shape[0], np.nan)
                    each[key][ok[:, index]] = rel
            rec["points"][launch] = pts
            rec["ctas"][launch] = each
        out.append(rec)
    return out


def aggregate(iters: list[dict], points: dict) -> dict:
    """The median over the iterations of each point's CTA count, earliest, median and latest CTA; and each point's
    CTAs over the iterations ("ctas": {launch: {key: float64 [iters, ctas], NaN where left out}})."""
    import numpy as np

    agg: dict = {"start": {}, "points": {}, "ctas": {}}
    for launch in points:
        starts = [r["start"][launch] for r in iters if launch in r["start"]]
        if starts:
            agg["start"][launch] = statistics.median(starts)
        pts = {}
        for _, key, _ in points[launch]:
            got = [r["points"][launch][key] for r in iters if key in r["points"].get(launch, {})]
            if got:
                names = ("n", "first", "median", "last", "p90")
                pts[key] = {
                    name: statistics.median(g[j] for g in got)
                    for j, name in enumerate(names)
                    if j < len(got[0])
                } | {"iters": len(got)}
        agg["points"][launch] = pts
        each = [r.get("ctas", {}).get(launch, {}) for r in iters]
        width = next((len(v) for e in each for v in e.values()), 0)
        if width:
            empty = np.full(width, np.nan)
            agg["ctas"][launch] = {
                key: np.stack([e.get(key, empty) for e in each])
                for _, key, _ in points[launch]
                if any(key in e for e in each)
            }
    return agg


# ---------------------------------------------------------------- the table and its flags


@dataclass
class Row:
    stage: str
    end_key: str
    bytes: int
    weights: bool
    start: float | None = None
    end: float | None = None
    first: float | None = None
    median: float | None = None
    p90: float | None = None  # the CTA at the 90th percentile; None from records that kept no CTA spread
    start90: float | None = None  # the previous stage's 90th-percentile CTA (0 for the first)
    last_cta: int | None = None  # the CTA latest at the stage's end in most steps; None without stamps
    last_share: float | None = None  # the share of the steps it is
    ends: object = None  # each step's CTAs at the stage's end, us [steps, ctas], NaN where left out
    own: object = None  # each CTA's own time in the stage, us [ctas] (its end minus its previous end)
    balance: dict | None = None  # the CTAs' own times in heaps (flag())
    flags: list = field(default_factory=list)
    xrank: bool = False  # the stage's data crosses ranks (the adapter's "xrank")

    @property
    def dur(self) -> float | None:
        return None if self.start is None or self.end is None else self.end - self.start

    @property
    def dur90(self) -> float | None:
        """The stage's time at the 90th percentile: from the previous stage's 90th-percentile CTA to its own."""
        return None if self.start90 is None or self.p90 is None else self.p90 - self.start90

    def tbs(self) -> float | None:
        d = self.dur
        return self.bytes / d / 1e6 if d and d > 0 else None


@dataclass
class Limits:
    ceiling: float = CEILING_TBS
    gap_bw: float = 0.40
    gap_share: float = 0.15
    tail: float = 0.20
    big_share: float = 0.20
    tail_min_us: float = 2.0
    tail_steps: float = 0.75  # a tail's CTAs are late in this share of the steps
    balance_ratio: float = 1.4  # a heap's median over the next lower one's
    balance_share: float = 0.05  # a heap holds at least this share of the CTAs (and 2)
    balance_sep: float = 0.8  # two adjacent heaps' between-heap share of their spread
    idle_us: float = 1.0  # a CTA whose own time in a stage is under this had no task there


def table(
    pts: dict, stage_list: list[dict], ctas: dict | None = None, start_key: str | None = None
) -> list[Row]:
    """One launch's stages in order: each from the previous stage's latest CTA to its own (and from the previous
    stage's 90th-percentile CTA to its own). With the CTAs' own stamps (`ctas`, {key: [steps, ctas]}, from
    aggregate(); `start_key` the launch's first point): each CTA's own time in each stage, from its own end of the
    stage before (of the last earlier stage it wrote, or its start) to its end of this one, the median over the
    steps; and which CTA is the latest in most steps."""
    import warnings

    import numpy as np

    rows, prev, prev90 = [], 0.0, 0.0
    carry = ctas[start_key].copy() if ctas and start_key in ctas else None
    for st in stage_list:
        row = Row(st["name"], st["end"], int(st.get("bytes", 0)), bool(st.get("weights", False)))
        row.xrank = bool(st.get("xrank", False))
        p = pts.get(st["end"])
        if p is not None:
            row.start, row.end, row.first, row.median = prev, p["last"], p["first"], p["median"]
            row.p90 = p.get("p90")
            prev = p["last"]
            if row.p90 is not None:
                row.start90, prev90 = prev90, row.p90
        e = ctas.get(st["end"]) if ctas else None
        if p is not None and e is not None:
            row.ends = e
            row.last_cta, row.last_share = _latest(e)
            if carry is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # a CTA that never wrote the point: NaN
                    row.own = np.nanmedian(e - carry, axis=0)
                carry = np.where(np.isnan(e), carry, e)
        rows.append(row)
    return rows


def _latest(ends) -> tuple[int | None, float | None]:
    """The CTA latest in most steps and the share of the steps it is."""
    import numpy as np

    have = np.isfinite(ends).any(axis=1)
    if not have.any():
        return None, None
    who = np.where(np.isfinite(ends[have]), ends[have], -np.inf).argmax(axis=1)
    count = np.bincount(who)
    return int(count.argmax()), float(count.max() / have.sum())


def late_ctas(ends, steps_share: float) -> tuple[list[int], float | None, float | None]:
    """The CTAs a stage's tail is made of: in each step the CTAs nearer the latest than the 90th-percentile one,
    kept when so in `steps_share` of the steps. -> (their indices, the earliest of them and the latest of the other
    CTAs, each the median over the steps), or ([], None, None)."""
    import numpy as np

    steps = [e for e in ends if np.isfinite(e).sum() >= 2]
    if not steps:
        return [], None, None
    count = np.zeros(ends.shape[1], dtype=np.int64)
    for e in steps:
        v = e[np.isfinite(e)]
        count += np.where(np.isfinite(e), e, -np.inf) > (np.percentile(v, 90) + v.max()) / 2
    late = np.flatnonzero(count >= steps_share * len(steps))
    if not late.size:
        return [], None, None
    mine = np.zeros(ends.shape[1], dtype=bool)
    mine[late] = True
    theirs, rest = [], []
    for e in steps:
        a, b = e[mine & np.isfinite(e)], e[~mine & np.isfinite(e)]
        if a.size:
            theirs.append(float(a.min()))
        if b.size:
            rest.append(float(b.max()))
    return (
        late.tolist(),
        statistics.median(theirs) if theirs else None,
        statistics.median(rest) if rest else None,
    )


def _apart(lo, hi, lim: Limits) -> bool:
    """Two adjacent heaps of CTA times (sorted, lo below hi) are two: the upper's median tail_min_us above the
    lower's, and apart (the spread between them at least balance_sep of the pair's, which an even spread split in
    two does not reach: 0.75)."""
    import numpy as np

    if float(np.median(hi)) - float(np.median(lo)) < lim.tail_min_us:
        return False
    both = np.concatenate([lo, hi])
    spread = float(((both - both.mean()) ** 2).sum())
    within = float(((lo - lo.mean()) ** 2).sum() + ((hi - hi.mean()) ** 2).sum())
    return spread > 0 and 1 - within / spread >= lim.balance_sep


def heaps(values, total: int, lim: Limits, most: int = 4) -> list:
    """The CTAs' own times in a stage (those with a task there, `total` the CTAs with a time) as 2 to `most` heaps,
    lowest first: of each count the split with the least spread within its heaps (each at least balance_share of
    `total` CTAs and 2), the most heaps whose every adjacent two are apart (_apart) and whose upper heap's median
    is at least balance_ratio x the lowest's. [] when they are one."""
    import numpy as np

    v = np.sort(np.asarray(values, dtype=np.float64))
    n = v.size
    m = max(2, math.ceil(lim.balance_share * total))
    if n < 2 * m:
        return []
    c = np.concatenate([[0.0], np.cumsum(v)])
    c2 = np.concatenate([[0.0], np.cumsum(v * v)])

    def spread(i, j):  # v[i:j]'s sum of squares about its mean
        return (c2[j] - c2[i]) - (c[j] - c[i]) ** 2 / (j - i)

    # cost[k][j]: the least spread of v[:j] in k heaps of at least m; back[k][j]: where its last heap starts
    cost = [None, np.full(n + 1, np.inf)]
    cost[1][m:] = spread(0, np.arange(m, n + 1))
    back = [None, np.zeros(n + 1, dtype=np.int64)]
    for k in range(2, most + 1):
        if k * m > n:
            break
        ck, bk = np.full(n + 1, np.inf), np.zeros(n + 1, dtype=np.int64)
        for j in range(k * m, n + 1):
            i = np.arange((k - 1) * m, j - m + 1)
            t = cost[k - 1][i] + spread(i, j)
            a = int(t.argmin())
            ck[j], bk[j] = t[a], i[a]
        cost.append(ck)
        back.append(bk)
    for k in range(len(cost) - 1, 1, -1):
        cuts = [n]
        for kk in range(k, 1, -1):
            cuts.append(int(back[kk][cuts[-1]]))
        cuts = [0] + cuts[::-1]
        parts = [v[a:b] for a, b in zip(cuts, cuts[1:])]
        if np.median(parts[-1]) >= lim.balance_ratio * np.median(parts[0]) and all(
            _apart(lo, hi, lim) for lo, hi in zip(parts, parts[1:])
        ):
            return parts
    return []


def balance(own, lim: Limits) -> dict:
    """A stage's CTAs by their own time in it: those under idle_us had no task there; the rest in heaps (upper
    first; one when they are not apart), each its CTA count, median, 10th-90th percentile and range."""
    import numpy as np

    v = np.asarray(own, dtype=np.float64)
    v = v[np.isfinite(v)]
    work = np.sort(v[v >= lim.idle_us])
    parts = heaps(work, int(v.size), lim) or ([work] if work.size else [])

    def heap(h):
        return {
            "ctas": int(h.size),
            "median_us": float(np.median(h)),
            "p10_us": float(np.percentile(h, 10)),
            "p90_us": float(np.percentile(h, 90)),
            "min_us": float(h.min()),
            "max_us": float(h.max()),
        }

    out = {"ctas": int(v.size), "idle": int(v.size - work.size), "idle_us": lim.idle_us}
    out["heaps"] = [heap(h) for h in reversed(parts)]
    low = out["heaps"][-1]["median_us"] if out["heaps"] else 0
    out["upper_x"] = out["heaps"][0]["median_us"] / low if len(out["heaps"]) > 1 and low > 0 else None
    return out


def _cta_list(ctas: list[int]) -> str:
    """'CTA 162', 'CTAs 160-165', 'CTAs 3, 7, 40-41'."""
    runs: list[list[int]] = []
    for c in sorted(ctas):
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    text = ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in runs[:6])
    if len(runs) > 6:
        text += f", ... ({len(ctas)})"
    return ("CTA " if len(ctas) == 1 else "CTAs ") + text


def flag(rows: list[Row], lim: Limits) -> list[dict]:
    """Mark gaps, tails, side branches, fences and imbalances on the rows; -> the findings, one dict each."""
    found = []
    timed = [r for r in rows if r.end is not None]
    if not timed:
        return found
    span = max(r.end for r in timed)
    total = sum(r.bytes for r in timed) or 1
    prev_big, prev = None, None
    for at, row in enumerate(timed):
        if row.weights and row.bytes >= lim.big_share * total:
            lead = (
                timed[timed.index(prev_big) + 1 : timed.index(row)] if prev_big else timed[: timed.index(row)]
            )
            if lead:
                t0 = prev_big.end if prev_big else 0.0
                dur = row.start - t0
                read = sum(r.bytes for r in lead)
                bw = read / dur / 1e6 if dur > 0 else None
                if dur > lim.gap_share * span and bw is not None and bw < lim.gap_bw * lim.ceiling:
                    row.flags.append("gap")
                    found.append(
                        {
                            "kind": "gap",
                            "stage": row.stage,
                            "from_us": t0,
                            "to_us": row.start,
                            "share": dur / span,
                            "mb": read / 1e6,
                            "tbs": bw,
                            "ceiling": bw / lim.ceiling,
                        }
                    )
            prev_big = row
        # A tail is a few CTAs ending well after the rest: the latest against the 90th percentile, not the median,
        # which the CTAs with no task in the stage pull down. Records without the percentile use the median.
        d = row.dur
        ref = row.p90 if row.p90 is not None else row.median
        if d and d > 0 and row.end - ref > max(lim.tail * d, lim.tail_min_us):
            row.flags.append("tail")
            tail = {
                "kind": "tail",
                "stage": row.stage,
                "late_us": row.end - ref,
                "dur_us": d,
                "ref": "90th percentile" if row.p90 is not None else "median",
            }
            found.append(tail)
            # The tail's own CTAs: the same few late in most steps, the others not late (by the same measure).
            # Where the next stage's 90th percentile ends before them, the stage's bulk did not wait for them.
            late, late_end, rest = [], None, None
            if row.ends is not None:
                late, late_end, rest = late_ctas(row.ends, lim.tail_steps)
            if late and (rest is None or rest - ref <= max(lim.tail * d, lim.tail_min_us)):
                tail |= {"ctas": late, "ctas_end_us": late_end, "rest_end_us": rest}
                nxt = timed[at + 1] if at + 1 < len(timed) else None
                if nxt is not None and nxt.p90 is not None and late_end is not None and nxt.p90 <= late_end:
                    row.flags.append("side")
                    found.append(
                        {
                            "kind": "side",
                            "stage": row.stage,
                            "ctas": late,
                            "ctas_end_us": late_end,
                            "next": nxt.stage,
                            "next_p90_us": nxt.p90,
                        }
                    )
        if prev is not None and row.first > prev.end:
            row.flags.append("fence")
            found.append(
                {"kind": "fence", "stage": row.stage, "after": prev.stage, "wait_us": row.first - prev.end}
            )
        if row.own is not None:
            row.balance = balance(row.own, lim)
            if row.balance["upper_x"] is not None:
                row.flags.append("imbalance")
                found.append({"kind": "imbalance", "stage": row.stage} | row.balance)
        prev = row
    return found


def analyse(adapter, meta: dict, agg: dict, distinct, lim: Limits) -> dict:
    """The tables of one case: {launch: (rows, findings)}."""
    stage_defs = adapter.stages(meta, distinct)
    points = adapter.points(meta)
    out = {}
    for launch, defs in stage_defs.items():
        start = points[launch][0][1] if points.get(launch) else None
        rows = table(agg["points"].get(launch, {}), defs, agg.get("ctas", {}).get(launch), start)
        out[launch] = (rows, flag(rows, lim))
    return out


def _f(v, width=7, digits=1) -> str:
    return f"{v:{width}.{digits}f}" if v is not None else " " * (width - 1) + "-"


def render(title: str, result: dict, tables: dict, lim: Limits) -> str:
    lines = [f"== {title}"]
    ev = result.get("events_us") or {}
    if ev:
        lines.append(
            "   CUDA events, median: "
            + ", ".join(f"{k} {_f(v, 0)} us" for k, v in ev.items() if v is not None)
            + "; launch starts after the first: "
            + ", ".join(f"{k} {_f(v, 0)} us" for k, v in result["agg"]["start"].items())
        )
    if result.get("routing"):
        lines.append(f"   routing: {result['routing']}")
    for launch, (rows, found) in tables.items():
        lines.append(
            f"   {launch} (us from its start; latest / earliest / median CTA at each stage's end; "
            f"ceiling {lim.ceiling:g} TB/s)"
        )
        lines.append(
            "   (p90 / dur90: the 90th-percentile CTA's end and the time from the previous stage's; "
            "lastCTA: the latest in most steps)"
        )
        lines.append(
            f"   {'stage':<28}{'start':>7}{'end':>7}{'dur':>7}{'p90':>7}{'dur90':>7}{'first':>7}{'median':>7}"
            f"{'lastCTA':>8}{'MB':>7}{'TB/s':>7}{'ceil':>7}  flags"
        )
        for r in rows:
            bw = r.tbs()
            lines.append(
                f"   {r.stage[:27]:<28}{_f(r.start)}{_f(r.end)}{_f(r.dur)}{_f(r.p90)}{_f(r.dur90)}{_f(r.first)}"
                f"{_f(r.median)}{'-' if r.last_cta is None else r.last_cta:>8}"
                f"{_f(r.bytes / 1e6)}{_f(bw, 7, 2)}"
                f"{(f'{100 * bw / lim.ceiling:6.0f}%' if bw is not None else '      -')}  {' '.join(r.flags)}"
            )
        for f in found:
            if f["kind"] == "gap":
                lines.append(
                    f"   gap before {f['stage']}: {f['from_us']:.1f}-{f['to_us']:.1f} us "
                    f"({100 * f['share']:.0f}% of {launch}) read {f['mb']:.1f} MB, {f['tbs']:.2f} TB/s "
                    f"({100 * f['ceiling']:.0f}% of the ceiling)"
                )
            elif f["kind"] == "tail":
                lines.append(
                    f"   tail in {f['stage']}: the latest CTA {f['late_us']:.1f} us after the {f['ref']} "
                    f"({100 * f['late_us'] / f['dur_us']:.0f}% of its {f['dur_us']:.1f} us)"
                )
                if f.get("ctas"):
                    one = len(f["ctas"]) == 1
                    lines.append(
                        f"   tail in {f['stage']}: {_cta_list(f['ctas'])} alone end{'s' if one else ''} "
                        f"{f['late_us']:.1f} us after the {f['ref']}"
                    )
            elif f["kind"] == "side":
                one = len(f["ctas"]) == 1
                lines.append(
                    f"   side branch at {f['stage']}: {_cta_list(f['ctas'])}; the next stage's p90 ends before "
                    f"{'it' if one else 'them'} (not on the chain)"
                )
            elif f["kind"] == "imbalance":
                upper, *lower = f["heaps"]
                text = ", ".join(f"{h['ctas']} take {h['p10_us']:.1f}-{h['p90_us']:.1f} us" for h in lower)
                lines.append(
                    f"   imbalance in {f['stage']}: {upper['ctas']} of {f['ctas']} CTAs take "
                    f"{upper['p10_us']:.1f}-{upper['p90_us']:.1f} us, {text} (upper mode {f['upper_x']:.1f}x)"
                    + (f"; {f['idle']} had no task (under {f['idle_us']:g} us)" if f["idle"] else "")
                )
            else:
                lines.append(
                    f"   fence at {f['stage']}: its earliest CTA ends {f['wait_us']:.1f} us after the latest "
                    f"of {f['after']}"
                )
    return "\n".join(lines)


def tables_json(tables: dict) -> dict:
    return {
        launch: {
            "rows": [
                {
                    "stage": r.stage,
                    "end_point": r.end_key,
                    "start_us": r.start,
                    "end_us": r.end,
                    "dur_us": r.dur,
                    "first_us": r.first,
                    "median_us": r.median,
                    "bytes": r.bytes,
                    "tbs": r.tbs(),
                    "flags": r.flags,
                    "p90_us": r.p90,
                    "start90_us": r.start90,
                    "dur90_us": r.dur90,
                    "last_cta": r.last_cta,
                    "last_cta_share": r.last_share,
                    "balance": r.balance,
                    "xrank": r.xrank,
                }
                for r in rows
            ],
            "findings": found,
        }
        for launch, (rows, found) in tables.items()
    }


# ---------------------------------------------------------------- routes recorded in serving


def _ids(value):
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def route_records(root: Path, experts: int, topk: int, rows: int, layers=None) -> list[dict]:
    """The recorded calls of `rows` rows (e<experts>_k<topk>/r<rows>/: .json / .jsonl lists of {"topk_ids",
    "topk_weights", "layer", "step", "rows", "experts"}, or .pt of the same), by (step, layer)."""
    d = Path(root) / f"e{experts}_k{topk}" / f"r{rows}"
    if not d.is_dir():
        return []
    records = []
    for path in sorted(d.iterdir()):
        if path.suffix == ".json":
            data = json.loads(path.read_text())
        elif path.suffix == ".jsonl":
            data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        elif path.suffix in (".pt", ".pth"):
            import torch

            data = torch.load(path, map_location="cpu", weights_only=False)
        else:
            continue
        for rec in data if isinstance(data, list) else [data]:
            if rec.get("experts", experts) != experts:
                continue
            if layers is not None and rec.get("layer") not in layers:
                continue
            records.append(rec)
    records.sort(key=lambda r: (r.get("step", 0), r.get("layer", 0)))
    return records


def distinct_of(record: dict, topk: int) -> int:
    import numpy as np

    ids = _ids(record["topk_ids"]).reshape(-1, topk)
    n = int(record.get("rows", ids.shape[0]))
    return int(np.unique(ids[:n]).size)


def spread(seq: list, n: int) -> list:
    """n values of seq at even spacing over its order (all of it when n covers it)."""
    if not seq:
        return []
    if n <= 1:
        return [seq[len(seq) // 2]]
    return [seq[round(i * (len(seq) - 1) / (n - 1))] for i in range(n)]


# ---------------------------------------------------------------- the GPU run


@dataclass
class Context:
    rank: int
    world: int
    device: object
    group: object
    copies: int
    options: dict
    say: object
    kernel: Path | None = None  # a candidate's sources (--kernel), None: the framework's kernel


def kernel_dir(given: str) -> tuple[Path, str]:
    """--kernel's sources as a directory, and their digest (sha256 over each file's name and bytes, sorted): a
    directory as it is; a schema file's kernel sources written into a new temporary directory (every rank writes
    its own, the same files)."""
    import tempfile

    path = Path(given)
    if path.is_dir():
        root = path
        if not (root / "kernel.py").is_file():
            raise SystemExit(f"--kernel {given}: no kernel.py in the directory")
    elif path.is_file() and path.suffix == ".json":
        sources = json.loads(path.read_text()).get("kernel", {}).get("sources") or []
        if not sources:
            raise SystemExit(f"--kernel {given}: the schema file has no kernel sources")
        root = Path(tempfile.mkdtemp(prefix="stages_kernel_"))
        for s in sources:
            (root / s["path"]).parent.mkdir(parents=True, exist_ok=True)
            (root / s["path"]).write_text(s["content"])
    else:
        raise SystemExit(f"--kernel {given}: neither a directory nor a schema file (.json)")
    return root, _digest(root)


def _digest(root: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def kernel_package(root: Path) -> str:
    """A candidate's sources (kernel.py and its siblings, which import each other relatively) as a package, the way
    AKLR's builders import a schema's kernel: an empty package made in memory whose path is the directory, named by
    the sources' digest, so two candidates in one process stay apart. -> its name; its modules are then
    importlib.import_module(f"{name}.kernel") and the like. Nothing of the sources runs until a module is imported."""
    import types

    name = f"stages_kernel_{_digest(Path(root))}"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(Path(root).resolve())]
        sys.modules[name] = package
    return name


def points_fit(points: dict, stamps: dict) -> str | None:
    """Why the adapter's points cannot be read from a launch's stamps (a point past the record a CTA writes), or None.
    A candidate that changed its stage layout writes a record of another width."""
    for launch, pts in points.items():
        if launch not in stamps:
            continue
        width = stamps[launch].shape[-1]
        past = [f"{key} ({index})" for index, key, _ in pts if index >= width]
        if past:
            return (
                f"{launch}'s record has {width} points a CTA; the adapter's points {', '.join(past)} are past it: "
                "the kernel's stage layout is not the one the adapter reads"
            )
    return None


def options(adapter, given: list) -> dict:
    out = dict(getattr(adapter, "OPTIONS", {}))
    for item in given:
        name, _, value = item.partition("=")
        if name not in out:
            raise SystemExit(f"--opt {name}: the adapter's options are {', '.join(out) or 'none'}")
        default = out[name]
        if isinstance(default, bool):
            out[name] = value.lower() in ("1", "true", "yes", "on")
        else:
            out[name] = type(default)(value) if default is not None else value
    return out


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


_UNSET = object()


def _steer(case, value, current, injected: bool):
    """The routing for the next step: a recorded call's routes (an adapter that injects them), else a distinct
    count (None: natural); nothing when it is the current one. -> the new current."""
    if current is not _UNSET and (value is current or (not injected and value == current)):
        return current
    if injected:
        case.inject(value)
    else:
        case.route(value)
    return value


def _iteration(case, it: int, group, gate_cycles: int, align: bool):
    """One measured step: -> (us a launch, host enqueue us, GPU sleep + alignment us)."""
    import torch
    import torch.distributed as dist

    pre, cur = (2 * it) % case.copies, (2 * it + 1) % case.copies
    torch.cuda.synchronize()
    dist.barrier(group=group)
    h0 = time.perf_counter()
    g0 = torch.cuda.Event(enable_timing=True) if gate_cycles else None
    if g0 is not None:
        g0.record()
        torch.cuda._sleep(gate_cycles)
    if align:
        case.run(pre, None)
    p1 = torch.cuda.Event(enable_timing=True)
    p1.record()
    timed: list = []
    case.run(cur, timed)
    host_us = (time.perf_counter() - h0) * 1e6
    torch.cuda.synchronize()
    gpu_us = g0.elapsed_time(p1) * 1e3 if g0 is not None else 0.0
    return [a.elapsed_time(b) * 1e3 for a, b in timed], host_us, gpu_us


def _device(local_rank: int):
    import torch

    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def measure(args, adapter) -> int:
    import os

    import numpy as np
    import torch
    import torch.distributed as dist

    device = _device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    group = dist.new_group(backend="gloo")
    if world != adapter.TP:
        print(
            f"{args.model} runs at TP {adapter.TP}: torchrun --nproc-per-node {adapter.TP}", file=sys.stderr
        )
        return 1

    def say(*a):
        if rank == 0:
            print(*a, flush=True)

    rows_list = _ints(args.rows) if args.rows else list(adapter.ROWS)
    layers = [x for x in (args.layers.split(",") if args.layers else adapter.LAYERS) if x]
    targets = _ints(args.distinct) if args.distinct else [0] * len(rows_list)
    if len(targets) != len(rows_list):
        raise SystemExit(f"--distinct has {len(targets)} values for {len(rows_list)} --rows")
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    lim = limits(args)
    gate = args.gate_cycles if hasattr(torch.cuda, "_sleep") else 0
    kernel, digest = kernel_dir(args.kernel) if args.kernel else (None, None)
    if kernel is not None:
        say(f"timing the candidate {args.kernel} (sources {digest}), not the framework's kernel")
    ctx = Context(rank, world, device, group, args.weight_copies, options(adapter, args.opt), say, kernel)
    session = adapter.Session(ctx)
    route_layers = set(_ints(args.route_layers)) if args.route_layers else None
    summary = []
    for layer in layers:
        for rows, target in zip(rows_list, targets):
            case = session.case(layer, rows)
            seq, routing, recs = None, None, []
            if args.routes:
                recs = route_records(Path(args.routes), adapter.EXPERTS, adapter.TOPK, rows, route_layers)
                if recs:
                    seq = [distinct_of(r, adapter.TOPK) for r in recs]
                    routing = (
                        f"--routes: {len(recs)} recorded calls, distinct experts median "
                        f"{statistics.median(seq)} ({min(seq)}-{max(seq)})"
                    )
                    if not getattr(adapter, "INJECTS_ROUTES", False):
                        routing += (
                            "; this adapter cannot inject per-token routes: their distinct counts, in recorded "
                            "order, set the routing step by step instead"
                        )
                else:
                    routing = f"--routes has no calls of {rows} rows: --distinct or natural routing"
            per_iter = spread(seq, args.iters) if seq else [target or None] * args.iters
            if not seq and target:
                routing = (routing + "; " if routing else "") + f"--distinct {target}"
            t0 = time.time()
            counter = iter(range(1 << 30))
            _iteration(case, next(counter), group, gate, args.align)
            if why := points_fit(adapter.points(case.meta), case.stamps()):
                raise SystemExit(f"[{layer} r{rows}] {why}")
            natural = case.distinct()
            say(f"[{layer} r{rows}] first step {time.time() - t0:.1f} s, natural distinct experts {natural}")
            injected = bool(getattr(adapter, "INJECTS_ROUTES", False) and seq)
            plan = spread(recs, args.iters) if injected else per_iter
            current = _steer(case, plan[0], _UNSET, injected)
            for _ in range(args.warmup):
                _iteration(case, next(counter), group, gate, args.align)
            stamps: dict = {}
            events, distinct, wanted, host, gpu = [], [], [], [], []
            for i in range(args.iters):
                current = _steer(case, plan[i], current, injected)
                us, h, g = _iteration(case, next(counter), group, gate, args.align)
                for launch, a in case.stamps().items():
                    stamps.setdefault(launch, []).append(np.asarray(a, dtype=np.int64))
                events.append(us)
                distinct.append(case.distinct())
                wanted.append(per_iter[i] if per_iter[i] is not None else -1)
                host.append(h)
                gpu.append(g)
            late = sum(h > g for h, g in zip(host, gpu))
            if late:
                say(
                    f"[{layer} r{rows}] the host queued the measured step after the GPU passed the sleep and "
                    f"the alignment step in {late} of {args.iters} steps (ranks may be skewed): --gate-cycles"
                )
            mine = {"rank": rank, "events_us": np.median(np.asarray(events), 0).tolist(), "late": late}
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(mine, gathered, dst=0, group=group)
            if rank != 0:
                continue
            name = f"{layer}_r{rows}"
            doc = {
                "model": args.model,
                "case": case.meta,
                "launches": list(stamps),
                "iters": args.iters,
                "warmup": args.warmup,
                "copies": case.copies,
                "align": args.align,
                "gate_cycles": gate,
                "natural_distinct": natural,
                "routing": routing,
                "host_enqueue_us": statistics.median(host),
                "gpu_gate_us": statistics.median(gpu),
                "late": late,
                "ranks": gathered,
                "kernel": {"given": args.kernel, "sha256": digest} if args.kernel else None,
                "args": {k: v for k, v in vars(args).items() if not callable(v)},
            }
            arrays = {launch: np.stack(v) for launch, v in stamps.items()}
            save_case(out, name, doc, arrays, events, distinct, wanted)
            result = from_npz(adapter, doc, out / f"{name}.npz")
            tables = analyse(adapter, doc["case"], result["agg"], result["distinct"], lim)
            doc["tables"] = tables_json(tables)
            (out / f"{name}.json").write_text(json.dumps(doc, indent=1) + "\n")
            title = f"{args.model} {name}" + (f" (kernel {digest})" if digest else "")
            print(render(title, result, tables, lim), flush=True)
            summary.append(_summary_row(name, result, tables))
    if rank == 0:
        _print_summary(summary)
    dist.barrier(group=group)
    session.close()
    dist.barrier(group=group)
    dist.destroy_process_group()
    return 0


# ---------------------------------------------------------------- reading a saved run


def save_case(out: Path, name: str, doc: dict, stamps: dict, events, distinct, targets) -> None:
    """A case as --report reads it: <name>.npz (stamps_<launch> int64 [iters, ctas, points], events_us [iters,
    launches], distinct and target [iters], -1 for none) and <name>.json (doc: "model", "case", ...)."""
    import numpy as np

    np.savez_compressed(
        Path(out) / f"{name}.npz",
        events_us=np.asarray(events, dtype=np.float64),
        distinct=np.asarray([d if d is not None else -1 for d in distinct], dtype=np.int64),
        target=np.asarray([t if t is not None else -1 for t in targets], dtype=np.int64),
        **{f"stamps_{launch}": np.asarray(a, dtype=np.int64) for launch, a in stamps.items()},
    )
    (Path(out) / f"{name}.json").write_text(json.dumps(doc, indent=1) + "\n")


def from_npz(adapter, doc: dict, path: Path) -> dict:
    import numpy as np

    data = np.load(path)
    meta = doc["case"]
    points = adapter.points(meta)
    stamps = {k[len("stamps_") :]: data[k] for k in data.files if k.startswith("stamps_")}
    agg = aggregate(per_iteration(stamps, points, adapter.CLOCK_MHZ), points)
    launches = [launch for launch in points if launch in stamps]
    events = data["events_us"]
    ev = {launch: float(np.median(events[:, j])) for j, launch in enumerate(launches) if j < events.shape[1]}
    got = [int(d) for d in data["distinct"] if d >= 0]
    want = [int(t) for t in data["target"] if t >= 0]
    distinct = statistics.median(got) if got else (statistics.median(want) if want else None)
    routing = doc.get("routing") or "natural routing"
    if got:
        routing += f"; device distinct experts median {statistics.median(got)} ({min(got)}-{max(got)})"
    return {"agg": agg, "events_us": ev, "distinct": distinct, "routing": routing}


def limits(args) -> Limits:
    return Limits(
        ceiling=args.ceiling_tbs,
        gap_bw=args.gap_bw,
        gap_share=args.gap_share,
        tail=args.tail,
        big_share=args.big_share,
        tail_min_us=args.tail_min_us,
        tail_steps=args.tail_steps,
        balance_ratio=args.balance_ratio,
        balance_share=args.balance_share,
        balance_sep=args.balance_sep,
        idle_us=args.idle_us,
    )


def _summary_row(name: str, result: dict, tables: dict) -> dict:
    return {
        "case": name,
        "distinct": result.get("distinct"),
        "events_us": result.get("events_us"),
        "launches": {
            launch: {
                "end_us": max((r.end for r in rows if r.end is not None), default=None),
                "flags": [f"{f['kind']}:{f['stage']}" for f in found],
            }
            for launch, (rows, found) in tables.items()
        },
    }


def _print_summary(summary: list) -> None:
    if not summary:
        return
    print("\n== summary: each launch's last stage end (us, latest CTA) and its flags")
    for s in summary:
        parts = [
            f"{launch} {_f(v['end_us'], 0)} [{', '.join(v['flags']) or '-'}]"
            for launch, v in s["launches"].items()
        ]
        d = s["distinct"]
        print(f"   {s['case']:<12} distinct {'-' if d is None else f'{d:g}'}:  " + "  ".join(parts))


def _read(root: Path, model: str, lim: Limits) -> tuple[list[tuple], int]:
    """A run's cases as (name, model key, case meta, result, tables), and 1 where one could not be read (said)."""
    entries, status = [], 0
    for path in sorted(root.glob("*.json")):
        if path.name in ("summary.json", "report.json", "against.json"):
            continue
        doc = json.loads(path.read_text())
        key = doc.get("model") or model
        if not key:
            print(
                f"{path.name}: written without a model key (an earlier tool's run): add --model KEY",
                file=sys.stderr,
            )
            status = 1
            continue
        try:
            adapter = load_adapter(key)
        except NoAdapter as error:
            print(error, file=sys.stderr)
            return [], 1
        if why := cannot_split(adapter, key):
            print(why, file=sys.stderr)
            return [], 1
        if path.with_suffix(".npz").exists() and "case" in doc:
            result = from_npz(adapter, doc, path.with_suffix(".npz"))
            meta = doc["case"]
        else:
            read = adapter.legacy(doc) if hasattr(adapter, "legacy") else None
            if read is None:
                print(
                    f"{path.name}: neither a stages run (no .npz beside it) nor one {key} reads",
                    file=sys.stderr,
                )
                status = 1
                continue
            meta, result = read["meta"], read
        result["kernel"] = (doc.get("kernel") or {}).get("sha256")
        entries.append(
            (path.stem, key, meta, result, analyse(adapter, meta, result["agg"], result["distinct"], lim))
        )
    return entries, status


def against(entries: list[tuple], others: list[tuple]) -> dict:
    """Each case both runs hold: per launch, each stage's end and time on both sides (us, this run's minus the
    other's), and the launch's last end; stages matched by name."""
    theirs = {name: tables for name, _, _, _, tables in others}
    out = {}
    for name, _, _, _, tables in entries:
        if name not in theirs:
            continue
        case = {}
        for launch, (rows, _) in tables.items():
            if launch not in theirs[name]:
                continue
            other = {r.stage: r for r in theirs[name][launch][0]}
            stages_ = []
            for r in rows:
                o = other.get(r.stage)
                if o is None:
                    continue
                stages_.append(
                    {
                        "stage": r.stage,
                        "end_us": r.end,
                        "against_end_us": o.end,
                        "dur_us": r.dur,
                        "against_dur_us": o.dur,
                        "d_dur_us": None if r.dur is None or o.dur is None else r.dur - o.dur,
                        "dur90_us": r.dur90,
                        "against_dur90_us": o.dur90,
                        "d_dur90_us": None if r.dur90 is None or o.dur90 is None else r.dur90 - o.dur90,
                    }
                )
            last = max((r.end for r in rows if r.end is not None), default=None)
            olast = max((r.end for r in theirs[name][launch][0] if r.end is not None), default=None)
            case[launch] = {
                "end_us": last,
                "against_end_us": olast,
                "d_end_us": None if last is None or olast is None else last - olast,
                "stages": stages_,
            }
        out[name] = case
    return out


def render_against(diff: dict, mine: str, theirs: str) -> str:
    lines = [f"\n== against {theirs}: each stage's time here ({mine}) and there, us"]
    for name, case in diff.items():
        for launch, d in case.items():
            de = d["d_end_us"]
            lines.append(
                f"   {name} {launch}: ends {_f(d['end_us'], 0).strip()} against {_f(d['against_end_us'], 0).strip()}"
                + ("" if de is None else f" ({de:+.1f} us, {100 * de / d['against_end_us']:+.1f}%)")
            )
            lines.append(
                f"     {'stage':<28}{'dur':>7}{'there':>7}{'diff':>8}{'dur90':>8}{'there':>7}{'diff':>8}"
            )
            for s in d["stages"]:
                dd, dd90 = s["d_dur_us"], s.get("d_dur90_us")
                lines.append(
                    f"     {s['stage'][:27]:<28}{_f(s['dur_us'])}{_f(s['against_dur_us'])}"
                    + ("       -" if dd is None else f"{dd:+8.1f}")
                    + f" {_f(s.get('dur90_us'))}{_f(s.get('against_dur90_us'))}"
                    + ("       -" if dd90 is None else f"{dd90:+8.1f}")
                )
    if not diff:
        lines.append("   no case in both runs")
    return "\n".join(lines)


def case_doc(key: str, meta: dict, result: dict, tables: dict) -> dict:
    """A case as report.json holds it: the model's key, the case, the kernel's digest, each launch's start after
    the first launch's (us, the median over the steps), the CUDA events' medians, and the tables."""
    return {
        "model": key,
        "case": meta,
        "kernel": result.get("kernel"),
        "launch_start_us": dict((result.get("agg") or {}).get("start") or {}),
        "events_us": result.get("events_us") or {},
        "tables": tables_json(tables),
    }


def report(args) -> int:
    root = Path(args.report)
    lim = limits(args)
    for d in [root] + ([Path(args.against)] if args.against else []):
        if not d.is_dir():
            print(f"{d}: no such directory", file=sys.stderr)
            return 1
    entries, status = _read(root, args.model, lim)
    if not entries:
        if status == 0:
            print(f"no run in {root} to report", file=sys.stderr)
        return 1
    summary, docs = [], {}
    for name, key, meta, result, tables in entries:
        title = f"{key} {name}" + (f" (kernel {result['kernel']})" if result.get("kernel") else "")
        print(render(title, result, tables, lim), flush=True)
        summary.append(_summary_row(name, result, tables))
        docs[name] = case_doc(key, meta, result, tables)
    _print_summary(summary)
    diff = None
    if args.against:
        others, st = _read(Path(args.against), args.model, lim)
        status = status or st
        diff = against(entries, others)
        print(render_against(diff, str(root), args.against))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "report.json").write_text(json.dumps(docs, indent=1) + "\n")
        if diff is not None:
            doc = {"run": str(root), "against": args.against, "cases": diff}
            (Path(args.out) / "against.json").write_text(json.dumps(doc, indent=1) + "\n")
    return status


def run(args) -> int:
    if args.report:
        return report(args)
    if not args.model or not args.out:
        print("stages needs --model and --out (or --report DIR)", file=sys.stderr)
        return 1
    try:
        adapter = load_adapter(args.model)
    except NoAdapter as error:
        print(error, file=sys.stderr)
        return 1
    if why := cannot_split(adapter, args.model):
        print(why, file=sys.stderr)
        return 1
    if not hasattr(adapter, "Session"):
        print(f"the adapter of {args.model} has no Session: it can only --report", file=sys.stderr)
        return 1
    if args.kernel and not getattr(adapter, "KERNELS", False):
        print(
            f"the adapter of {args.model} times only the framework's own kernel (no KERNELS): it takes no --kernel",
            file=sys.stderr,
        )
        return 1
    return measure(args, adapter)


def add_arguments(p) -> None:
    p.add_argument("--model", default="", help="the adapter's key (fuse_kernel/adapters/<KEY>.py)")
    p.add_argument("--rows", default="", help="step rows, comma-separated (default: the adapter's)")
    p.add_argument("--layers", default="", help="layer kinds, comma-separated (default: the adapter's)")
    p.add_argument(
        "--distinct", default="", help="distinct experts a step, one per --rows value (0: natural routing)"
    )
    p.add_argument(
        "--routes",
        default="",
        help="recorded per-token routes: e<experts>_k<topk>/r<rows>/ under this directory",
    )
    p.add_argument(
        "--route-layers", default="", help="only these model layers' recorded calls, comma-separated"
    )
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out", default="", help="where a run writes (rank 0), or --report writes report.json")
    p.add_argument("--report", default="", help="a run's directory: its tables again, on the CPU")
    p.add_argument(
        "--against",
        default="",
        help="with --report: another run of the same cases (the starting kernel's): each stage's time on both sides",
    )
    p.add_argument(
        "--kernel",
        default="",
        help="a candidate timed instead of the framework's kernel: a directory with kernel.py, or a schema file "
        "(its kernel sources); the adapter builds its launches from it (KERNELS)",
    )
    p.add_argument("--ceiling-tbs", type=float, default=CEILING_TBS, help="the HBM read ceiling, TB/s")
    p.add_argument("--gap-bw", type=float, default=0.40, help="a gap reads under this share of the ceiling")
    p.add_argument("--gap-share", type=float, default=0.15, help="and lasts over this share of the launch")
    p.add_argument(
        "--tail", type=float, default=0.20, help="latest minus 90th-percentile CTA over this share of a stage"
    )
    p.add_argument(
        "--tail-min-us",
        type=float,
        default=2.0,
        help="and by at least this many us (a short stage's spread is noise)",
    )
    p.add_argument(
        "--tail-steps",
        type=float,
        default=0.75,
        help="a tail's own CTAs: nearer the latest than the 90th percentile in this share of the steps",
    )
    p.add_argument(
        "--balance-ratio",
        type=float,
        default=1.4,
        help="an imbalance: the upper heap of the CTAs' own times in a stage, its median this many times the lowest's",
    )
    p.add_argument(
        "--balance-share", type=float, default=0.05, help="each heap at least this share of the CTAs (and 2)"
    )
    p.add_argument(
        "--balance-sep",
        type=float,
        default=0.8,
        help="two adjacent heaps' between-heap share of their spread (an even spread cut in two: 0.75)",
    )
    p.add_argument(
        "--idle-us",
        type=float,
        default=1.0,
        help="a CTA whose own time in a stage is under this had no task there",
    )
    p.add_argument(
        "--big-share",
        type=float,
        default=0.20,
        help="a large weight stage reads this share of the launch's bytes",
    )
    p.add_argument("--weight-copies", type=int, default=4, help="weight copies in turn (1: hot weights)")
    p.add_argument("--no-align", dest="align", action="store_false", help="no untimed step before each one")
    p.add_argument("--gate-cycles", type=int, default=4_000_000, help="GPU sleep before each step (0: none)")
    p.add_argument("--opt", action="append", default=[], help="NAME=VALUE: an adapter option (its OPTIONS)")
