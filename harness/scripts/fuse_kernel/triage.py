"""python3 -m fuse_kernel triage --report R [--forge-run F] [--out DIR]: a whole-layer kernel's losses by stage, each
told structure, tune or side branch, and whether to write a skeleton by hand before forge tunes. A single op, with no
stages to read: `triage --survey S [--census C] [--trace T] [--hits H] [--server-log L]` (fuse_kernel/triage_op.py).

A forge loop tunes what its starting kernel already does. Four kinds of change it does not make on its own: a launch
folded into another, a cross-rank protocol (a tag beside every value doubles the bytes over one link), a task cut
that leaves some CTAs two tasks where the others have one, a stage that waits for the previous stage's latest CTA.
On such a change it spends round after round under its noise (a plan arguing 1.5-3%, the round measuring 0.1%,
reverted), and a stage's latest CTA held up by a side branch reads as the stage's time while the chain never waits
for it. A person writes the smallest correct kernel with the structure changed (`fuse_kernel skeleton new`), and the
loop tunes that.

R is `fuse_kernel stages` output: a run's directory (its cases' .json and .npz, read again as `stages --report`
reads them), `stages --report --out`'s directory or its report.json. F (optional) is a forge run: its loop log, the
tag's directory or its run directory (fuse_kernel/forge_log.py). Each loss is an item: a stage of a case's launch,
or a case's launches. Its kind:

- side: stages' side flag (a tail's own CTAs end after the next stage's 90th-percentile CTA): not on the chain,
  dropped, "do not chase";
- structure, for any of these at least --min-us:
  - imbalance: the CTAs' own times in heaps, the upper --imbalance-x times the lowest or more; its us the upper
    heap's median less the mean of the CTAs with a task (the stage's time with the same work dealt evenly), at
    most the stage's time;
  - fence: the stage's earliest CTA ends after the previous stage's latest; its us the previous stage's latest
    less its 90th-percentile CTA (the straggle every consumer waits for);
  - xrank: a stage whose data crosses ranks (the adapter's "xrank", or --xrank) reading under --xrank-bw of the
    ceiling; its us the stage's time less its bytes at the ceiling;
  - link: a stage a control run showed bound by the link (--link-bound);
  - launches: a case's launches over --max-launches; its us the time from each launch's last stamp to the next
    launch's start (a launch's cost a launch where the report holds no starts);
  - forge: the forge rounds aimed at the stage (their plan's Direction words in its name; --round-stage pins a
    round) reverted --revert-rounds in a row under the noise, or one argued --estimate-x times what it measured;
- tune: the rest, a stage under --roof of the ceiling: its time less its bytes at the ceiling.

An item's us is its largest reason's (reasons overlap: one stage's straggle is the next one's fence). The table is
printed by us; triage.json holds every item (its stage, us, kind, evidence, advice), the forge rounds, the criteria
with the value used and where each default came from, and the conclusion: `skeleton: yes|no — <the largest
structure item and why>`, yes when that item is at least --skeleton-share of its launch's time.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from . import forge_log

# Every criterion a flag; the default, and where it came from, written into triage.json as used.
CRITERIA = [
    (
        "ceiling_tbs",
        6.2,
        "TB/s",
        "the HBM read ceiling stages uses: a load-only kernel on MI355X read 6.2 TB/s, plain reads of cold buffers "
        "6.0-6.3",
    ),
    (
        "roof",
        0.90,
        "share of the ceiling",
        "a stage reading at this share of the ceiling or more is at the roof (the ceiling holds within 3%): no "
        "tune item",
    ),
    (
        "min_us",
        2.0,
        "us",
        "a structure reason under this is not one: stages' --tail-min-us, under which a short stage's spread is "
        "the stamps' noise",
    ),
    (
        "imbalance_x",
        1.4,
        "x",
        "stages' --balance-ratio: the upper heap of the CTAs' own times at 1.4x the lowest; a two-rank MoE layer "
        "kernel's 6-row ug: 68 of 256 CTAs took 35.1-36.3 us, 188 took 15.5-17.8 us (2.1x), 324 tasks dealt over "
        "256 CTAs",
    ),
    (
        "xrank_bw",
        0.40,
        "share of the ceiling",
        "a cross-rank stage reading under this share is bound by its protocol or the link, not its reads: the "
        "same layer kernel's 48-row wo_b + push read 21 MB in 22 us (0.94 TB/s, 15%), each pushed value tagged "
        "(twice the bytes) over one xGMI link of 60-70 GB/s; rewritten by hand without the tag, 11 us",
    ),
    (
        "max_launches",
        1,
        "launches a call",
        "a whole layer, or an op and the quantizer before it, in one launch: a dense GEMM family's quantizer and "
        "GEMM stayed two launches through four forge rounds that tuned their tiles",
    ),
    (
        "noise_pct",
        0.21,
        "%",
        "a forge round's gain under its noise floor; a dense GEMM family's A-vs-A null control read 0.2120%; a "
        "forge log's own bench floor is used where it has one (0.10% on the two-rank layer kernel)",
    ),
    (
        "revert_rounds",
        2,
        "rounds",
        "the layer kernel's rounds 1 and 3, both on its FFN seam's hand-offs: +0.09% and +0.07% against a 0.10% "
        "floor, both reverted",
    ),
    (
        "estimate_x",
        10.0,
        "x",
        "a plan's argued gain (the low end) over the round's measured gain: the seam rounds argued 1.5-2.5% and "
        "1.5-2.75% and measured 0.09% and 0.07% (17x and 23x); 10 keeps a margin under them",
    ),
    (
        "skeleton_share",
        0.02,
        "share of the launch",
        "a structure item this share of its launch or more is worth a hand-written start: ten times a forge "
        "pair's noise (0.1-0.2%); the 48-row wo_b push's skeleton took 10 us (5%) off a 212 us launch, where "
        "forge's rounds on structure made 0.1%",
    ),
]
SIDE_SOURCE = (
    "stages' side flag: a tail's own CTAs end after the next stage's 90th-percentile CTA, so the next stage's "
    "bulk did not wait for them; the layer kernel's FFN seam gate, CTAs 160-165 at 6 rows, 4.4 us after the 90th "
    "percentile, two forge rounds on that seam under the noise"
)
STOP = set("a an and as at by for from in into is it its new of off on or per the to with".split())


@dataclass
class Criteria:
    ceiling_tbs: float = 6.2
    roof: float = 0.90
    min_us: float = 2.0
    imbalance_x: float = 1.4
    xrank_bw: float = 0.40
    max_launches: int = 1
    noise_pct: float | None = None  # None: the forge log's floor, else the default
    revert_rounds: int = 2
    estimate_x: float = 10.0
    skeleton_share: float = 0.02
    # a single op's (triage_op.OP_CRITERIA)
    done_x: float = 1.3
    structure_bw: float = 0.10
    wg_share: float = 0.25
    cus: int = 256
    far_x: float = 20.0
    min_share: float = 0.005
    shared_x: float = 2.0
    launch_us: float = 1.6
    fold_boundary_us: float = 1.9
    fold_vgpr_extra: int = 54
    residency_x: float = 0.19
    net_noise_pct: float = 1.5
    lds_kb: int = 160
    wg_waves: int = 4

    @classmethod
    def from_json(cls, doc: dict) -> Criteria:
        return cls(**{name: doc[name]["value"] for name, *_ in _all_criteria() if name in doc})

    def as_json(self, noise_used: float | None = None, mode: str = "layer") -> dict:
        from .triage_op import OP_CRITERIA, OP_SHARED

        out = {}
        if mode == "op":
            chosen = [c for c in CRITERIA if c[0] in OP_SHARED] + OP_CRITERIA
        else:
            chosen = CRITERIA
        for name, default, unit, source in chosen:
            value = noise_used if name == "noise_pct" else getattr(self, name)
            out[name] = {"value": value, "default": default, "unit": unit, "source": source}
        if mode != "op":
            out["side"] = {"value": "stages", "default": "stages", "unit": "", "source": SIDE_SOURCE}
        return out


def _all_criteria() -> list:
    from .triage_op import OP_CRITERIA

    return CRITERIA + OP_CRITERIA


# ---------------------------------------------------------------- reading stages' output


def load_report(given: str | Path, model: str = "") -> dict:
    """stages' output as report.json holds it, {case: {"model", "case", "kernel", "launch_start_us",
    "events_us", "tables"}}: a run's directory read again (its .npz, the adapter's stages now), a directory with
    report.json, report.json itself, or one case's .json of a run."""
    from . import stages

    path = Path(given)
    if path.is_dir():
        if any(path.glob("*.npz")):
            entries, _ = stages._read(path, model, stages.Limits())
            if not entries:
                raise ValueError(f"{given}: no case of the run could be read (stages --report says why)")
            return {
                name: stages.case_doc(key, meta, result, tables)
                for name, key, meta, result, tables in entries
            }
        if (path / "report.json").is_file():
            path = path / "report.json"
        else:
            cases = {p.stem: json.loads(p.read_text()) for p in sorted(path.glob("*.json"))}
            cases = {k: v for k, v in cases.items() if isinstance(v, dict) and "tables" in v}
            if not cases:
                raise ValueError(f"{given}: neither a stages run, nor report.json, nor cases with tables")
            return cases
    if not path.is_file():
        raise ValueError(f"{given}: no such file or directory")
    doc = json.loads(path.read_text())
    if "tables" in doc:
        return {path.stem: doc}
    if not all(isinstance(v, dict) and "tables" in v for v in doc.values()):
        raise ValueError(f"{given}: not a stages report (report.json: each case's tables)")
    return doc


def launch_span(doc: dict, launch: str) -> float | None:
    rows = doc["tables"].get(launch, {}).get("rows", [])
    return max((r["end_us"] for r in rows if r.get("end_us") is not None), default=None)


# ---------------------------------------------------------------- forge rounds onto stages


def words(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)*", text.lower()):
        out.add(w)
        out.update(w.split("_"))
    return {w for w in out if len(w) > 1 and w not in STOP and not w.isdigit()}


def aim(trials: list, stage_names: list[str], pins: dict[int, str]) -> dict[str, list]:
    """{stage: [trial, ...]}: each trial onto the stages its round's --round-stage pattern matches, else those whose
    names share the most words with its plan's Direction line, and of those, where the plan's text is at hand,
    the ones whose words the plan uses at least half as often as the most used (a direction named after a
    "seam" two stages carry: the plan's text names the one it works on)."""
    out: dict[str, list] = {}
    for trial in trials:
        if trial.round in pins:
            hit = [s for s in stage_names if re.search(pins[trial.round], s, re.IGNORECASE)]
        elif trial.direction:
            mine = words(trial.direction)
            score = {s: len(mine & words(s)) for s in stage_names}
            best = max(score.values(), default=0)
            hit = [s for s in stage_names if best and score[s] == best]
            if len(hit) > 1 and trial.plan_text:
                counts: dict[str, int] = {}
                for w in re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)*", trial.plan_text.lower()):
                    for part in {w, *w.split("_")}:
                        counts[part] = counts.get(part, 0) + 1
                used = {s: sum(counts.get(w, 0) for w in words(s)) for s in hit}
                most = max(used.values())
                hit = [s for s in hit if most and used[s] >= most / 2] or hit
        else:
            hit = []
        trial.stages = hit
        for s in hit:
            out.setdefault(s, []).append(trial)
    return out


def streak(trials: list, noise: float) -> int:
    """The longest run of rounds reverted under the noise, a kept round or one over the noise ending it."""
    best = run = 0
    for t in sorted(trials, key=lambda t: (t.round, t.lane or 0)):
        if t.decision == "KEEP" or (t.decision == "REVERT" and not forge_log.under_noise(t, noise)):
            run = 0
        elif t.decision == "REVERT":
            run += 1
            best = max(best, run)
    return best


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v:+.2f}%"


def trial_text(t) -> str:
    est = f", argued {t.estimate_pct[0]:g}-{t.estimate_pct[1]:g}%" if t.estimate_pct else ""
    return f"round {t.round}{f' lane {t.lane}' if t.lane else ''} {t.decision} {_pct(t.gain_pct)}{est}"


# ---------------------------------------------------------------- items


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _ctas(ctas: list[int]) -> str:
    from .stages import _cta_list

    return _cta_list(ctas)


def stage_item(
    case, launch, row, rows, found, crit: Criteria, noise, xrank_re, link_re, aimed
) -> dict | None:
    dur = row.get("dur_us")
    if dur is None or dur <= 0:
        return None
    ceiling = crit.ceiling_tbs
    mb = row.get("bytes", 0) / 1e6
    floor_us = row.get("bytes", 0) / ceiling / 1e6
    tbs = row.get("tbs")
    share = tbs / ceiling if tbs is not None else None
    item = {
        "id": f"{case}/{launch}/{_slug(row['stage'])}",
        "case": case,
        "launch": launch,
        "stage": row["stage"],
        "us": 0.0,
        "kind": "tune",
        "reasons": [],
        "evidence": [],
        "advice": "",
        "row": {
            "dur_us": dur,
            "dur90_us": row.get("dur90_us"),
            "mb": mb,
            "tbs": tbs,
            "ceiling_share": share,
            "flags": row.get("flags", []),
        },
        "forge_rounds": [],
    }
    ev = item["evidence"]
    ev.append(
        f"{dur:.1f} us (dur90 {row['dur90_us']:.1f})" if row.get("dur90_us") is not None else f"{dur:.1f} us"
    )
    if mb:
        ev[-1] += f", {mb:.1f} MB at {tbs:.2f} TB/s, {100 * share:.0f}% of the {ceiling:g} TB/s ceiling"
    kinds = {f["kind"]: f for f in found}
    reasons = []

    side = kinds.get("side")
    if side is not None:
        tail = kinds.get("tail") or {}
        late = tail.get("late_us", dur - (row.get("dur90_us") or 0.0))
        item.update(kind="side", us=late)
        ev.append(
            f"side branch: {_ctas(side['ctas'])} end at {side['ctas_end_us']:.1f} us, after {side['next']}'s "
            f"90th-percentile CTA at {side['next_p90_us']:.1f} us: the next stage's bulk did not wait for them"
        )
        item["advice"] = (
            f"do not chase: not on the chain; its {late:.1f} us past the 90th percentile is {_ctas(side['ctas'])}'s, "
            "which the next stage does not wait for"
        )
    bal = row.get("balance") or {}
    heaps = bal.get("heaps") or []
    if len(heaps) > 1 and bal.get("upper_x") and bal["upper_x"] >= crit.imbalance_x:
        mean = sum(h["ctas"] * h["median_us"] for h in heaps) / sum(h["ctas"] for h in heaps)
        loss = min(heaps[0]["median_us"] - mean, dur)
        text = ", ".join(f"{h['ctas']} take {h['p10_us']:.1f}-{h['p90_us']:.1f} us" for h in heaps)
        idle = f"; {bal['idle']} had no task" if bal.get("idle") else ""
        why = (
            f"imbalance {bal['upper_x']:.1f}x: of {bal['ctas']} CTAs {text}{idle}; dealt evenly about {mean:.1f} us "
            f"a CTA, {loss:.1f} us off the stage"
        )
        reasons.append(("imbalance", loss, why))
    fence = kinds.get("fence")
    if fence is not None:
        before = next((r for r in rows if r["stage"] == fence["after"]), None)
        ref = None if before is None else (before.get("p90_us") or before.get("median_us"))
        if before is not None and ref is not None and before.get("end_us") is not None:
            straggle = max(0.0, before["end_us"] - ref)
            why = (
                f"fence: its earliest CTA ends {fence['wait_us']:.1f} us after {fence['after']}'s latest; "
                f"{fence['after']}'s latest CTA is {straggle:.1f} us after its 90th percentile, which every consumer "
                "waits for"
            )
            reasons.append(("fence", straggle, why))
    crosses = bool(row.get("xrank")) or bool(xrank_re and xrank_re.search(row["stage"]))
    if crosses and share is not None and share < crit.xrank_bw:
        why = (
            f"crosses ranks: {mb:.1f} MB in {dur:.1f} us, {tbs:.2f} TB/s, {100 * share:.0f}% of the ceiling (under "
            f"{100 * crit.xrank_bw:.0f}%): its protocol or the link binds, not its reads ({floor_us:.1f} us at the "
            "ceiling)"
        )
        reasons.append(("xrank", dur - floor_us, why))
    if link_re and link_re.search(row["stage"]):
        reasons.append(("link", dur - floor_us, "a control run showed it bound by the link (--link-bound)"))
    tune = dur - floor_us if share is None or share < crit.roof else 0.0
    gap = kinds.get("gap")
    if gap is not None:
        ev.append(
            f"gap before it: {gap['from_us']:.1f}-{gap['to_us']:.1f} us ({100 * gap['share']:.0f}% of {launch}) "
            f"read {gap['mb']:.1f} MB, {100 * gap['ceiling']:.0f}% of the ceiling: its weights could stream meanwhile"
        )
    tail = kinds.get("tail")
    if tail is not None and side is None:
        who = f"{_ctas(tail['ctas'])} alone" if tail.get("ctas") else "the latest CTA"
        ev.append(f"tail: {who} end {tail['late_us']:.1f} us after the {tail['ref']}")
    trials = aimed.get(row["stage"], [])
    if trials:
        item["forge_rounds"] = [t.round for t in trials]
        ev.append("forge rounds aimed here: " + "; ".join(trial_text(t) for t in trials))
        n = streak(trials, noise)
        over = [t for t in trials if (forge_log.overestimate(t) or 0) >= crit.estimate_x]
        why = []
        if n >= crit.revert_rounds:
            why.append(f"{n} rounds in a row reverted under the {noise:g}% noise")
        if over:
            why.append(
                "; ".join(
                    f"round {t.round} argued {forge_log.overestimate(t):.0f}x what it measured" for t in over
                )
            )
        if why:
            others = max([tune] + [r[1] for r in reasons])
            reasons.append(("forge", others, "forge does not reach it: " + "; ".join(why)))
    item["reasons"] = [{"reason": r, "us": us, "evidence": text} for r, us, text in reasons]
    ev.extend(text for _, _, text in reasons)
    if item["kind"] == "side":
        return item
    big = [r for r in reasons if r[1] >= crit.min_us]
    if big:
        top = max(big, key=lambda r: r[1])
        item.update(kind="structure", us=top[1], advice=ADVICE[top[0]])
        return item
    if tune <= 0:
        return None
    item.update(us=tune, advice=ADVICE["gap" if gap is not None else "tune"])
    return item


ADVICE = {
    "imbalance": "deal the tasks evenly: a task count that is not a multiple of the CTAs leaves a remainder round "
    "(another cut, or a queue for the remainder), or CTAs that also do another stage's work",
    "fence": "let the stage start on what it reads: a flag a producer tile in place of the wait for every "
    "producer, so the straggle overlaps",
    "xrank": "count the bytes that cross ranks against the link: no tag word beside each value, fewer and larger "
    "writes, one flag a tile; then the stage reads at its weights' rate",
    "link": "count the bytes that cross ranks against the link first: fewer bytes, then fewer and larger writes",
    "launches": "fold the launches into one: write the skeleton by hand, then FORGE_MAX_LAUNCHES holds the loop "
    "to it",
    "forge": "forge's rounds here did not reach it: write the change by hand as the start",
    "gap": "tune: stream its weights in the gap before it, then the stage's own parameters",
    "tune": "tune: the stage's own parameters (tiles, waves, the depth of its prefetch)",
}


def launch_item(case: str, doc: dict, crit: Criteria) -> dict | None:
    from .chains import LAUNCH_US

    launches = [k for k, t in doc["tables"].items() if any(r.get("end_us") is not None for r in t["rows"])]
    if len(launches) <= crit.max_launches:
        return None
    starts = doc.get("launch_start_us") or {}
    gaps, ev = [], [f"{len(launches)} launches ({', '.join(launches)}) a call, over {crit.max_launches}"]
    for a, b in zip(launches, launches[1:]):
        end = launch_span(doc, a)
        if a in starts and b in starts and end is not None:
            gap = starts[b] - (starts[a] + end)
            gaps.append(max(0.0, gap))
            ev.append(
                f"{a}'s last stamp {starts[a] + end:.1f} us, {b} starts {starts[b]:.1f} us: {gap:.1f} us between"
            )
    us = sum(gaps) if gaps else LAUNCH_US * (len(launches) - crit.max_launches)
    if not gaps:
        ev.append(f"the report holds no launch starts: {LAUNCH_US:g} us a launch")
    return {
        "id": f"{case}/launches",
        "case": case,
        "launch": "+".join(launches),
        "stage": "launches",
        "us": us,
        "kind": "structure" if us >= crit.min_us or not gaps else "tune",
        "reasons": [{"reason": "launches", "us": us, "evidence": ev[0]}],
        "evidence": ev,
        "advice": ADVICE["launches"],
        "row": {"launches": len(launches)},
        "forge_rounds": [],
    }


def classify(docs: dict, crit: Criteria, trials=(), noise: float = 0.21, xrank=None, link=None, pins=None):
    """Every item of every case, by us (largest first)."""
    xrank_re = re.compile(xrank, re.IGNORECASE) if xrank else None
    link_re = re.compile(link, re.IGNORECASE) if link else None
    names = sorted({r["stage"] for d in docs.values() for t in d["tables"].values() for r in t["rows"]})
    aimed = aim(list(trials), names, pins or {})
    items = []
    for case, doc in docs.items():
        for launch, table in doc["tables"].items():
            found: dict[str, list] = {}
            for f in table.get("findings", []):
                found.setdefault(f["stage"], []).append(f)
            for row in table["rows"]:
                item = stage_item(
                    case,
                    launch,
                    row,
                    table["rows"],
                    found.get(row["stage"], []),
                    crit,
                    noise,
                    xrank_re,
                    link_re,
                    aimed,
                )
                if item is not None:
                    items.append(item)
        if (item := launch_item(case, doc, crit)) is not None:
            items.append(item)
    items.sort(key=lambda i: -i["us"])
    return items


def conclude(items: list[dict], docs: dict, crit: Criteria) -> dict:
    structure = [i for i in items if i["kind"] == "structure"]
    if not structure:
        top = next((i for i in items if i["kind"] != "side"), None)
        rest = (
            f"the largest loss is {top['id']} ({top['kind']}, {top['us']:.1f} us): forge's to tune"
            if top
            else ""
        )
        return {
            "yes": False,
            "item": None,
            "line": "skeleton: no — no structure item" + (f"; {rest}" if rest else ""),
        }
    top = structure[0]
    doc = docs[top["case"]]
    if top["stage"] == "launches":
        starts = doc.get("launch_start_us") or {}
        last = list(doc["tables"])[-1]
        span = (starts.get(last, 0.0) + (launch_span(doc, last) or 0.0)) or None
        where = "the call"
    else:
        span, where = launch_span(doc, top["launch"]), top["launch"]
    share = top["us"] / span if span else None
    why = max(top["reasons"], key=lambda r: r["us"])["evidence"]
    pct = f" ({100 * share:.0f}% of {where})" if share is not None else ""
    if share is not None and share < crit.skeleton_share:
        return {
            "yes": False,
            "item": top["id"],
            "line": f"skeleton: no — the largest structure item, {top['id']}, is {top['us']:.1f} us{pct}, under "
            f"{100 * crit.skeleton_share:g}%: {why}",
        }
    return {
        "yes": True,
        "item": top["id"],
        "line": f"skeleton: yes — {top['id']}, {top['us']:.1f} us{pct}: {why}",
    }


# ---------------------------------------------------------------- forge history into directions


def directions(trials: list, noise: float) -> tuple[list[dict], list[dict]]:
    """(excluded, done): the directions reverted under the noise, by direction (their rounds together), and the
    kept rounds."""
    excluded: dict[str, dict] = {}
    done = []
    for t in trials:
        key = t.key() or f"round {t.round}" + (f" lane {t.lane}" if t.lane else "")
        if t.decision == "KEEP":
            done.append({"direction": key, "round": t.round, "gain_pct": t.gain_pct, "stages": t.stages})
        elif t.decision == "REVERT" and forge_log.under_noise(t, noise):
            empty = {"direction": key, "rounds": [], "gains_pct": [], "floor_pct": [], "estimates_pct": []}
            e = excluded.setdefault(key, empty | {"stages": []})
            e["rounds"].append(t.round)
            e["gains_pct"].append(t.gain_pct)
            e["floor_pct"].append(t.floor_pct if t.floor_pct is not None else noise)
            e["estimates_pct"].append(t.estimate_pct)
            e["stages"] = sorted(set(e["stages"]) | set(t.stages or []))
    return list(excluded.values()), done


# ---------------------------------------------------------------- output


def _short(item: dict) -> str:
    parts = []
    for r in sorted(item["reasons"], key=lambda r: -r["us"]):
        if r["reason"] == "imbalance":
            parts.append(f"imbalance {r['us']:.1f}")
        else:
            parts.append(f"{r['reason']} {r['us']:.1f}")
    if item["kind"] == "side":
        return "side branch: do not chase"
    if item["kind"] == "tune":
        share = item["row"].get("ceiling_share")
        lead = "tune" + (
            f" ({100 * share:.0f}% of ceiling)" if share is not None and item["row"].get("mb") else ""
        )
        return ", ".join([lead] + [p for p in parts if not p.startswith("forge")])
    return ", ".join(parts)


def render(report: str, items: list[dict], history, excluded, done, verdict, crit, noise, top: int) -> str:
    lines = [f"== triage of {report} (ceiling {crit.ceiling_tbs:g} TB/s; an item's us its largest reason's)"]
    lines.append(f"   {'#':>3} {'us':>6}  {'kind':<10} {'case':<10} {'launch':<7} {'stage':<26} why")
    for n, i in enumerate(items[:top], 1):
        lines.append(
            f"   {n:>3} {i['us']:6.1f}  {i['kind']:<10} {i['case'][:10]:<10} {i['launch'][:7]:<7} "
            f"{i['stage'][:25]:<26} {_short(i)}"
        )
    if len(items) > top:
        lines.append(f"   ... {len(items) - top} more in triage.json")
    if history is not None:
        lines.append(f"\n== forge rounds ({history.log}; noise floor {noise:g}%)")
        for t in history.trials:
            ratio = forge_log.overestimate(t)
            argued = f" argued {t.estimate_pct[0]:g}-{t.estimate_pct[1]:g}%" if t.estimate_pct else ""
            if ratio is not None:
                argued += f" ({ratio:.0f}x)" if ratio != float("inf") else " (gain not positive)"
            aimed = f" -> {', '.join(t.stages)}" if t.stages else ""
            lines.append(
                f"   {t.round:>3} {f'lane {t.lane}' if t.lane else '':<6} {t.decision:<7}{_pct(t.gain_pct):>9}{argued}  "
                f"{t.key() or t.note or '(no plan)'}{aimed}"
            )
        for e in excluded:
            gains = ", ".join(_pct(g) for g in e["gains_pct"])
            lines.append(
                f"   excluded: {e['direction']} (rounds {', '.join(map(str, e['rounds']))}: {gains})"
            )
        for d in done:
            lines.append(f"   kept: {d['direction']} (round {d['round']}: {_pct(d['gain_pct'])})")
    lines.append("")
    lines.append(verdict["line"])
    return "\n".join(lines)


def run(args) -> int:
    if not args.report and not (args.survey or args.census or args.launches):
        why = (
            "triage needs --report (a whole-layer kernel's stages) or --survey / --census / --launches (an op's "
            "sites, its launches)"
        )
        print(why, file=sys.stderr)
        return 1
    crit = Criteria(**{name: getattr(args, name) for name, *_ in _all_criteria()})
    if not args.report:
        return run_op(args, crit)
    try:
        docs = load_report(args.report, args.model)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    history = None
    if args.forge_run:
        try:
            history = forge_log.read(args.forge_run)
        except FileNotFoundError as error:
            print(error, file=sys.stderr)
            return 1
    default_noise = next(d for n, d, *_ in CRITERIA if n == "noise_pct")
    noise = crit.noise_pct
    if noise is None:
        noise = (
            history.floor_pct() if history is not None and history.floor_pct() is not None else default_noise
        )
    pins = {}
    for pin in args.round_stage:
        n, _, pattern = pin.partition("=")
        if not n.strip().isdigit() or not pattern:
            print(f"--round-stage {pin}: N=STAGE_PATTERN", file=sys.stderr)
            return 1
        pins[int(n)] = pattern
    trials = history.trials if history is not None else []
    items = classify(docs, crit, trials, noise, args.xrank, args.link_bound, pins)
    excluded, done = directions(trials, noise)
    verdict = conclude(items, docs, crit)
    print(render(str(args.report), items, history, excluded, done, verdict, crit, noise, args.top))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        doc = {
            "format": "fuse-kernel-triage/1",
            "report": str(args.report),
            "forge_run": str(args.forge_run) if args.forge_run else None,
            "criteria": crit.as_json(noise),
            "xrank": args.xrank or None,
            "link_bound": args.link_bound or None,
            "round_stage": {str(k): v for k, v in pins.items()},
            "cases": {
                name: {"launches": list(d["tables"]), "case": d.get("case")} for name, d in docs.items()
            },
            "items": items,
            "forge": history.as_json() if history is not None else None,
            "excluded": excluded,
            "done": done,
            "skeleton": verdict,
        }
        (out / "triage.json").write_text(json.dumps(doc, indent=1) + "\n")
        print(f"\nwrote {out / 'triage.json'}")
    return 0


def run_op(args, crit: Criteria) -> int:
    """A single op's sites (triage_op.py)."""
    from . import triage_op as op

    try:
        level_rows, site_rows = op.rows_given(args.rows)
        levels, floors = op.load_survey(args.survey, level_rows) if args.survey else ({}, {})
        if args.floors:
            extra = json.loads(Path(args.floors).read_text())
            floors = {**floors, **extra.get("floors", extra)}
        census = op.load_census(args.census) if args.census else []
        grids, traced, cus = op.load_traces(args.trace)
        grids.update(op.workgroups_given(args.workgroups))
        hit_rows = op.load_hits(args.hits) if args.hits else None
        shared = op.load_shared_reads(args.shared_reads)
        logged = op.load_server_log(args.server_log) if args.server_log else {}
        launched = op.load_launches(args.launches)
        calls = op.load_call_us(args.call_us)
        given_regs = op.launch_regs_given(args.launch_regs)
        folded = op.fold_regs(args.fold_vgpr)
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    if cus and args.cus == Criteria.cus:
        crit.cus = cus
    if args.forge_run:
        print(
            "--forge-run is read with --report (a layer kernel's stages); an op's sites take none",
            file=sys.stderr,
        )
    items = op.classify(
        levels, floors, crit, census, grids, hit_rows, args.hits_op, logged, site_rows, traced, shared=shared
    )
    if not levels:
        items = op.census_items(census, crit) if census else []
    if launched:
        if not calls:
            print("--launches needs each case's call time (--call-us): no boundary read", file=sys.stderr)
        warn = lambda text: print(text, file=sys.stderr)  # noqa: E731
        items = sorted(
            items
            + op.boundary_items(
                launched,
                calls,
                floors,
                crit,
                args.calls_per_step,
                args.prefetchable,
                warn,
                given_regs,
                folded,
            ),
            key=lambda i: -i["us"],
        )
    verdict = op.conclude(items, levels, crit)
    source = args.survey or args.census or ", ".join(args.launches)
    print(op.render(str(source), items, verdict, crit, args.top))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        doc = {
            "format": "fuse-kernel-triage/1",
            "mode": "op",
            "survey": str(args.survey) if args.survey else None,
            "census": str(args.census) if args.census else None,
            "trace": args.trace or None,
            "hits": str(args.hits) if args.hits else None,
            "shared_reads": args.shared_reads or None,
            "hits_op": args.hits_op,
            "server_log": str(args.server_log) if args.server_log else None,
            "launches": args.launches or None,
            "call_us": args.call_us or None,
            "calls_per_step": args.calls_per_step if args.launches else None,
            "prefetchable": args.prefetchable or None,
            "launch_regs": args.launch_regs or None,
            "fold_vgpr": args.fold_vgpr or None,
            "criteria": crit.as_json(mode="op"),
            "cases": {
                f"c{c}": {"rows": lv.rows, "step_us": lv.step_us, "launches": []} for c, lv in levels.items()
            },
            "items": items,
            "forge": None,
            "excluded": [],
            "done": [],
            "skeleton": verdict,
        }
        (out / "triage.json").write_text(json.dumps(doc, indent=1) + "\n")
        print(f"\nwrote {out / 'triage.json'}")
    return 0


def add_arguments(p) -> None:
    p.add_argument(
        "--report",
        default="",
        help="stages output: a run's directory, report.json or the directory holding it",
    )
    p.add_argument(
        "--survey", default="", help="an op's sites: survey.sh's output directory, or its summary.md"
    )
    p.add_argument(
        "--census", default="", help="fuse_kernel census's lines: the kernels a call of each op launches"
    )
    p.add_argument(
        "--trace",
        action="append",
        default=[],
        metavar="[c<N>=]PATH",
        help="workgroups a launch and rows a call: rocprofv3's kernel_trace.csv, or a trace whose kernel events carry "
        "a grid or name their op's recorded shapes; c<N>= for one level's (none: every level's)",
    )
    p.add_argument(
        "--workgroups",
        action="append",
        default=[],
        metavar="FAMILY=N|FAMILY=c<N>:<wg>,...",
        help="a family's grid by hand: one for every level, or a level each",
    )
    p.add_argument(
        "--hits",
        default="",
        help="fuse_kernel hits' output, its text or routes --hits' JSON {experts: {rows: distinct}}: the rows routed",
    )
    p.add_argument("--hits-op", default="moe", help="the ops --hits speaks for (a pattern on the op's name)")
    p.add_argument(
        "--shared-reads",
        action="append",
        default=[],
        metavar="FAMILY=FILE",
        help="the pages a family's calls read, all over distinct by rows (fuse_kernel hits --calls --shared's "
        '"shared_reads", or its output): a request\'s rows reading the same pages --shared-x times over is structure',
    )
    p.add_argument(
        "--server-log", default="", help="the server's log (AKLR_TRACE=all): the rows each op was asked at"
    )
    p.add_argument(
        "--floors", default="", help="a catalogue (or floors.json) whose floors add to the survey's"
    )
    p.add_argument(
        "--rows",
        action="append",
        default=[],
        metavar="c<N>=R|FAMILY:c<N>=R",
        help="a level's rows a call where the survey has none, or a family's own rows at a level (a draft's kernel "
        "runs its own rows, not the verify's); comma-separated, repeatable",
    )
    p.add_argument(
        "--launches",
        action="append",
        default=[],
        metavar="FILE",
        help="an op's own launches a call: a forge analysis's kernel_trace_summary.json ({case: {kernel: {median_us, "
        "grid_wg, vgpr, lds}}}, launch order), read with --call-us: the time between them (a boundary item)",
    )
    p.add_argument(
        "--call-us",
        action="append",
        default=[],
        metavar="FILE|CASE=US",
        help="each case's call time: a forge's orchestration context.json (cases[].latency_ms), {case: us}, or "
        "CASE=US by hand (r64=58.9); repeatable",
    )
    p.add_argument(
        "--calls-per-step",
        type=float,
        default=1.0,
        help="the op's calls a decode step, for a boundary's room a step (default 1: a call's)",
    )
    p.add_argument(
        "--prefetchable",
        default="",
        help="a pattern on the families of an op's later launches that read only their own weights (loadable before "
        "a wait), where no floor says so",
    )
    p.add_argument(
        "--launch-regs",
        action="append",
        default=[],
        metavar="FAMILY=VGPRS[+AGPRS][:LDS]",
        help="a launch's registers (and LDS bytes) where its --launches record has none, for the residency a fold "
        "costs; without them a boundary is not priced, never a structure item",
    )
    p.add_argument(
        "--fold-vgpr",
        default="",
        metavar="N|ISA",
        help="the folded kernel's VGPRs where known: a number, or its compiled assembly (FlyDSL's 21_final_isa.s: "
        ".vgpr_count, .agpr_count, .group_segment_fixed_size); else the largest launch's and --fold-vgpr-extra",
    )
    p.add_argument(
        "--forge-run", default="", help="a forge run: its forge_loop.log, the tag's or the run's directory"
    )
    p.add_argument("--out", default="", help="where triage.json goes")
    p.add_argument("--model", default="", help="the adapter's key, for a run written without one")
    for name, default, unit, source in _all_criteria():
        flag = "--" + name.replace("_", "-")
        kind = int if isinstance(default, int) and not isinstance(default, bool) else float
        unit = unit.replace("%", "%%")  # argparse formats help with %: Python 3.14 refuses a bare one at once
        if name == "noise_pct":
            p.add_argument(
                flag, type=float, default=None, help=f"{unit}; default the forge log's floor, else {default}"
            )
        else:
            p.add_argument(flag, type=kind, default=default, help=f"{unit} (default {default})")
    p.add_argument(
        "--xrank", default="", help="a pattern of stage names whose data crosses ranks, beyond the adapter's"
    )
    p.add_argument(
        "--link-bound", default="", help="a pattern of stage names a control run showed bound by the link"
    )
    p.add_argument(
        "--round-stage",
        action="append",
        default=[],
        metavar="N=PATTERN",
        help="forge round N aimed at the stages matching PATTERN (in place of its plan's Direction words)",
    )
    p.add_argument("--top", type=int, default=25, help="rows of the table printed (triage.json holds all)")
