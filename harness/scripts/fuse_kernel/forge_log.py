"""A forge run's rounds, read back on the CPU: what each round tried, what it measured, and what its plan argued.

`fuse_kernel triage --forge-run` reads them, beside a kernel's stages, to tell a loss the loop tunes from one it
does not reach. From KernelForge's loop log (`<tag>/logs/forge_loop.log` under the launcher's layout):

    --- Iteration N (best mean case speedup: ...)        a round
    [null control] A-vs-A noise floor X%                 the run's noise, once
    [lane N] measuring queued candidate                  which lane's candidate is measured (none: the round's
                                                         ordinary session, which follows the round's plan)
    [bench] incumbent/candidate per pair=[...]; lower bound=L; floor=F%; ...
    [KEEP] mean case speedup=...                         kept
    [REVERT] incumbent/candidate over P pairs: mean=M, lower bound=L < required R ...    measured, not kept
    [REVERT] Validation failed ...                       not correct: no measurement

and, where the run's experiments directory is beside it (`<tag>/run/workspace/forge_experiments/`), each round's
plan under `orchestration/iter_<NNN>/`: `optimization_plan.md` for the ordinary session and lane 1, `lane_<NNN>.md`
for another lane. A plan's first `Direction:` line names what the round tried; its "Expected gain" or "Expected
value" passages (to the next heading, at most 12 lines) the gain it argued, as percentages: each range's low and
high end, the plan's estimate the median of each (single percentages count where the passage gives no range).

A trial's measured gain is the mean of its incumbent/candidate pairs, less 1, in percent; under the noise where it
is below the trial's own floor (the bench's floor=, else the run's null control, else the caller's default).
"""

from __future__ import annotations

import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path

ITERATION = re.compile(r"^--- Iteration (\d+)\b")
NULL = re.compile(r"\[null control\] A-vs-A noise floor ([0-9.]+)%")
LANE = re.compile(r"\[lane (\d+)\] measuring queued candidate")
BENCH = re.compile(
    r"\[bench\] incumbent/candidate per pair=\[([^\]]*)\]; lower bound=(-?[0-9.]+); floor=([0-9.]+)%"
)
KEEP = re.compile(r"\[KEEP\] mean case speedup=([0-9.]+)x")
REVERT_PAIRS = re.compile(
    r"\[REVERT\] incumbent/candidate over (\d+) pairs: mean=([0-9.]+)x, lower bound=(-?[0-9.]+) < required ([0-9.]+)x"
)
REVERT = re.compile(r"\[REVERT\] (.*?)(?: \(\d+s\))?$")
AGENT = "[agent] Querying agent for kernel modification"
NO_CHANGE = "No tracked source changes"
DIRECTION = re.compile(r"^\s*Direction:\s*(.+?)\s*$", re.MULTILINE)
GAIN_HEAD = re.compile(r"expected (?:gain|value)|what i expect", re.IGNORECASE)
NUMBER = r"[+\-]?\d+(?:\.\d+)?"
RANGE = re.compile(rf"(?<![\w.])({NUMBER})\s*%?\s*(?:–|—|-|to)\s*\+?({NUMBER})\s*%")
SINGLE = re.compile(rf"(?<![\w.\-–])({NUMBER})\s*%")
PASSAGE_LINES = 12


@dataclass
class Trial:
    """One measured candidate (or a round that measured none)."""

    round: int
    lane: int | None = None  # None: the round's ordinary session
    decision: str = "none"  # KEEP, REVERT, FAILED (not correct), none (no candidate)
    pairs: list = field(default_factory=list)  # incumbent/candidate per pair
    lower: float | None = None
    floor_pct: float | None = None
    gain_pct: float | None = None  # mean of the pairs, less 1, in percent
    plan: str | None = None  # the plan file read, relative to the experiments directory
    direction: str | None = None  # the plan's Direction line
    estimate_pct: list | None = None  # [low, high] the plan argued
    note: str = ""
    stages: list | None = None  # the stages it aimed at (fuse_kernel triage sets them)
    plan_text: str | None = field(default=None, repr=False)  # the plan's text, not kept in JSON

    def key(self) -> str | None:
        """The direction's name: its line up to the first sentence or parenthesis."""
        return direction_key(self.direction)

    def as_json(self) -> dict:
        out = asdict(self) | {"key": self.key()}
        out.pop("plan_text")
        return out

    @classmethod
    def from_json(cls, doc: dict) -> Trial:
        names = {f for f in cls.__dataclass_fields__ if f != "plan_text"}
        return cls(**{k: v for k, v in doc.items() if k in names})


def direction_key(text: str | None) -> str | None:
    if not text:
        return None
    head = re.split(r" \(|\. | — |; ", text.replace("`", ""), maxsplit=1)[0]
    return head.strip().rstrip(".") or None


@dataclass
class History:
    log: str
    experiments: str | None
    null_pct: float | None = None
    trials: list = field(default_factory=list)

    def floor_pct(self) -> float | None:
        """The run's noise: the floor its bench judged by (the null control, at least the loop's minimum)."""
        floors = [t.floor_pct for t in self.trials if t.floor_pct is not None]
        return statistics.median(floors) if floors else self.null_pct

    def as_json(self) -> dict:
        return {
            "log": self.log,
            "experiments": self.experiments,
            "null_pct": self.null_pct,
            "floor_pct": self.floor_pct(),
            "trials": [t.as_json() for t in self.trials],
        }


def locate(given: str | Path) -> tuple[Path, Path | None]:
    """--forge-run's loop log and the run's experiments directory (None where there is none): a forge_loop.log
    (under <tag>/logs/ the experiments are <tag>/run/workspace/forge_experiments/), a tag's directory, a run
    directory (<tag>/run) or a directory holding forge_loop.log."""
    path = Path(given)
    if path.is_file():
        log = path
        tag = path.parent.parent if path.parent.name == "logs" else path.parent
    elif path.is_dir():
        for log in (
            path / "logs" / "forge_loop.log",
            path / "forge_loop.log",
            path.parent / "logs" / "forge_loop.log",
        ):
            if log.is_file():
                break
        else:
            raise FileNotFoundError(f"{given}: no forge_loop.log in it, its logs/ or beside it")
        tag = log.parent.parent if log.parent.name == "logs" else log.parent
    else:
        raise FileNotFoundError(f"{given}: no such file or directory")
    for experiments in (
        tag / "run" / "workspace" / "forge_experiments",
        tag / "workspace" / "forge_experiments",
        tag / "forge_experiments",
    ):
        if experiments.is_dir():
            return log, experiments
    return log, None


def parse_log(text: str) -> tuple[float | None, list[Trial]]:
    """The loop log's null control and its trials, in order."""
    null, trials = None, []
    current: Trial | None = None
    round_no = 0

    def close():
        nonlocal current
        if current is not None:
            if current.decision == "none" and not current.note:
                current.note = "no candidate measured"
            trials.append(current)
        current = None

    for line in text.splitlines():
        if m := ITERATION.match(line.strip()):
            close()
            round_no = int(m[1])
            current = Trial(round_no)
            continue
        if null is None and (m := NULL.search(line)):
            null = float(m[1])
        if not round_no:
            continue
        if m := LANE.search(line):
            if current is not None and current.decision != "none":
                close()
            current = Trial(round_no, lane=int(m[1]))
            continue
        if AGENT in line and current is not None and current.decision != "none":
            close()  # the round's ordinary session after a measured lane: a trial of its own
        if current is None:
            current = Trial(round_no)
        if NO_CHANGE in line:
            current.note = "no change submitted"
        if m := BENCH.search(line):
            current.pairs = [float(x) for x in m[1].split(",") if x.strip()]
            current.lower, current.floor_pct = float(m[2]), float(m[3])
            if current.pairs:
                current.gain_pct = 100 * (statistics.mean(current.pairs) - 1)
        elif m := KEEP.search(line):
            current.decision = "KEEP"
        elif m := REVERT_PAIRS.search(line):
            current.decision = "REVERT"
            current.gain_pct = 100 * (float(m[2]) - 1)
            current.lower = float(m[3])
            if current.floor_pct is None:
                current.floor_pct = 100 * (float(m[4]) - 1)
        elif "[REVERT]" in line and (m := REVERT.search(line.strip())):
            current.decision, current.note = "FAILED", m[1]
    close()
    # a round's empty record (no lane, nothing measured) beside its measured trials is dropped
    rounds_with = {t.round for t in trials if t.decision != "none"}
    return null, [t for t in trials if t.decision != "none" or t.round not in rounds_with]


def plan_of(experiments: Path | None, trial: Trial) -> Path | None:
    if experiments is None:
        return None
    folder = experiments / "orchestration" / f"iter_{trial.round:03d}"
    if trial.lane and trial.lane > 1 and (folder / f"lane_{trial.lane:03d}.md").is_file():
        return folder / f"lane_{trial.lane:03d}.md"
    return folder / "optimization_plan.md" if (folder / "optimization_plan.md").is_file() else None


def direction_of(text: str) -> str | None:
    m = DIRECTION.search(text)
    return m[1][:400] if m else None


def estimate_of(text: str) -> list | None:
    """[low, high] percent the plan's expected-gain passages argue: the median of the ranges' low ends and of their
    high ends (single percentages where a passage gives no range); None where it argues none."""
    lines = text.replace("−", "-").splitlines()
    ranges, singles = [], []
    i = 0
    while i < len(lines):
        if not GAIN_HEAD.search(lines[i]):
            i += 1
            continue
        passage = [lines[i]]
        j = i + 1
        while j < len(lines) and j - i < PASSAGE_LINES and not lines[j].lstrip().startswith("#"):
            passage.append(lines[j])
            j += 1
        body = "\n".join(passage)
        found = [(float(a), float(b)) for a, b in RANGE.findall(body)]
        ranges += found
        if not found:
            singles += [float(v) for v in SINGLE.findall(body)]
        i = j
    if ranges:
        return [statistics.median(lo for lo, _ in ranges), statistics.median(hi for _, hi in ranges)]
    if singles:
        return [statistics.median(singles)] * 2
    return None


def read(given: str | Path) -> History:
    log, experiments = locate(given)
    null, trials = parse_log(log.read_text(errors="replace"))
    for trial in trials:
        plan = plan_of(experiments, trial)
        if plan is None:
            continue
        text = plan.read_text(errors="replace")
        trial.plan, trial.plan_text = str(plan.relative_to(experiments)), text
        trial.direction = direction_of(text)
        trial.estimate_pct = estimate_of(text)
    return History(str(log), str(experiments) if experiments else None, null, trials)


def under_noise(trial: Trial, noise_pct: float) -> bool:
    """A measured trial whose gain is under its noise floor (its own floor where it has one)."""
    if trial.gain_pct is None:
        return False
    floor = trial.floor_pct if trial.floor_pct is not None else noise_pct
    return trial.gain_pct < floor


def overestimate(trial: Trial) -> float | None:
    """How many times the measured gain the plan argued (its estimate's low end over the gain; inf where the gain
    is not positive); None without an estimate or a measurement."""
    if trial.estimate_pct is None or trial.gain_pct is None or trial.estimate_pct[0] <= 0:
        return None
    return trial.estimate_pct[0] / trial.gain_pct if trial.gain_pct > 0 else float("inf")
