"""pmc_round.py <run dir> <label>: the hardware counters of a forge run's kernel, one case and one counter group at a
time, into <run>/pmc/<label>/ (summary.json, report.md, and each pass's rocprofv3 output beside them), and one
``PMC <label>: ...`` line on stdout.

KernelForge's analysis step profiles when its agent chooses to, on one case and the starting kernel only; a search
that never looked (a GEMM's five rounds judged by reading its ISA) tries again what a counter would have ruled out.
This runs the task's driver (``driver.py --profile-run --profile-case CASE``, the candidate's own calls, eager, no
timer) under rocprofv3 for every case of the schema, so the rounds after it can read where a kernel waits: its L2 hit
rate, its read requests to memory, the waves it keeps in flight, the share of its wave time spent waiting to issue.

Rules it keeps (they are the profiler's, learned on gfx950):
- A group is small and of one block family: at most two TCC (L2) counters and no other block's in a pass, at most four
  SQ / GRBM counters in a pass. Five TCC counters in one pass exceed the hardware and the process aborts.
- One rocprofv3 process a pass, an output directory of its own, a finite timeout. A pass that fails (any exit but 0, a
  timeout, no output) is written down and never retried; the others go on.
- A counter ``rocprofv3 --list-avail`` does not list is left out and said.
- The device: KernelForge's lanes and probes flock <run>/workspace.forge-device-bench.lock for each benchmark. A pass
  takes the same lock for its run, waiting at most --lock-wait seconds for it (a pass that cannot get it is a failed
  one: "device busy").
- A budget (--budget seconds, 1200 by default): no pass begins once it is spent, the rest are written down as "budget
  spent". Before the loop starts nothing else runs on the card, and a profiler that fails slowly must not hold it.
- It never fails the loop: a profiler that is missing, a pass that fails or a summary it cannot write is a line, and
  the exit status stays 0 (2 only for a command it cannot read).

The dispatches of a kernel are read past the first, the warm-up, where there are three or more; a counter's value is
the median of the rest. The heaviest kernels (the sum of their dispatches' time) come first in the report.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# name: counters (one pass each). TCC is the L2: two counters at most, and no other block's in the pass.
GROUPS = {
    "l2": ["TCC_HIT_sum", "TCC_MISS_sum"],
    "ea": ["TCC_EA0_RDREQ_sum"],
    "occ": ["SQ_WAVES", "SQ_BUSY_CYCLES", "GRBM_GUI_ACTIVE", "SQ_WAVE_CYCLES"],
    "stall": ["SQ_WAIT_INST_ANY", "SQ_LDS_BANK_CONFLICT", "SQ_VALU_MFMA_BUSY_CYCLES", "SQ_WAVE_CYCLES"],
}
MAX_TCC = 2
MAX_OTHER = 4
WARM_UP_FROM = 3  # a kernel of at least this many dispatches has its first read as the warm-up
KILL_GRACE = 5.0


def _check_groups() -> None:
    for name, counters in GROUPS.items():
        tcc = [c for c in counters if c.startswith("TCC_")]
        assert len(tcc) <= MAX_TCC and (not tcc or len(tcc) == len(counters)), name
        assert len(counters) <= MAX_OTHER or tcc, name


def _cases(run: Path) -> list[str]:
    """The case ids the driver names its workloads by: a schema's variable axes in order, ``<schema>/`` before them in a
    family (several schema files)."""
    files = [run / "schema.json"] + sorted(run.glob("schema_*.json"))
    files = [f for f in files if f.is_file()]
    out = []
    for path in files:
        raw = json.loads(path.read_text(encoding="utf-8"))
        prefix = f"{raw['name']}/" if len(files) > 1 and raw.get("name") else ""
        out += [prefix + ",".join(f"{k}={v}" for k, v in w["axes"].items()) for w in raw["workloads"]]
    return out


def _available(profiler: str) -> tuple[set[str] | None, str]:
    """The counters the profiler lists, or None where it cannot say (and why)."""
    try:
        done = subprocess.run(
            [profiler, "--list-avail"], capture_output=True, text=True, timeout=120, check=False
        )
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"counter list not read: {e}"
    names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", done.stdout + done.stderr))
    wanted = {c for counters in GROUPS.values() for c in counters}
    if done.returncode or len(wanted & names) * 2 < len(wanted):
        return None, "counter list not usable: groups run as they are"
    return names, ""


class _Device:
    """KernelForge's device sentinel, taken for a pass."""

    def __init__(self, run: Path, wait: float):
        self.path = run / "workspace.forge-device-bench.lock"
        self.wait = wait
        self.handle = None

    def __enter__(self):
        self.handle = self.path.open("a")
        deadline = time.monotonic() + self.wait
        while True:
            try:
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    self.handle.close()
                    self.handle = None
                    raise TimeoutError(f"device busy: {self.path.name} held past {self.wait:g} s") from None
                time.sleep(0.2)

    def __exit__(self, *exc):
        if self.handle is not None:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()


def _pass(profiler, counters, out: Path, command: list[str], timeout: float) -> str:
    """One rocprofv3 process on the command; "" when it wrote its counters, else why not."""
    out.mkdir(parents=True, exist_ok=True)
    argv = [
        profiler,
        "--pmc",
        *counters,
        "--output-format",
        "csv",
        "-d",
        str(out),
        "-o",
        "pmc",
        "--",
        *command,
    ]
    with (out / "console.log").open("w") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            for sig, grace in ((signal.SIGTERM, KILL_GRACE), (signal.SIGKILL, KILL_GRACE)):
                with_suppress(os.killpg, proc.pid, sig)
                try:
                    proc.wait(timeout=grace)
                    break
                except subprocess.TimeoutExpired:
                    continue
            return f"timeout after {timeout:g} s"
    if rc:
        tail = (out / "console.log").read_text(errors="replace").strip().splitlines()[-1:] or [""]
        return f"exit {rc}: {tail[0][:160]}"
    if not list(out.rglob("*counter_collection.csv")):
        return "no counter_collection.csv"
    return ""


def with_suppress(fn, *args) -> None:
    try:
        fn(*args)
    except OSError:
        pass


def _read(out: Path) -> dict[str, dict]:
    """A pass's CSV as kernels: {name: {"dispatches": n, "duration_ns": median, "counters": {name: median}}}."""
    rows: dict[tuple, dict] = {}
    for path in sorted(out.rglob("*counter_collection.csv")):
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            for row in csv.DictReader(handle):
                key = (row["Process_Id"], row["Kernel_Name"], int(row["Dispatch_Id"]))
                rows.setdefault(
                    key, {"duration": int(row["End_Timestamp"]) - int(row["Start_Timestamp"]), "c": {}}
                )
                rows[key]["c"][row["Counter_Name"]] = float(row["Counter_Value"])
    by_kernel: dict[tuple, list] = {}
    for (process, kernel, dispatch), record in sorted(
        rows.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])
    ):
        by_kernel.setdefault((process, kernel), []).append(record)
    kernels: dict[str, dict] = {}
    for (_, kernel), records in by_kernel.items():
        kept = records[1:] if len(records) >= WARM_UP_FROM else records
        entry = kernels.setdefault(kernel, {"records": []})
        entry["records"] += kept
    out_kernels = {}
    for kernel, entry in kernels.items():
        records = entry["records"]
        names = sorted({n for r in records for n in r["c"]})
        out_kernels[kernel] = {
            "dispatches": len(records),
            "duration_ns": statistics.median(r["duration"] for r in records),
            "counters": {n: statistics.median(r["c"][n] for r in records if n in r["c"]) for n in names},
        }
    return out_kernels


def _derived(c: dict[str, float]) -> dict[str, float]:
    out = {}
    hit, miss = c.get("TCC_HIT_sum"), c.get("TCC_MISS_sum")
    if hit is not None and miss is not None and hit + miss > 0:
        out["l2_hit_pct"] = round(100.0 * hit / (hit + miss), 2)
    wave, gui = c.get("SQ_WAVE_CYCLES"), c.get("GRBM_GUI_ACTIVE")
    if wave is not None and gui:
        out["wave_cycles_per_gui_cycle"] = round(wave / gui, 3)
    wait = c.get("SQ_WAIT_INST_ANY")
    if wait is not None and wave:
        out["wait_inst_pct_of_wave_cycles"] = round(100.0 * wait / wave, 2)
    return out


def _head(workspace: Path) -> str:
    try:
        done = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _sources(workspace: Path) -> str:
    files = sorted(p for p in workspace.glob("*.py") if p.name != "driver.py")
    return hashlib.sha256(
        json.dumps([[p.name, p.read_text(errors="replace")] for p in files]).encode()
    ).hexdigest()


def _report(summary: dict) -> str:
    lines = [
        f"# Hardware counters, {summary['label']} (kernel {summary['sources'][:12]}, head {summary['head'] or '-'})",
        "",
        "One rocprofv3 pass a counter group and case, the candidate's own calls run eager; a counter is the median "
        "over a kernel's dispatches past its first. A kernel's time is its median dispatch under the profiler (read it "
        "for shares, not for microseconds). `wave_cycles_per_gui_cycle` is the waves the kernel keeps in flight (in "
        "the counters' units), `wait_inst_pct` the share of wave time spent waiting to issue an instruction, "
        "`l2_hit_pct` the L2's hits over hits and misses, `EA rdreq` the L2's read requests to memory, `MFMA busy` "
        "(SQ_VALU_MFMA_BUSY_CYCLES) and `LDS conflicts` (SQ_LDS_BANK_CONFLICT) the counters as the profiler counts them.",
        "",
    ]
    for case, data in summary["cases"].items():
        lines += [f"## {case}", ""]
        kernels = sorted(data["kernels"].items(), key=lambda kv: -kv[1]["duration_ns"] * kv[1]["dispatches"])
        lines += [
            "| kernel | us | dispatches | L2 hit % | EA rdreq | waves in flight | wait inst % | MFMA busy | LDS conflicts |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, k in kernels[:6]:
            c, d = k["counters"], k["derived"]

            def cell(v, spec="{:g}"):
                return "-" if v is None else spec.format(v)

            def pct(v):
                return cell(v, "{:.1f}")

            lines.append(
                f"| {name[:70]} | {k['duration_ns'] / 1000:.1f} | {k['dispatches']} | {pct(d.get('l2_hit_pct'))} | "
                f"{cell(c.get('TCC_EA0_RDREQ_sum'))} | {cell(d.get('wave_cycles_per_gui_cycle'))} | "
                f"{pct(d.get('wait_inst_pct_of_wave_cycles'))} | {cell(c.get('SQ_VALU_MFMA_BUSY_CYCLES'))} | "
                f"{cell(c.get('SQ_LDS_BANK_CONFLICT'))} |"
            )
        lines.append("")
    if summary["failed"]:
        lines += ["## Passes that did not give counters", ""]
        lines += [f"- {f['case']} / {f['group']}: {f['why']}" for f in summary["failed"]]
        lines.append("")
    if summary["skipped_counters"] or summary["notes"]:
        lines += ["## Notes", ""]
        if summary["skipped_counters"]:
            lines.append(
                f"- counters the profiler does not list, left out: {', '.join(summary['skipped_counters'])}"
            )
        lines += [f"- {n}" for n in summary["notes"]]
        lines.append("")
    return "\n".join(lines)


def collect(run: Path, label: str, *, cases, timeout, lock_wait, profiler, python, iters, budget) -> int:
    workspace = run / "workspace"
    driver = workspace / "driver.py"
    out = run / "pmc" / label
    available, note = _available(profiler)
    groups, skipped = {}, []
    for name, counters in GROUPS.items():
        kept = [c for c in counters if available is None or c in available]
        skipped += [c for c in counters if c not in kept and c not in skipped]
        if kept:
            groups[name] = kept
    summary = {
        "label": label,
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "head": _head(workspace),
        "sources": _sources(workspace),
        "groups": groups,
        "skipped_counters": skipped,
        "notes": [note] if note else [],
        "cases": {},
        "failed": [],
    }
    ok = total = 0
    started = time.monotonic()
    for case in cases:
        slug = re.sub(r"[^A-Za-z0-9_.=-]+", "_", case).strip("_")
        merged: dict[str, dict] = {}
        for name, counters in groups.items():
            total += 1
            if time.monotonic() - started >= budget:
                summary["failed"].append({"case": case, "group": name, "why": "budget spent"})
                continue
            command = [
                python,
                str(driver),
                "--profile-run",
                "--profile-case",
                case,
                "--profile-iters",
                str(iters),
            ]
            pass_dir = out / slug / name
            try:
                with _Device(run, lock_wait):
                    why = _pass(profiler, counters, pass_dir, command, timeout)
            except TimeoutError as e:
                why = str(e)
            except OSError as e:
                why = f"could not start: {e}"
            if why:
                summary["failed"].append({"case": case, "group": name, "why": why})
                continue
            try:
                kernels = _read(pass_dir)
            except (OSError, ValueError, KeyError) as e:
                summary["failed"].append({"case": case, "group": name, "why": f"csv not read: {e}"})
                continue
            ok += 1
            for kernel, data in kernels.items():
                entry = merged.setdefault(kernel, {"dispatches": 0, "duration_ns": 0.0, "counters": {}})
                entry["dispatches"] = max(entry["dispatches"], data["dispatches"])
                entry["duration_ns"] = max(entry["duration_ns"], data["duration_ns"])
                entry["counters"].update(data["counters"])
        for data in merged.values():
            data["derived"] = _derived(data["counters"])
        summary["cases"][case] = {"kernels": merged}
    summary["passes"] = {"ok": ok, "total": total}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(_report(summary), encoding="utf-8")
    hits = []
    for case, data in summary["cases"].items():
        heaviest = max(
            data["kernels"].values(), key=lambda k: k["duration_ns"] * k["dispatches"], default=None
        )
        value = heaviest["derived"].get("l2_hit_pct") if heaviest else None
        hits.append(f"{case} {'-' if value is None else f'{value:g}%'}")
    print(
        f"PMC {label}: {len(summary['cases'])} cases, {ok} of {total} passes ok; heaviest kernel L2 hit: "
        f"{', '.join(hits) or '-'} (pmc/{label}/report.md)"
    )
    return 0


def main(argv: list[str]) -> int:
    _check_groups()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("label")
    parser.add_argument(
        "--cases",
        default="",
        help="these cases only, comma-separated (the schema's, as the driver names them)",
    )
    parser.add_argument(
        "--timeout", type=float, default=300.0, help="seconds a pass may take (the first compiles the kernel)"
    )
    parser.add_argument(
        "--lock-wait", type=float, default=900.0, help="seconds to wait for the device's lock a pass"
    )
    parser.add_argument("--budget", type=float, default=1200.0, help="seconds after which no pass begins")
    parser.add_argument("--rocprofv3", default="")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--iters", type=int, default=6, help="calls of the kernel a pass makes")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    try:
        every = _cases(run)
    except (OSError, ValueError, KeyError) as e:
        print(f"PMC {args.label}: no schema in {run}: {e}", file=sys.stderr)
        return 2
    cases = [c for c in args.cases.split(",") if c] or every
    unknown = [c for c in cases if c not in every]
    if unknown:
        print(
            f"PMC {args.label}: no case {', '.join(unknown)}; the schema has {', '.join(every)}",
            file=sys.stderr,
        )
        return 2
    profiler = args.rocprofv3 or shutil.which("rocprofv3") or ""
    if not profiler or not Path(profiler).exists():
        print(f"PMC {args.label}: no rocprofv3 ({profiler or 'not on PATH'}): nothing collected")
        return 0
    try:
        return collect(
            run,
            args.label,
            cases=cases,
            timeout=args.timeout,
            lock_wait=args.lock_wait,
            profiler=profiler,
            python=args.python,
            iters=max(3, args.iters),
            budget=args.budget,
        )
    except Exception as e:  # noqa: BLE001 -- the loop goes on whatever this does
        print(f"PMC {args.label}: failed: {type(e).__name__}: {e}")
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
