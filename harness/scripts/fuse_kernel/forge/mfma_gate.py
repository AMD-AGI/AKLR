"""mfma_gate.py: the forge's mfma-hazard gate on a FlyDSL or Triton task's correctness check (container.sh 3c).

  python3 mfma_gate.py install <workspace>/driver.py   the driver's correctness check gated (again: nothing done)
  python3 mfma_gate.py check <workspace>/driver.py     the workspace's kernel scanned now (the start, or a resumed
                                                       run's incumbent): exit 1 where a HOLDING rule fails it, 0
                                                       otherwise (container.sh holds on 1 in the gate mode)
  python3 mfma_gate.py report <run>                    each kernel failed, warned at or skipped since the last report,
                                                       once a kernel, and each round the loop kept, its kernel's
                                                       verdict and c-written: a progress line; a gate gone from the
                                                       driver (WARN MFMA_GATE_LOST, once)

`fuse_kernel mfma-hazard` reads a kernel's ISA on the CPU for an MFMA whose registers something overwrites while it
may still read them. Its verdicts here, a kernel's worst:

  fail   c-written (LLVM's own rule, GCNHazardRecognizer's), the one rule a gate holds on (HOLDING). Over 1,973
         ISAs from schemas right on validate it read no false positive and one true one, which validate's 20 dB
         bound passed at 35-38 dB;
  known  every c-written on a known exception (mfma_hazard_exceptions.json beside mfma_hazard.py: each with why and
         what to do before it is served): said and recorded, never held;
  warn   scale-written or c-shifted-in, empirical: said and recorded, never held. scale-written fell to Kimi-K3.1's
         layer_post at 5 and 10 rows (15 files whose scales are rewritten 1-2 wait states after the MFMA issues,
         right on validate at 25 / 45 dB);
  skip   the scan could not read the kernel (an image with no HIP driver compiles no Triton schema): said and
         recorded with why, never held;
  pass   none of these (hints, what LLVM schedules every day, are counted in the record).

The mode (<run>/mfma_gate/mode, FORGE_MFMA_MODE): gate, the default, holds a candidate that fails, unless
<run>/mfma_gate/allow (FORGE_MFMA_ALLOW, the reason) lets it through; log says and records everything and holds
nothing. In either mode each kernel the loop keeps is marked in the records with its verdict (report: MFMA_HAZARD
KEPT), for a look before validate on a card.

container.sh copies this file, mfma_hazard.py and its exceptions beside the run (<run>/mfma_gate/), and `install` puts a few lines in
the workspace's driver.py before its `if __name__ == "__main__":` that make the driver's _run_correctness this file's
gated(). For a FlyDSL or Triton kernel the candidate's schemas are published into the checkout as the driver's
validate publishes them, compiled and scanned on the container's card (a host code that asks for a device's
tensors builds only there), on the CPU with no device visible where the card's compile fails, and removed. A held candidate prints `aklr_findings: mfma_hazard: FAIL c-written ...` and
`allclose: False` first (KernelForge reads the first `allclose:`), so the loop does not keep it, and its failures'
lines and the finding again close the output the agents see. Any other prints a `mfma_hazard:` line (its verdict,
rules, mode) and runs the driver's own check, whose verdict holds.

Each scan is a line of <run>/mfma_hazard.jsonl and a `mfma_hazard` record in the driver's accuracy log (the candidate's
record: verdict, rules, hints, mode, held or not); a kernel's scan is kept by its sources' digest
(<run>/mfma_gate/scans/). The gate is not the last word on a kernel: its bits against the reference, or the SQNR
bound, on a card are.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# beside this file in a run and in a template folder; one folder up in the skill's tree
HAZARD = next((p for p in (HERE / "mfma_hazard.py", HERE.parent / "mfma_hazard.py") if p.is_file()), None)
MARK = "# mfma_gate: the forge's mfma-hazard gate (container.sh 3c)"
NEEDED = (
    "def _run_correctness(",
    "def _publish(",
    "def kernel_sources(",
    "\nAKLR_ROOT = ",
    "\nLANGUAGE = ",
    "\nWORKSPACE = ",
    "\nimport sys\n",
)
MAIN = '\nif __name__ == "__main__":'
LANGUAGES = ("flydsl", "triton")  # the languages mfma-hazard compiles on the CPU (a Gluon kernel's is triton)
HOLDING = ("c-written",)  # mfma_hazard.HOLDING: the rules the gate mode holds on
MODES = ("log", "gate")  # mfma_hazard.MODES
DEFAULT_MODE = "gate"  # mfma_hazard.DEFAULT_MODE
SCAN_TIMEOUT = 900  # s: a compile of every workload of every schema, on the CPU
SHOWN = 12  # the failures a check lists
FIX = {
    "c-written": "keep the MFMA's C unwritten for passes - 1 wait states after it (an s_nop or an independent "
    "instruction between)",
    "scale-written": "after each scaled MFMA a scheduling barrier and an inline asm that reads its A, B, scale and "
    "C registers, then s_nop 15 four times",
    "c-shifted-in": "give the MFMA's C a register range apart from its result, or wait 4 x passes wait states "
    "after the VALU that shifts the accumulator into it",
}


def install(driver: Path) -> str:
    """The gate's lines in `driver` before its main block; what was done. Raises SystemExit on a driver it does not
    know (one without the names the gate calls)."""
    text = driver.read_text(encoding="utf-8")
    if MARK in text:
        return "the driver already gated"
    missing = [name.strip() for name in NEEDED if name not in text]
    at = text.rfind(MAIN)
    if missing or at < 0:
        raise SystemExit(
            f"{driver}: no {', '.join(missing or [MAIN.strip()])}: a driver the gate does not know"
        )
    block = (
        f"\n\n{MARK}: a candidate an MFMA rule fails is said, and in the gate mode not kept\n"
        'sys.path.insert(0, str(WORKSPACE.parent / "mfma_gate"))\n'
        "import mfma_gate  # noqa: E402\n"
        "\n"
        "_run_correctness = mfma_gate.gated(_run_correctness, globals())\n"
    )
    driver.write_text(text[:at].rstrip("\n") + block + "\n" + text[at:], encoding="utf-8")
    return "the driver's correctness check gated"


def _published(published) -> list[Path]:
    """The driver's _publish() result as a list: one path (an older driver) or one a schema."""
    return [Path(p) for p in published] if isinstance(published, (list, tuple)) else [Path(published)]


def _kinds(counts: dict) -> str:
    return ", ".join(f"{kind} {n}" for kind, n in counts.items()) or "none"


def _summary(result: dict) -> str:
    """One line: the MFMAs read, failed and warned at by rule, hinted at by kind, what was not read."""
    rules = result.get("rules", {})
    failed = {kind: n for kind, n in rules.items() if kind in HOLDING}
    warned = {kind: n for kind, n in rules.items() if kind not in HOLDING}
    text = f"{result.get('kernels', 0)} kernels, {result.get('mfmas', 0)} MFMAs: {result.get('failed', 0)} failed"
    text += f" ({_kinds(failed)})" if failed else ""
    text += f", {result.get('warned', sum(warned.values()))} warned"
    text += f" ({_kinds(warned)})" if warned else ""
    text += f", {result.get('hinted', 0)} hinted"
    if result.get("hints"):
        text += f" ({_kinds(result['hints'])})"
    if result.get("problems"):
        text += f"; not read: {' | '.join(result['problems'][:2])}"
    return text


def _run_scan(root: Path, paths: list[Path], out: Path, hidden: bool) -> dict:
    """mfma_hazard.py on `paths` (in the checkout `root`), its --json summary; a run that wrote none: rc 2."""
    result = out / "result.json"
    result.unlink(missing_ok=True)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(root), os.environ.get("PYTHONPATH")) if p),
    }
    if hidden:
        env.update(HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
    command = [sys.executable, str(HAZARD)]
    for path in paths:  # --schema takes one path a time
        command += ["--schema", str(path)]
    command += ["--out", str(out / "isa"), "--json", str(result)]
    try:
        done = subprocess.run(
            command, cwd=root, env=env, capture_output=True, text=True, timeout=SCAN_TIMEOUT
        )
        rc, text = done.returncode, done.stdout + done.stderr
    except subprocess.TimeoutExpired:
        rc, text = 2, f"the scan took more than {SCAN_TIMEOUT} s"
    (out / f"scan_{'cpu' if hidden else 'card'}.log").write_text(text.replace(f"{root}/", ""))
    if result.is_file():
        return json.loads(result.read_text())
    tail = [line.strip() for line in text.splitlines() if line.strip()][-2:]
    return {"rc": 2, "problems": tail or [f"the scan wrote no result (rc {rc})"]}


def scan(g: dict) -> dict:
    """The scan of the kernel the driver whose globals are `g` holds now: {"digest", "verdict" (fail, warn, skip or
    pass), "rules", "hints", "failures", "summary", "device"}; one the scan read kept by the sources' digest."""
    run = Path(g["WORKSPACE"]).parent
    sources = sorted(g["kernel_sources"]().items())
    digest = hashlib.sha256(json.dumps(sources).encode()).hexdigest()[:16]
    kept = run / "mfma_gate" / "scans" / f"{digest}.json"
    if kept.is_file():
        return {**json.loads(kept.read_text(encoding="utf-8")), "kept": True}
    if HAZARD is None:
        result, device = {"rc": 2, "problems": [f"no mfma_hazard.py beside {HERE}"]}, "-"
    else:
        root = Path(g["AKLR_ROOT"])
        out = run / "mfma_gate" / "isa" / digest
        out.mkdir(parents=True, exist_ok=True)
        paths = _published(g["_publish"]())
        tried = {}
        try:
            for device in ("card", "cpu"):  # the container's card first; the CPU's stand-ins where it cannot
                result = tried[device] = _run_scan(root, paths, out, device == "cpu")
                if result["rc"] in (0, 1):
                    break
        finally:
            # another kernel's file left in the checkout would be served beside the next one (the driver's rule)
            for path in paths:
                (root / path).unlink(missing_ok=True)
    rules, excepted = result.get("rules", {}), result.get("excepted", {})
    if any(n > excepted.get(rule, 0) for rule, n in rules.items() if rule in HOLDING):
        verdict = "fail"
    elif result["rc"] not in (0, 1) or result.get("problems"):
        verdict = "skip"
    elif any(rule in HOLDING for rule in rules):
        verdict = "known"  # every HOLDING failure on a known exception
    else:
        verdict = "warn" if rules else "pass"
    record = {
        "digest": digest,
        "verdict": verdict,
        "rules": rules,
        "excepted": excepted,
        "exceptions": [f"{e['scenario']} {e['kernel']}: {e['before']}" for e in result.get("exceptions", [])],
        "hints": result.get("hints", {}),
        "failures": result.get("failures", [])[:SHOWN],
        "summary": _summary(result),
        "device": "+".join(result.get("compiled_on") or []) or device,
    }
    if verdict == "skip" and HAZARD is not None:
        # why neither read it: the card's first problem (the CPU's is the summary's) and each try's output, kept
        # (the 384-row mxfp8_linear forge's card failure was gone with its ISA directory, 12-15)
        card = (tried.get("card") or {}).get("problems") or []
        if device == "cpu" and card:
            record["summary"] += f"; on the card: {card[0]}"
        logs = run / "mfma_gate" / "skipped"
        logs.mkdir(parents=True, exist_ok=True)
        for log in sorted(out.glob("scan_*.log")):
            shutil.copy(log, logs / f"{digest}_{log.name}")
        record["summary"] += f" (each try's output: mfma_gate/skipped/{digest}_scan_*.log)"
    if verdict in ("pass", "skip"):  # a failure's or a warning's ISA stays, its lines' evidence
        shutil.rmtree(run / "mfma_gate" / "isa" / digest, ignore_errors=True)
    if verdict != "skip":
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_text(json.dumps(record), encoding="utf-8")
    return record


def _setting(g: dict, name: str) -> str:
    path = Path(g["WORKSPACE"]).parent / "mfma_gate" / name
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def _mode(g: dict) -> str:
    mode = _setting(g, "mode")
    return mode if mode in MODES else DEFAULT_MODE


def _held(record: dict, mode: str, allowed: str) -> bool:
    return record["verdict"] == "fail" and mode == "gate" and not allowed


def _log(g: dict, record: dict, mode: str, allowed: str) -> None:
    """The scan a line of <run>/mfma_hazard.jsonl, and a record of the driver's accuracy log where it keeps one."""
    line = {"when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    line.update(
        {k: record.get(k) for k in ("digest", "verdict", "rules", "hints", "summary", "device", "kept")}
    )
    line.update(mode=mode, held=_held(record, mode, allowed))
    if allowed and record["verdict"] == "fail" and mode == "gate":
        line["allowed"] = allowed
    logs = [Path(g["WORKSPACE"]).parent / "mfma_hazard.jsonl"]
    if g.get("ACCURACY_LOG"):
        logs.append(Path(g["ACCURACY_LOG"]))
    for log in logs:
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "mfma_hazard", **line}) + "\n")


def _why(record: dict) -> str:
    """The verdict in words: the rules with their fixes, or why the kernel was not read."""
    if record["verdict"] == "skip" and "MULTI_RANK" in record["summary"]:
        return f"SKIP (multi-rank op, not scanned, not held): {record['summary']}"
    if record["verdict"] == "skip":
        return f"SKIP (not read, not held): {record['summary']}"
    if record["verdict"] == "pass":
        return f"pass: {record['summary']} (hints are not a verdict)"
    if record["verdict"] == "known":
        return (
            f"KNOWN {', '.join(record['rules'])} (a known exception, not held): {record['summary']}; "
            + " | ".join(record.get("exceptions", []))
        )
    fixes = "; ".join(f"{rule}: {FIX.get(rule, 'see the skill')}" for rule in record["rules"])
    rules = ", ".join(f"{r} ({'fails' if r in HOLDING else 'a warning'})" for r in record["rules"])
    return f"{record['verdict'].upper()} {rules}: {record['summary']}. The fix ({fixes})"


def _level(finding: dict) -> str:
    if finding.get("exception"):
        return "KNOWN"
    return "FAIL" if finding["rule"] in HOLDING else "WARN"


def _failures(record: dict) -> list[str]:
    return [
        f"{f['kernel']} line {f['line']} {_level(f)} {f['rule']}: {f['mfma']}"
        for f in record.get("failures", [])
    ]


def gated(run_correctness, g: dict):
    """The driver's correctness check behind the scan, for a FlyDSL or Triton kernel (another runs as it was): a
    c-written kernel not kept in the gate mode, every other verdict said and the check run."""

    def check() -> int:
        if g.get("LANGUAGE") not in LANGUAGES:
            return run_correctness()
        try:
            record = scan(g)
        except Exception as error:  # noqa: BLE001 -- a scan that cannot run is a skip, said
            record = {"digest": "-", "verdict": "skip", "rules": {}, "hints": {}, "failures": []}
            record["summary"] = f"{type(error).__name__}: {str(error)[:300]}"
        mode, allowed = _mode(g), _setting(g, "allow")
        _log(g, record, mode, allowed)
        if _held(record, mode, allowed):
            finding = f"aklr_findings: mfma_hazard: {_why(record)}"
            print(finding)
            print("allclose: False")
            for line in _failures(record):
                print(f"mfma_hazard| {line}")
            print(finding)
            sys.stdout.flush()
            return 0
        note = f" (mode {mode}{', allowed: ' + allowed if allowed and record['verdict'] == 'fail' else ''})"
        print(f"mfma_hazard: {_why(record)}{note}")
        for line in _failures(record):
            print(f"mfma_hazard| {line}")
        sys.stdout.flush()
        return run_correctness()

    return check


def check_now(driver: Path) -> int:
    """The scan of the workspace's kernel as the gate makes it; 1 where a HOLDING rule fails it, 0 otherwise."""
    sys.dont_write_bytecode = True  # no __pycache__ left in the workspace, which the loop's git reads
    spec = importlib.util.spec_from_file_location("forge_driver_of_the_gate", driver)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    g = vars(module)
    if g.get("LANGUAGE") not in LANGUAGES:
        print(f"the kernel's language is {g.get('LANGUAGE')}: not scanned")
        return 0
    record = scan(g)
    _log(g, record, _mode(g), _setting(g, "allow"))
    for line in _failures(record):
        print(line)
    print(_why(record))
    return 1 if record["verdict"] == "fail" else 0


def _imports(source: str) -> list[str]:
    """The file names `source` imports from its own package (the driver's kernel_sources rule)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            names += [f"{m}.py" for m in ([node.module] if node.module else [a.name for a in node.names])]
    return names


def _digest_at(workspace: Path, commit: str) -> str | None:
    """The digest scan() gives the kernel `commit` of the workspace holds: kernel.py and what it imports relatively,
    as the driver's kernel_sources reads them; None where git has no kernel.py at it."""
    sources: dict = {}
    pending = ["kernel.py"]
    while pending:
        name = pending.pop()
        if name in sources or name == "driver.py":
            continue
        shown = subprocess.run(
            ["git", "-C", str(workspace), "show", f"{commit}:{name}"], capture_output=True, text=True
        )
        if shown.returncode:
            continue
        sources[name] = shown.stdout
        pending += _imports(shown.stdout)
    if not sources:
        return None
    return hashlib.sha256(json.dumps(sorted(sources.items())).encode()).hexdigest()[:16]


def _kept(run: Path, done: int, scans: dict) -> tuple[list[str], int]:
    """Each round the loop kept since the `done` first (KernelForge's iteration_result events, decision KEEP): its
    kernel's scan found by digest, a progress line and a mfma_hazard_kept record (mfma_hazard.jsonl, and a line of
    mfma_hazard_kept.txt to read before validate on a card); the KEEP events read in all."""
    events = run / "workspace" / "forge_experiments" / "events.jsonl"
    keeps = []
    for raw in events.read_text(encoding="utf-8", errors="replace").splitlines() if events.is_file() else []:
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        if (
            isinstance(event, dict)
            and event.get("type") == "iteration_result"
            and event.get("decision") == "KEEP"
        ):
            keeps.append(event)
    out = []
    for event in keeps[done:]:
        commit = event.get("commit_hash") or ""
        digest = _digest_at(run / "workspace", commit) if commit else None
        scan_ = scans.get(digest) or {}
        record = {
            "type": "mfma_hazard_kept",
            "iteration": event.get("iteration", event.get("iter")),
            "commit": commit,
            "digest": digest,
            "verdict": scan_.get("verdict", "unscanned"),
            "c-written": scan_.get("rules", {}).get("c-written", 0),
            "rules": scan_.get("rules", {}),
            "mode": scan_.get("mode"),
            "summary": scan_.get("summary", "no scan of this kernel recorded"),
        }
        with (run / "mfma_hazard.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        line = (
            f"MFMA_HAZARD KEPT iter {record['iteration']} {commit[:9] or '-'} kernel {digest or '-'}: "
            f"{record['verdict']}, c-written {record['c-written']}: {record['summary']}"
        )
        with (run / "mfma_hazard_kept.txt").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        out.append(line)
    return out, len(keeps)


def report(run: Path) -> list[str]:
    """Progress lines for the kernels failed, warned at or skipped since the last report, once a kernel and verdict,
    held or not; each round the loop kept since, its kernel's verdict and c-written (_kept); the gate's loss from the
    driver, once. Hints are in the records alone."""
    log, state = run / "mfma_hazard.jsonl", run / "mfma_gate" / "reported.json"
    lines = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
    seen = json.loads(state.read_text()) if state.is_file() else {"lines": 0, "kernels": []}
    out = []
    for raw in lines[seen["lines"] :]:
        try:
            record = json.loads(raw)
        except ValueError:
            continue
        if record.get("type") != "mfma_hazard":
            continue
        key = f"{record.get('verdict')} {record.get('digest')}"
        if record.get("verdict") == "pass" or key in seen["kernels"]:
            continue
        seen["kernels"].append(key)
        rules = f" {', '.join(record.get('rules') or {})}" if record.get("rules") else ""
        how = "held" if record.get("held") else "not held"
        if record.get("allowed"):
            how += f", allowed: {record['allowed']}"
        out.append(
            f"MFMA_HAZARD {str(record.get('verdict')).upper()} {record.get('digest')}{rules} "
            f"(mode {record.get('mode')}, {how}): {record.get('summary')}"
        )
    scans = {}  # each kernel's last scan, by digest
    for raw in lines:
        try:
            record = json.loads(raw)
        except ValueError:
            continue
        if record.get("type") == "mfma_hazard" and record.get("digest"):
            scans[record["digest"]] = record
    kept, seen["keeps"] = _kept(run, seen.get("keeps", 0), scans)
    out += kept
    seen["lines"] = len(log.read_text(encoding="utf-8").splitlines()) if log.is_file() else 0
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(seen))
    lost, driver = run / "mfma_gate" / "lost", run / "workspace" / "driver.py"
    if driver.is_file() and MARK not in driver.read_text(encoding="utf-8") and not lost.exists():
        lost.touch()
        out.append(
            "WARN MFMA_GATE_LOST: the workspace's driver.py has no gate (a reset to a commit before it)"
        )
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in ("install", "check", "report"):
        print(__doc__.split("\n\n")[0], file=sys.stderr)
        return 2
    verb, path = argv[0], Path(argv[1])
    if verb == "install":
        print(install(path))
        return 0
    if verb == "check":
        return check_now(path)
    for line in report(path):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
