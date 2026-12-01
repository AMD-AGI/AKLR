"""Shared by the checks of this order: a shape's task, a delivered kernel and a one-knob variant of it (written by
make_variants.py into a folder beside this file), their outputs checked against the baseline, then raced."""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
TEMPLATE = IMPLS + "gemm_n1024_k7168/339a1e8f35d37e20.json"
SNR_SLACK_DB = 3.0  # a variant's SNR may sit at most this far under the delivered kernel's own at that case

_tasks, _mods = {}, {}


def task(n, k, ms):
    key = (n, k, tuple(ms))
    if key not in _tasks:
        _tasks[key] = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
    return _tasks[key]


def delivered(rel):
    if rel not in _mods:
        _mods[rel] = kb.load_dir(kb.unpack_impl(IMPLS + rel))  # the delivered source, on the variants' load path
    return _mods[rel]


def variant(name):
    if name not in _mods:
        _mods[name] = kb.load_dir(HERE / name)
    return _mods[name]


def snr(t, run, case):
    return min(v.get("snr_db", float("-inf")) for v in kb.accuracy(t, run, case).values())


def race(points, t, m, place, arm_a, arm_b, **kw):
    """arm_* = (label, module). Both outputs checked, then timed in paired rounds; one point appended. A variant
    that fails to build or run is reported and skipped: the other places of the check still read."""
    try:
        _race(points, t, m, place, arm_a, arm_b, **kw)
    except Exception as error:  # noqa: BLE001
        print(f"  {place}: {arm_a[0]} / {arm_b[0]} failed: {type(error).__name__}: {str(error)[:300]}", flush=True)


def _race(points, t, m, place, arm_a, arm_b, *, claim, original=False, line, rounds=16, **extra):
    case = f"m={m}"
    (la, ma), (lb, mb) = arm_a, arm_b
    sa, sb = snr(t, ma.run, case), snr(t, mb.run, case)
    floor = min(sa, sb if sb != float("inf") else sa)
    ok = min(sa, sb) >= max(sa, sb) - SNR_SLACK_DB or min(sa, sb) >= 60
    print(f"{place} {la} snr {sa:.1f} dB, {lb} snr {sb:.1f} dB", flush=True)
    if not ok:
        print(f"  {place}: outputs disagree beyond {SNR_SLACK_DB} dB, not timed", flush=True)
        return
    times = kb.time_kernels(t, case, {la: ma.run, lb: mb.run}, rounds=rounds)
    p = kb.point(place, times[la], times[lb], labels=(la, lb), claim=claim, original=original, line=line,
                 snr_db=[sa, sb], **extra)
    print(f"  {la} {p['a_median']:.2f} us, {lb} {p['b_median']:.2f} us, gap {p['gap_pct']:+.2f}% -> {p['winner']}",
          flush=True)
    points.append(p)


def control(points, t, m, place, arm, *, line):
    """The same arm under two labels at one place, twice: on the same tensors (the floor of a race, whose arms share
    their tensors) and on a second allocation of the same inputs (what moves between processes and runs)."""
    label, mod = arm
    case = f"m={m}"
    call, other = t.kernel_call(case), t.kernel_call(case)
    times = kb.time_arms(t, {label: (lambda: mod.run(**call)),
                             label + " (same tensors)": (lambda: mod.run(**call)),
                             label + " (other tensors)": (lambda: mod.run(**other))}, rounds=16)
    for tag in (" (same tensors)", " (other tensors)"):
        points.append(kb.point(place, times[label], times[label + tag], labels=(label, label + tag),
                               control=True, line=line))
