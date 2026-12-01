"""pitfalls/measured_a_different_build.md, § Symptom, line 32 (no evidence cited):
"Arms that should differ read the same, a fix seems to take with no effect, or a variant that cannot work is
reported correct. Nothing fails: every number looks like a normal reading."

Measured on this stack (FlyDSL 0.5, AKLR's launch cache that kbcheck.load_dir and AKLR's builder install) with a
bf16 dot2 GEMV (p1A's m=1 structure) at n=896, k=7168, m=1, whose K-step count is a knob. A build with 7 of the 14
K steps reads half of B and cannot be correct. The knob is edited after the first call through four channels:
  - a module global the kernel reads, edited in the same process (the launcher kept by functools.cache);
  - a closure dict, mutated in place after the first call (the same launcher object);
  - a closure dict, a new launcher built from a new dict (the channel the book's 0.3.2 cache-key section says goes
    stale, also across processes);
  - a closure int, a new launcher (the fresh build: what the edit should have produced).
Every arm is checked against the baseline (SNR) and all are timed in one paired time_kernels call."""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "pitfalls__measured_a_different_build__00_symptom", "page": "pitfalls/measured_a_different_build.md",
        "statements": [32]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = Path(__file__).resolve().parent
K = 7168
FULL, HALF = K // 512, K // 1024


def run():
    import flydsl

    points, findings = [], []
    for n in (896, 8192):  # 224 workgroups (latency-bound) and 2048 (B, 117 MB, streams from HBM)
        p, snr = _shape(n)
        points += p
        findings.append(f"n={n}: " + ", ".join(f"{label} {value:.1f} dB" for label, value in snr.items()))
    return {"points": points, "flydsl": flydsl.__version__,
            "finding": f"FlyDSL {flydsl.__version__}; SNR per arm: " + "; ".join(findings)}


def _shape(N):
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": K}, workloads=[{"m": 1}]))
    case = task.cases[0]
    mod = kb.load_dir(HERE / "gemv")
    snr = {}

    def check(label, fn):
        snr[label] = kb.accuracy(task, fn, case)["out"]["snr_db"]
        return fn

    arms = {}
    arms["full K, closure int"] = check("full K, closure int", mod.runner(mod.build_int(N, K, FULL)))
    arms["half K, closure int, fresh launcher"] = check("half K, closure int, fresh launcher",
                                                        mod.runner(mod.build_int(N, K, HALF)))
    # module global: first call at 14 steps, then the global is edited to 7 (same launcher, same process)
    mod.STEPS_G = FULL
    g = mod.runner(mod.build_global(N, K))
    check("module global before edit", g)
    mod.STEPS_G = HALF
    arms["half K edit, module global, same launcher"] = check("half K edit, module global, same launcher", g)
    mod.build_global.cache_clear()
    arms["half K edit, module global, launcher rebuilt"] = check("half K edit, module global, launcher rebuilt",
                                                                 mod.runner(mod.build_global(N, K)))
    # closure dict mutated in place after the first call
    cfg = {"steps": FULL}
    dm = mod.runner(mod.build_dict(N, K, cfg))
    check("closure dict before edit", dm)
    cfg["steps"] = HALF
    arms["half K edit, closure dict mutated, same launcher"] = check("half K edit, closure dict mutated, same launcher", dm)
    # closure dict, a new launcher from a new dict, after the 14-step dict launcher compiled
    arms["half K, closure dict, new launcher"] = check("half K, closure dict, new launcher",
                                                       mod.runner(mod.build_dict(N, K, {"steps": HALF})))

    full = "full K, closure int"
    timed = dict(arms)
    timed["full K, closure int (second label)"] = arms[full]
    times = kb.time_kernels(task, case, timed)
    place = {"op": "gemm", "n": N, "k": K, "m": 1}
    points = [kb.point({**place, "channel": "control"}, times[full], times["full K, closure int (second label)"],
                       labels=(full, "full K, closure int (second label)"), control=True, line=32)]
    claims = {  # the symptom: an edit that does not reach the timed binary reads as the unedited arm
        "half K, closure int, fresh launcher": None,
        "half K edit, module global, same launcher": "tie",
        "half K edit, module global, launcher rebuilt": None,
        "half K edit, closure dict mutated, same launcher": "tie",
        "half K, closure dict, new launcher": None,
    }
    for label, claim in claims.items():
        points.append(kb.point({**place, "channel": label}, times[full], times[label], labels=(full, label),
                               claim=claim, original=True, line=32, snr_db_b=snr[label], snr_db_a=snr[full]))
    for label, value in snr.items():
        points.append(kb.value({**place, "channel": label}, [value], what="snr_db against the baseline",
                               claimed=snr[full] if "same launcher" in label or "before edit" in label else None,
                               unit="dB", line=32))
    return points, snr
