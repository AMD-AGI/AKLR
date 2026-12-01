"""moe/grouped_host_autotune.md line 169 (§8 "Do not let a race swallow build errors"), unmarked, pointing at
gemm/autotune.md §7:
"- Check every candidate's LDS bytes against the 160 KiB limit before timing it (`../gemm/autotune.md` §7)."

Tested on a delivered grouped kernel, the FlyDSL fused MoE for 256 experts, top-6, model dim 4096, inter 256
(aiter fused_moe, de33eb69f7382c64.json). Its per-expert stage-1 kernel holds the expert's route list in LDS:
16384 B of reduction space + 4 (R + 1) B, R = n_tokens * 6, so LDS grows with the batch, as the page's grouped
geometry does. The delivered kernel stops at 1536 routes by an assertion; moe_routes/kernel.py is the same source with
that cap lifted (one line), a candidate a race over batch sizes could build. The 160 KiB boundary then falls between
6143 tokens (163820 B) and 6144 tokens (163844 B). Each place runs in its own process (moe_routes/probe.py, its own
FlyDSL cache so LLVM compiles again, its own cwd for GPU core dumps), which reports what raised, whether the
process survived, how much of a NaN-prefilled output was written and its SNR against aiter's baseline; "ruler"
places run AKLR's timing rounds (kb.time_kernels) on the candidate instead. One reading per place per check run.
Control: the delivered kernel timed under two labels at 256 tokens (kb.point control), and the delivered kernel's
probe at 256 tokens."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "moe__grouped_host_autotune__08_8_do_not_let_a_race_swallow_build_errors",
        "page": "moe/grouped_host_autotune.md", "statements": [169]}
HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_interleave_has_swiglu_limit_gate_up_"
            "interleaved_model_dim4096_n_experts256_topk6_inter_dim256/de33eb69f7382c64.json")
LIMIT = 163840
# (n_tokens, arm, mode): the delivered kernel at a served batch, the cap-lifted candidate below the limit (256,
# 4096, 6143 = 20 B under) and over it (6144 = 4 B over, 8192 = 49156 B over), and AKLR's ruler at 4096 and 6144
PLACES = [(256, "delivered", "call"), (256, "variant", "call"), (4096, "variant", "call"), (6143, "variant", "call"),
          (6144, "variant", "call"), (8192, "variant", "call"), (4096, "variant", "time"), (6144, "variant", "time")]


def probe(n_tokens, arm, mode):
    work = Path(tempfile.mkdtemp(prefix="kb169_"))
    env = dict(os.environ, FLYDSL_RUNTIME_CACHE_DIR=str(work / "flycache"))
    try:
        p = subprocess.run([sys.executable, str(HERE / "moe_routes" / "probe.py"), str(n_tokens), arm, mode],
                           capture_output=True, text=True, timeout=600, env=env, cwd=work)
    finally:
        shutil.rmtree(work, ignore_errors=True)  # GPU core dumps land in cwd: 1.7-2 GB each
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("PROBE ")]
    if not lines:
        raise RuntimeError(f"probe {n_tokens} {arm} {mode} printed nothing: {p.stderr[-2000:]}")
    out = json.loads(lines[-1][6:])
    out["mode"] = mode
    out["survived"] = int(p.returncode == 0 and len(lines) == 2)
    out["rc"] = p.returncode
    out["fault"] = int("MEMORY_FAULT" in p.stderr or "Memory access fault" in p.stderr)
    out["stderr_hip"] = int(bool(re.search(r"hipModuleLaunchKernel.*failed", p.stderr)))
    m = re.search(r"local memory \((\d+)\) exceeds limit \((\d+)\)", p.stderr)
    out["llvm_bytes"] = int(m.group(1)) if m else None
    return out


def run():
    points, rows = [], []
    for n_tokens, arm, mode in PLACES:
        r = probe(n_tokens, arm, mode)
        rows.append(r)
        over = r["lds_formula"] > LIMIT
        place = {"op": "fused_moe", "model_dim": 4096, "n_experts": 256, "topk": 6, "inter_dim": 256,
                 "n_tokens": n_tokens, "lds_bytes": r["lds_formula"],
                 "kernel": ("delivered (route cap 1536)" if arm == "delivered"
                            else "route list in LDS, cap lifted"),
                 "launcher": "one eager call" if mode == "call" else "AKLR ruler (kb.time_kernels)"}
        common = dict(unit="flag", line=169, original=False, control=(arm == "delivered"))
        points.append(kb.value(place, [r["survived"]], what="process survived and reported (1=yes)",
                               claimed=None if over else 1, **common))
        points.append(kb.value(place, [r["fault"]], what="GPU memory access fault killed the process (1=yes)",
                               **common))
        points.append(kb.value(place, [r["stderr_hip"]], what="hipErrorIllegalState launch failure on stderr (1=yes)",
                               **common))
        points.append(kb.value(place, [r["llvm_bytes"] or 0], unit="bytes", line=169, original=False,
                               control=(arm == "delivered"), claimed=r["lds_formula"] if over else None,
                               tolerance_pct=0.0,
                               what="LDS bytes LLVM's 'local memory exceeds limit' line names (0=no line)"))
        if mode == "call" and r["survived"]:
            points.append(kb.value(place, [int(r["call"] is not None or r["sync"] is not None)],
                                   what="Python exception at the call or at synchronize (1=raised)", **common))
            points.append(kb.value(place, [r["snr_db"] if r["snr_db"] is not None else -1.0], unit="dB",
                                   what="SNR against aiter's baseline (-1 = output not fully written)",
                                   line=169, original=False, control=common["control"]))
        if mode == "time" and r["survived"]:
            points.append(kb.value(place, [int(r["time"] is None)], what="the ruler returned readings (1=yes)",
                                   **common))
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": 256}]))
    delivered = kb.load_impl(TEMPLATE)
    case = task.cases[0]
    acc = kb.accuracy(task, delivered.run, case)
    t = kb.time_kernels(task, case, {"delivered A": delivered.run, "delivered B": delivered.run})
    points.append(kb.point({"op": "fused_moe", "model_dim": 4096, "n_experts": 256, "topk": 6, "inter_dim": 256,
                            "n_tokens": 256, "kernel": "delivered (route cap 1536)"},
                           t["delivered A"], t["delivered B"], labels=("delivered A", "delivered B"),
                           control=True, line=169, original=False))
    over = [r for r in rows if r["lds_formula"] > LIMIT]
    under = [r for r in rows if r["lds_formula"] <= LIMIT]
    finding = (f"under the limit {sum(r['survived'] for r in under)}/{len(under)} places ran (SNR "
               f"{[round(r['snr_db'], 1) for r in under if r.get('snr_db') is not None]} dB); "
               f"over it {sum(r['survived'] for r in over)}/{len(over)} processes survived, "
               f"{sum(r['fault'] for r in over)}/{len(over)} died of a GPU memory fault after "
               f"{sum(r['stderr_hip'] for r in over)}/{len(over)} silent stage-1 launch failures; LLVM named "
               f"{[r['llvm_bytes'] for r in over]} B against the formula's {[r['lds_formula'] for r in over]}; "
               f"delivered SNR at 256 tokens {acc['out'].get('snr_db', acc)}")
    return {"points": points, "finding": finding, "rows": rows}
