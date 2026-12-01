"""One place in its own process: python3 probe.py <n_tokens> <variant|delivered> [call|time].
The delivered fused-MoE kernel (256 experts, top-6, model dim 4096, inter 256) or its copy with the 1536-route cap
lifted (moe_routes/kernel.py), on AKLR's timing inputs of that n_tokens. Its stage-1 kernel allocates
4*2*NT*4*64 fp32 (NT=2: 16384 B) + (R+1) int32 of LDS, R = n_tokens * 6. Prints one JSON line: the LDS bytes that
formula gives, what raised at the call / at synchronize / at the next PyTorch kernel, how much of a NaN-prefilled
output was written, and the SNR against aiter's baseline; with "time", whether AKLR's ruler (kb.time_kernels,
4 rounds) returns readings for it. stderr is captured by the parent, which also sees a process the GPU killed."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_interleave_has_swiglu_limit_gate_up_"
            "interleaved_model_dim4096_n_experts256_topk6_inter_dim256/de33eb69f7382c64.json")
T, arm = int(sys.argv[1]), sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "call"
R = T * 6
out = {"n_tokens": T, "arm": arm, "routes": R, "lds_formula": 4 * 2 * 2 * 4 * 64 * 4 + 4 * (R + 1),
       "limit": torch.cuda.get_device_properties(0).shared_memory_per_block}


def exc(e):
    return f"{type(e).__module__}.{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"


task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": T}]))
case = task.cases[0]
kernel = kb.load_impl(TEMPLATE) if arm == "delivered" else kb.load_dir(HERE)
print("PROBE " + json.dumps(out), flush=True)  # what is known before the first launch: a killed process leaves this
if mode == "time":
    try:
        t = kb.time_kernels(task, case, {"arm": kernel.run}, rounds=4)
        out["time"] = None
        out["time_us"] = sorted(t["arm"])[len(t["arm"]) // 2]
    except BaseException as e:  # noqa: BLE001
        out["time"] = exc(e)
    print("PROBE " + json.dumps(out), flush=True)
    sys.exit(0)
with kb.card():
    ref = task.contract.baseline.baseline(**task.api_call(case))
    ref = ref["out"] if hasattr(ref, "keys") else ref
    ref = ref.clone()
    call = task.kernel_call(case)
    call["out"].fill_(float("nan"))
    torch.cuda.synchronize()
    stage = "call"
    try:
        kernel.run(**call)
        out["call"] = None
    except BaseException as e:  # noqa: BLE001
        out["call"] = exc(e)
    sys.stderr.flush()
    try:
        torch.cuda.synchronize()
        out["sync"] = None
    except BaseException as e:  # noqa: BLE001
        out["sync"] = exc(e)
    try:
        got = call["out"].cpu().double()  # a copy, not a kernel
        b = ref.cpu().double()
        fin = torch.isfinite(got)
        out["written_frac"] = float(fin.float().mean())
        d = (got[fin] - b[fin])
        noise, sig = float((d * d).sum()), float((b[fin] * b[fin]).sum())
        out["snr_db"] = (math.inf if noise == 0 else 10 * math.log10(sig / noise)) if fin.all() else None
    except BaseException as e:  # noqa: BLE001
        out["written_frac"] = exc(e)
    try:
        z = torch.ones(1024, device="cuda") * 3.0  # the next PyTorch kernel launch
        torch.cuda.synchronize()
        out["next_torch"] = None
    except BaseException as e:  # noqa: BLE001
        out["next_torch"] = exc(e)
print("PROBE " + json.dumps(out), flush=True)
