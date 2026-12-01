"""gemm/measurement.md §6 "Apparatus traps", line 156 (E21, E43):
"Output-buffer placement alone can move the same binary by up to 10-15% on a quantization kernel; how much depends
on kernel and shape (a Triton MXFP8 quantizer up to 10% across separately allocated outputs, within 0.51% with one
shared output; PyTorch's bf16->fp8 cast within 1.3%). Share buffers across arms and pre-warm all of them; per-arm
allocation in a tuning sweep biases the winner."

Arms: one binary, one shared input, each arm writing outputs of its own: a separate allocation per arm with the
output at a byte offset inside it (0, 4 KiB, 64 KiB, 1 MiB + 4 KiB, 37 MB, 211 MB); every output pre-warmed by a call
before timing. Kernels: aiter's Triton MXFP8 quantizer (_convert_to_mxfp8_kernel, E43's shapes), the delivered HIP
MXFP8 per-group quantizer of AKLR, PyTorch's bf16 -> fp8 copy_. The arm writing offset 0 is compared with each other
placement; the control is the offset-0 arm under two labels.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__06_6_apparatus_traps", "page": "gemm/measurement.md", "statements": [156]}
LINE = 156
HIP_T = "/exp/aklr/aklr/plugins/aiter/provider/quant/impls/hip/per_group_quant_mxfp8_hidden_size7168/8480caae0c25689c.json"
OFFSETS = {"out@+0": 0, "out@+4KiB": 4096, "out@+64KiB": 65536, "out@+1MiB+4KiB": (1 << 20) + 4096,
           "out@+37MB": 37_000_448, "out@+211MB": 211_001_344}


def _at(like, off):
    import torch
    nbytes = like.numel() * like.element_size()
    raw = torch.empty(nbytes + off, dtype=torch.uint8, device=like.device)
    view = raw[off:off + nbytes].view(like.dtype).view(like.shape)
    view._kb_keep = raw
    return view


def _spread(place, times, original=False):
    import statistics
    pts = [kb.point(place, times["out@+0"], times[l], labels=("output at offset 0", f"output {l}"), line=LINE,
                    original=original)
           for l in times if l != "out@+0"]
    meds = [statistics.median(v) for v in times.values()]
    pts.append(kb.value(place, [100.0 * (max(meds) - min(meds)) / min(meds)], unit="%", line=LINE,
                        what="spread of medians over separately allocated outputs", original=original))
    return pts


def run():
    import torch
    points = []
    from aiter.ops.triton.quant.quant_mxfp8 import convert_to_mxfp8, _convert_to_mxfp8_kernel
    task = kb.Task(kb.schema_text(HIP_T, workloads=[{"n_tokens": 16384}, {"n_tokens": 1792}]))
    g = torch.Generator(device="cuda").manual_seed(0)
    f8 = torch.float8_e4m3fn

    def triton_q(x, y, s):
        M, N = x.shape
        _convert_to_mxfp8_kernel[(M // 64, N // 64)](
            x, y, s, x.stride(0), x.stride(1), y.stride(0), y.stride(1), s.stride(0), s.stride(1), 0, 0,
            BLOCK_M=64, BLOCK_N=64, QUANT_BLOCK_SIZE=32, IS_2D_BLOCK=False, USE_SR=False, USE_ASM=True,
            num_warps=4, waves_per_eu=2, num_stages=2)

    for M, N in ((16384, 7168), (8192, 4096), (16384, 14336)):
        x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16, generator=g)
        y_ref, s_ref = convert_to_mxfp8(x, f8)
        outs = {l: (_at(y_ref, o), _at(s_ref, o)) for l, o in OFFSETS.items()}
        for y, s in outs.values():
            triton_q(x, y, s)
            torch.cuda.synchronize()
            assert torch.equal(y.view(torch.uint8), y_ref.view(torch.uint8)) and torch.equal(s, s_ref)
        arms = {l: (lambda y=y, s=s: triton_q(x, y, s)) for l, (y, s) in outs.items()}
        times = kb.time_arms(task, arms)
        place = {"op": "quant", "n_tokens": M, "hidden_size": N, "kernel": "aiter Triton MXFP8 quantizer 64x64"}
        points += _spread(place, times, original=True)
        if M == 16384 and N == 7168:
            points.append(kb.point(place, times["out@+0"], times["out@+0"], labels=("out@+0", "out@+0 (same arm)"),
                                   control=True, line=LINE))
        # PyTorch bf16 -> fp8 cast
        couts = {l: _at(y_ref, o) for l, o in OFFSETS.items()}
        arms = {l: (lambda y=y: y.copy_(x)) for l, y in couts.items()}
        for f in arms.values():
            f()
        times = kb.time_arms(task, arms)
        points += _spread({"op": "quant", "n_tokens": M, "hidden_size": N, "kernel": "PyTorch bf16->fp8 copy_"},
                          times, original=True)
        del x, outs, couts, arms
        torch.cuda.empty_cache()

    # the delivered HIP MXFP8 per-group quantizer
    kern = kb.load_impl(HIP_T)
    for case in task.cases:
        n = int(kb._case_axes(case)["n_tokens"])
        rep = kb.accuracy(task, kern.run, case)
        assert all(v.get("snr_db", 0) > 20 for v in rep.values()), rep
        call = task.kernel_call(case)
        kern.run(**call); torch.cuda.synchronize()
        q_ref, s_ref = call["quantized"].clone(), call["scales"].clone()
        calls = {}
        for l, o in OFFSETS.items():
            c = dict(call); c["quantized"] = _at(q_ref, o); c["scales"] = _at(s_ref, o)
            kern.run(**c); torch.cuda.synchronize()
            assert torch.equal(c["quantized"].view(torch.uint8), q_ref.view(torch.uint8)) and torch.equal(c["scales"], s_ref)
            calls[l] = c
        arms = {l: (lambda c=c: kern.run(**c)) for l, c in calls.items()}
        times = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms).items()}
        points += _spread({"op": "quant", "n_tokens": n, "hidden_size": 7168,
                           "kernel": "AKLR delivered HIP MXFP8 quantizer 8480caae"}, times)
    return {"points": points, "finding": "time spread of one quantizer binary over separately allocated outputs"}
