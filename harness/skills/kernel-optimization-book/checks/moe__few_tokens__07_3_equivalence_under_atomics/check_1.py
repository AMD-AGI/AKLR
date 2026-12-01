"""moe/few_tokens.md line 175, section "3. Equivalence under atomics", evidence E7:

"Stage 2's atomic accumulation makes the output differ run to run (the accuracy bar is a whole-output SQNR bound of
13 dB, not bit equality). Call a port numerically equivalent to its source when their cross-SQNR lies within the
port's own run-to-run SQNR. Measured on 3 input sets per token count (field, E7): folded port vs aiter 45.9-49.9 dB,
the source vs aiter 45.8-51.9 dB, port vs source 48.5-51.5 dB, port run 2 vs run 1 48.4-51.9 dB."

E7: port vs aiter 45.88-49.89 dB, port run 2 vs run 1 48.35-51.87 at 8, 16, 32, 64 tokens. The source has no copy
here; the folded port is the delivered 5d5b47d0fbd5c2ba. Read here, per token count and three seeded input sets:
SQNR(port, aiter), SQNR(port run 2, port run 1), SQNR(aiter run 2, aiter run 1), and whether two runs are bit-equal.
Other places: the delivered 1..4096-token kernel of the same shape (f13fecf15dbe0a9d) at 1, 2, 8, 64, 512, 4096 tokens and
the inter_dim 512 kernel (3f488296c3d52d4c, 512..4096 tokens; c97f66442592a86d carries no sources) at 512 and 4096 tokens. SQNRs are values in dB (one per input set).
"""
import math
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__few_tokens__07_3_equivalence_under_atomics", "page": "moe/few_tokens.md", "statements": [175]}

ROOT = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
PORT = ROOT + "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/5d5b47d0fbd5c2ba.json"
WIDE = ROOT + "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim256/f13fecf15dbe0a9d.json"
I512 = ROOT + "fused_moe_shuffled_16x16_model_dim6144_n_experts257_topk9_inter_dim512/3f488296c3d52d4c.json"
SETS = ("kbcheck_set0", "kbcheck_set1", "kbcheck_set2")

# (label of the kernel, impl, inter_dim, token counts, original place?)
PLACES = [
    ("folded port (sort in stage 1, atomic stage 2)", PORT, 256, [8, 16, 32, 64], True),
    ("delivered 1-4096 kernel, inter 256", WIDE, 256, [1, 2, 8, 64, 512, 4096], False),
    ("delivered 512-4096 kernel, inter 512", I512, 512, [512, 4096], False),
]


def sqnr(ref, got):
    a, b = got.double().flatten(), ref.double().flatten()
    noise = float(((a - b) ** 2).sum())
    signal = float((b * b).sum())
    return math.inf if noise == 0 else 10 * math.log10(signal / noise)


def calls(task, case, input_set):
    """The api call and the kernel call of one seeded input set, built as kb.Task.api_call / kernel_call build
    them from the timing set, on the same tensors."""
    import torch
    from aklr.core.contract import semantics

    request = task.requests[case]
    row = semantics.row_major_inputs(request.schema_json, request.workload_json, request.distributions,
                                     input_set=input_set, device=task.device)
    assembled = request.assemble_call(row, task.device)

    def kernel_call():
        call = {key: assembled[key] for key in task.schema.kernel_call_keys if key in assembled}
        for name in task.contract.allocated_outputs:
            call[name] = torch.empty(task.contract.storage_shape_of(name, request.point),
                                     dtype=semantics.torch_dtypes(request.point.dtypes[name])[0], device=task.device)
        return call

    return assembled, kernel_call


def outputs(task, kernel, case, input_set):
    import torch

    assembled, kernel_call = calls(task, case, input_set)
    name = task.output_names()[0]
    got = []
    with kb.card():
        refs = []
        for _ in range(2):
            r = task.contract.baseline.baseline(**assembled)
            r = r[name] if (isinstance(r, dict) or hasattr(r, "keys")) else r
            refs.append(r.clone())
        for _ in range(2):
            call = kernel_call()
            ret = kernel.run(**call)
            out = call.get(name)
            if out is None and isinstance(ret, dict):
                out = ret[name]
            got.append(out.clone())
        torch.cuda.synchronize()
    return refs, got


def run():
    import torch

    points, notes = [], []
    for label, impl, inter, tokens, original in PLACES:
        task = kb.Task(kb.schema_text(impl, workloads=[{"n_tokens": t} for t in tokens]))
        kernel = kb.load_impl(impl)
        for case in task.cases:
            n = int(case.split("=")[1])
            place = {"op": "fused_moe", "model_dim": 6144, "n_experts": 257, "topk": 9, "inter_dim": inter,
                     "n_tokens": n, "kernel": label}
            port_aiter, port_self, aiter_self, bit_port, bit_aiter = [], [], [], [], []
            for s in SETS:
                refs, got = outputs(task, kernel, case, s)
                port_aiter.append(sqnr(refs[0], got[0]))
                port_self.append(sqnr(got[0], got[1]))
                aiter_self.append(sqnr(refs[0], refs[1]))
                bit_port.append(bool(torch.equal(got[0], got[1])))
                bit_aiter.append(bool(torch.equal(refs[0], refs[1])))
            cap = lambda xs: [min(x, 300.0) for x in xs]   # inf (bit-equal) shown as 300 dB
            points.append(kb.value(place, cap(port_aiter), what=f"SQNR {label} vs aiter, dB, 3 input sets",
                                   unit="dB", line=175, original=original))
            points.append(kb.value(place, cap(port_self), what=f"SQNR {label} run 2 vs run 1, dB, 3 input sets",
                                   unit="dB", line=175, original=original,
                                   bit_equal_runs=bit_port))
            points.append(kb.value(place, cap(aiter_self), what="SQNR aiter run 2 vs run 1, dB, 3 input sets",
                                   unit="dB", line=175, original=False, bit_equal_runs=bit_aiter))
            notes.append(f"{label} {case}: vs aiter {min(port_aiter):.2f}-{max(port_aiter):.2f} dB, self "
                         f"{min(port_self):.2f}-{max(port_self):.2f} dB (bit-equal {sum(bit_port)}/3), aiter self "
                         f"{min(aiter_self):.2f}-{max(aiter_self):.2f} dB (bit-equal {sum(bit_aiter)}/3)")
            print(notes[-1], flush=True)
    # the control: the folded port against itself on the ruler, at 8 tokens
    task = kb.Task(kb.schema_text(PORT, workloads=[{"n_tokens": 8}]))
    port = kb.load_impl(PORT)
    times = kb.time_kernels(task, task.cases[0], {"port": port.run, "port again": port.run})
    cplace = {"op": "fused_moe", "model_dim": 6144, "n_experts": 257, "topk": 9, "inter_dim": 256, "n_tokens": 8,
              "kernel": "folded port"}
    points.append(kb.point(cplace, times["port"], times["port again"], labels=("port", "port again"),
                           control=True, line=175))
    return {"points": points, "finding": " | ".join(notes)}
