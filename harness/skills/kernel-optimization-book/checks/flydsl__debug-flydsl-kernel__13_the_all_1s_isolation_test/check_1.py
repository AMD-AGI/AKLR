"""flydsl/debug-flydsl-kernel.md, section "The all-1s isolation test", line 200 (no evidence cited):

  "Know its blind spot. Uniform inputs give the correct answer regardless of operand ordering, so this test
   cannot catch V/P operand misalignment in the MFMA. Passing all-1s narrows the search; it does not clear the
   layout."

and the section's premise (line 195): "Fill every input with 1.0 ... the PV output is exactly 1.0, so any deviation
is a layout or addressing bug rather than a data-dependent one".

Measured on a delivered paged-decode kernel (AKLR's Triton paged_attention_decode, 16 Q / 2 KV heads, head_dim 64,
block 16; no FlyDSL paged-attention kernel is delivered here, the relation is the same for any PV product) with
bugs injected one at a time (bugs/kernel.py, BUG=k). Each bug's output is compared with the baseline's on the same
tensors, as SNR in dB, once on AKLR's random inputs and once with query, key_cache and value_cache filled with 1.0;
both with every context a multiple of the kernel's 32-token tile and with ragged contexts (L % 32 == 17).
A bug is caught when its SNR is more than 20 dB under the correct kernel's (BUG=0) on the same inputs.
No timing: the statement is about what a test detects, not about speed.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__13_the_all_1s_isolation_test",
        "page": "flydsl/debug-flydsl-kernel.md", "statements": [200]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/paged_attention_decode_kv_split_pages_n_heads16_"
            "n_kv_heads2_head_dim64_block_size16/6070d2d9cef49ec6.json")
BUGS = {0: "correct kernel",
        1: "V/P misalignment: V token rows reversed in the tile",
        2: "V/P misalignment: V rows of the two kv heads swapped",
        3: "Q/K misalignment: K token rows reversed in the tile",
        4: "dropped work: second tile of every segment skipped",
        5: "merge does not divide by the softmax sum",
        6: "online softmax does not rescale acc when the max moves",
        7: "addressing: each token reads the next block-table entry"}
WORKLOADS = [{"batch": 1, "n_blocks": 65536, "max_blocks": 64},
             {"batch": 8, "n_blocks": 65536, "max_blocks": 2048},
             {"batch": 64, "n_blocks": 65536, "max_blocks": 256}]
SCALARS = {"scale": 0.125, "sliding_window": 0, "logits_soft_cap": 0.0}


def snr_db(got, want):
    a, b = got.double().flatten(), want.double().flatten()
    noise = float(((a - b) ** 2).sum())
    if not math.isfinite(noise):
        return -200.0
    signal = float((b * b).sum())
    return 200.0 if noise == 0 else max(-200.0, min(200.0, 10 * math.log10(signal / noise)))


def run():
    import torch
    from aklr.core.contract import semantics

    text = kb.schema_text(TEMPLATE, workloads=WORKLOADS)
    task = kb.Task(text)
    mod = kb.load_dir(HERE / "bugs")
    points, table = [], {}
    for case in task.cases:
        axes = kb._case_axes(case)
        request = task.requests[case]
        for inputs in ("random", "all-1s"):
            for contexts in ("multiple of 32", "ragged"):
                with kb.card():
                    call = task.api_call(case)
                    call.update(SCALARS)  # schema_text keeps a workload's axes only: the template's scalars
                    if inputs == "all-1s":
                        for name in ("query", "key_cache", "value_cache"):
                            call[name].fill_(1.0)
                    lens = call["context_lens"].long()
                    cap = int(call["block_tables"].shape[1]) * 16
                    if contexts == "multiple of 32":
                        lens = torch.clamp((lens // 32) * 32, min=32)
                    else:
                        lens = torch.clamp((lens // 32) * 32 + 17, max=cap - 15)
                    call["context_lens"].copy_(lens.to(call["context_lens"].dtype))
                    ref = task.contract.baseline.baseline(**call)
                    ref = ref["out"] if hasattr(ref, "keys") else ref
                    kcall = {k: call[k] for k in task.schema.kernel_call_keys if k in call}
                    snr = {}
                    for bug in BUGS:
                        mod.BUG = bug
                        for name in task.contract.allocated_outputs:
                            kcall[name] = torch.full(
                                task.contract.storage_shape_of(name, request.point), float("nan"),
                                dtype=semantics.torch_dtypes(request.point.dtypes[name])[0], device=task.device)
                        mod.run(**kcall)
                        torch.cuda.synchronize()
                        snr[bug] = snr_db(kcall["out"], ref)
                    mod.BUG = 0
                for bug, s in snr.items():
                    caught = bug != 0 and s < snr[0] - 20.0
                    table[(case, inputs, contexts, bug)] = (s, caught)
                    place = {"op": "paged_attention_decode", "batch": int(axes["batch"]),
                             "n_blocks": int(axes["n_blocks"]), "max_blocks": int(axes["max_blocks"]),
                             "inputs": inputs, "contexts": contexts, "bug": BUGS[bug]}
                    points.append(kb.value(place, [s], what="SNR of the output against the baseline", unit="dB",
                                           line=200, caught=caught, original=(bug in (1, 2))))
    blind = sorted({BUGS[b] for (c, i, x, b), (s, k) in table.items() if b and i == "all-1s" and not k})
    caught1 = sorted({f"{BUGS[b]} ({x})" for (c, i, x, b), (s, k) in table.items() if b and i == "all-1s" and k})
    missed_random = sorted({BUGS[b] for (c, i, x, b), (s, k) in table.items() if b and i == "random" and not k})
    finding = (f"all-1s caught: {caught1 or 'none'}; all-1s missed somewhere: {blind}; "
               f"random inputs missed: {missed_random or 'none'}")
    for key in sorted(table, key=str):
        print(key, "%.1f dB" % table[key][0], "caught" if table[key][1] else "")
    return {"points": points, "finding": finding}


if __name__ == "__main__":
    print(run()["finding"])
