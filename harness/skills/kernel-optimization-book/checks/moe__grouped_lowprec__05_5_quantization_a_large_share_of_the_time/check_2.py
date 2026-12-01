"""moe/grouped_lowprec.md, section 5, line 129 (evidence E16):

"**Fuse the per-call metadata into one prologue kernel.** *(field, E16)* Each quantizer workgroup ran an O(G) group
search over three offset tables; in a short memory-bound kernel that exposed ~42 us. One prologue thread per M block
does the search once and writes the block's row base, offset and end, launched back to back from the same host
launcher as the quantizer. *(field, E16)* Kernel 155 us, call 181 us, faster than the HIP quantizer. Moving the
search to host-side torch ops gave a 153 us kernel and a 236 us call: ~10 tiny launches added 80-120 us."

E16's kernels (Primus-Turbo's grouped MXFP8 quantizer and its HIP rival) are not on this machine. Measured here is
the general relation of the last sentence: what ~10 tiny metadata launches in front of a memory-bound quantizer
add to a call, against one metadata launch. The quantizer is the delivered HIP MXFP8 1x32 quantizer
(per_group_quant_mxfp8, GEAK); the metadata is a grouped GEMM's per-M-block (row base, offset, end) from G group
sizes, block 256 rows:

  * "1 metadata launch + quantizer"      one searchsorted kernel (stands for the fused prologue) then the quantizer
  * "10 torch metadata ops + quantizer"  cumsum, sub, arange, searchsorted, clamp, two gathers, sub, minimum,
                                         stack (the search done with host-side torch ops), then the quantizer
  * "quantizer alone"                    floor

Two rulers. (1) kbcheck's graph ruler (kernel time of the call replayed in a CUDA graph, cache flushed): host launch
cost is gone there, so it shows what the extra kernels cost on the GPU. (2) the evidence's own ruler, "wrapper time
for the call": built here as wall time of one eager call, from the Python call to torch.cuda.synchronize returning,
median of 20 calls, under kb.card() and kb.quiet() so nothing else is on the GPU, 16 rounds with the arms
shuffled per round; inputs stay warm in cache on this ruler (no flush).
"""
import sys; sys.path.insert(0, "/exp")
import random
import statistics
import time

import kbcheck as kb

META = {"order": "moe__grouped_lowprec__05_5_quantization_a_large_share_of_the_time",
        "page": "moe/grouped_lowprec.md", "statements": [129]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/quant/impls/hip/per_group_quant_mxfp8_hidden_size7168/8480caae0c25689c.json"
BLOCK_M = 256

# (G groups, tokens per group, K); n_tokens = G * tokens; the first is the evidence's size class (kernel ~150 us)
PLACES = [(8, 4096, 7168), (2, 4096, 7168), (8, 128, 2048)]


def wall_rounds(arms, rounds=16, calls=20):
    import torch
    out = {name: [] for name in arms}
    with kb.card():
        for fn in arms.values():
            for _ in range(5):
                fn()
        torch.cuda.synchronize()
        for index in range(rounds):
            with kb.quiet():
                for name in random.Random(f"wall:{index}").sample(list(arms), k=len(arms)):
                    fn, per_call = arms[name], []
                    for _ in range(calls):
                        t0 = time.perf_counter()
                        fn()
                        torch.cuda.synchronize()
                        per_call.append((time.perf_counter() - t0) * 1e6)
                    out[name].append(statistics.median(per_call))
    return out


def run():
    import torch

    points = []
    delivered = kb.load_impl(TEMPLATE)
    by_k = {}
    for g, t, k in PLACES:
        by_k.setdefault(k, {})[g * t] = (g, t)
    for k, rows_to_g in by_k.items():
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"hidden_size": k},
                                      workloads=[{"n_tokens": r} for r in rows_to_g]))
        for case in task.cases:
            rows = int(kb._case_axes(case)["n_tokens"])
            g, t = rows_to_g[rows]
            dev = "cuda"
            sizes = torch.full((g,), t, dtype=torch.int64, device=dev)
            offs_pre = torch.cumsum(sizes, 0)
            blk_pre = torch.arange(0, rows, BLOCK_M, device=dev)
            gid_buf = torch.empty_like(blk_pre)
            meta_buf = torch.empty((3, blk_pre.numel()), dtype=torch.int64, device=dev)

            def quant(x, quantized, scales):
                delivered.run(x=x, quantized=quantized, scales=scales)

            def one_meta(x, quantized, scales):
                torch.searchsorted(offs_pre, blk_pre, right=True, out=gid_buf)
                delivered.run(x=x, quantized=quantized, scales=scales)

            def torch_meta(x, quantized, scales):
                offs = torch.cumsum(sizes, 0)
                starts = offs - sizes
                blk = torch.arange(0, rows, BLOCK_M, device=dev)
                gid = torch.searchsorted(offs, blk, right=True)
                gid.clamp_(max=g - 1)
                base = starts[gid]
                end = offs[gid]
                off = blk - base
                end = torch.minimum(end, blk + BLOCK_M)
                torch.stack([base, off, end], out=meta_buf)
                delivered.run(x=x, quantized=quantized, scales=scales)

            arms = {"quant": quant, "one_meta": one_meta, "torch_meta": torch_meta}
            for label, fn in arms.items():
                for name, r in kb.accuracy(task, fn, case).items():
                    if "error" in r or r["max_abs_diff"] != 0:
                        raise RuntimeError(f"{case} {label} {name} not bitwise equal to the baseline: {r}")
            # the torch metadata must equal what one searchsorted gives (the arms compute the same thing)
            torch_meta(**task.kernel_call(case)); one_meta(**task.kernel_call(case)); torch.cuda.synchronize()
            want = torch.clamp(gid_buf, max=g - 1)
            if not torch.equal(meta_buf[0], (offs_pre - sizes)[want]):
                raise RuntimeError("metadata arms disagree")
            call = task.kernel_call(case)
            closures = {label: (lambda fn=fn: fn(**call)) for label, fn in arms.items()}
            original = (g, t, k) == PLACES[0]
            place = {"op": "quant_mxfp8_grouped_tokens", "hidden_size": k, "n_tokens": rows, "groups": g,
                     "tokens_per_group": t}

            graph = {label: kb._at_case(v, case) for label, v in
                     kb.time_arms(task, closures | {"one_meta_again": closures["one_meta"]}).items()}
            gplace = place | {"ruler": "graph kernel time, cache flushed"}
            points.append(kb.point(gplace, graph["one_meta"], graph["torch_meta"], line=129, claim="a",
                                   original=original,
                                   labels=("1 metadata launch + quantizer", "10 torch metadata ops + quantizer")))
            points.append(kb.value(gplace, kb._at_case([b - a for a, b in zip(graph["one_meta"], graph["torch_meta"])], case),
                                   what="time the 10 torch metadata ops add over 1 metadata launch", line=129,
                                   claimed=100.0, tolerance_pct=20.0, original=original))
            points.append(kb.value(gplace, graph["quant"], what="quantizer alone", line=129, original=original))
            if original:
                points.append(kb.point(gplace, graph["one_meta"], graph["one_meta_again"], line=129, control=True,
                                       labels=("1 metadata launch + quantizer", "1 metadata launch + quantizer (again)")))

            wall = {label: kb._at_case(v, case) for label, v in wall_rounds(closures).items()}
            wplace = place | {"ruler": "wall time of one eager call to synchronize, warm"}
            points.append(kb.point(wplace, wall["one_meta"], wall["torch_meta"], line=129, claim="a",
                                   original=original,
                                   labels=("1 metadata launch + quantizer", "10 torch metadata ops + quantizer")))
            points.append(kb.value(wplace, kb._at_case([b - a for a, b in zip(wall["one_meta"], wall["torch_meta"])], case),
                                   what="time the 10 torch metadata ops add over 1 metadata launch", line=129,
                                   claimed=100.0, tolerance_pct=20.0, original=original))
            points.append(kb.value(wplace, wall["quant"], what="quantizer alone", line=129, original=original))
    return {"points": points,
            "finding": "what 10 tiny torch metadata launches add in front of a memory-bound quantizer, graph and wall rulers"}
