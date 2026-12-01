"""cases/fp8_paged_mqa_logits.md, section Counter-signals.

L44 "The timed workload may not be serving's. ... With each request owning its pages (contexts of 8,192-49,152 tokens,
     batch 64-256), the band path ran at 0.88-0.94 of the slice path's speed with the pages scattered over the pool,
     and at 0.19-0.51 (0.27-0.47 of aiter's) with each request's pages one contiguous run (E7) ..."
L52 "Logits past a request's last page are not written. Pages at or past ceil(context / 64) are not visited; -inf is
     written only to the tokens past the context inside the last page. ... aiter leaves those logits unspecified as
     well (from a source comment, not checked here)."  (unmarked; checked here by filling the output with NaN)

Arms: the delivered kernel (db2a94175bd6e1d0; batch 64-256 with a >= 1024-page table take the sort prepass + band
body), slice_path/: the same source with the band path switched off (`band = False and ...`), so batch 64-256 take
the slice body, and aiter's deepgemm_fp8_paged_mqa_logits; all three on the same tensors.
Block-table layouts at a 200,000-page pool (one descriptor), 4097-page tables:
  shared     AKLR's timing inputs: full contexts (4097 pages), pages uniform over the whole pool (requests share pages)
  scattered  contexts uniform in 8,192-49,152 tokens, each request owning its pages, drawn from a random permutation
  contiguous same contexts, each request owning one contiguous run of pages
Table entries past a request's last page are 0.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import math
import kbcheck as kb
import torch

META = {"order": "cases__fp8_paged_mqa_logits__01_counter_signals", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [44, 52]}
T = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/fp8_paged_mqa_logits_page_size64_n_heads64/db2a94175bd6e1d0.json"
HERE = Path(__file__).resolve().parent
W, POOL = 4097, 200000


def place(b, layout, **kw):
    return {"op": "fp8_paged_mqa_logits", "n_heads": 64, "batch": b, "n_pages": POOL, "max_blocks": W,
            "pages": layout, **kw}


def owned(call, b, layout, seed):
    g = torch.Generator().manual_seed(seed)
    ctx = torch.randint(8192, 49152 + 1, (b,), generator=g, dtype=torch.int32)
    npg = [math.ceil(int(c) / 64) for c in ctx]
    assert sum(npg) <= POOL
    ids = torch.randperm(POOL, generator=g) if layout == "scattered" else torch.arange(POOL)
    bt = torch.zeros((b, W), dtype=torch.int32)
    at = 0
    for i, n in enumerate(npg):
        bt[i, :n] = ids[at:at + n]
        at += n
    out = dict(call)
    out["context_lens"] = ctx.to(call["context_lens"].device)
    out["block_tables"] = bt.to(call["block_tables"].device)
    return out


def inside(call, x):
    ctx = call["context_lens"].long()
    pos = torch.arange(x.shape[1], device=x.device)[None, :]
    return x[pos < ctx[:, None]]


def snr(a, b):
    a, b = a.double(), b.double()
    n = float(((a - b) ** 2).sum())
    return math.inf if n == 0 else 10 * math.log10(float((b * b).sum()) / n)


def past_last_page(run, call):
    """Fill the output with NaN, run, and count per region: [ctx, last page end) and [last page end, max_seq)."""
    out = call["logits"]
    out.fill_(float("nan"))
    run(**call)
    torch.cuda.synchronize()
    ctx = call["context_lens"].long()
    end = (ctx + 63) // 64 * 64
    pos = torch.arange(out.shape[1], device=out.device)[None, :]
    tail = (pos >= ctx[:, None]) & (pos < end[:, None])
    beyond = pos >= end[:, None]
    return {"tail_tokens": int(tail.sum()), "tail_neginf": int((out[tail] == float("-inf")).sum()),
            "beyond_tokens": int(beyond.sum()), "beyond_written": int((~torch.isnan(out[beyond])).sum()),
            "inside_nan": int(torch.isnan(inside(call, out)).sum())}


def run():
    band = kb.load_impl(T)
    slice_ = kb.load_dir(HERE / "slice_path")
    base = None
    batches = [64, 256]
    task = kb.Task(kb.schema_text(T, workloads=[{"batch": b, "n_pages": POOL, "max_blocks": W, "max_seq_len": 64 * W}
                                                for b in [2, 16] + batches]))
    base = task.contract.baseline.baseline
    points, acc, tails = [], {}, {}
    for b in [2, 16] + batches:
        case = kb.case_id({"batch": b, "n_pages": POOL, "max_blocks": W, "max_seq_len": 64 * W})
        full = task.kernel_call(case)
        for li, layout in enumerate(["shared", "scattered", "contiguous"]):
            call = full if layout == "shared" else owned(full, b, layout, seed=1000 * b + li)
            # L52 on every body: small (b2), slice (b16, and slice_path at b64/256), band (b64/256), and aiter
            if layout == "scattered":
                tails[f"batch={b} delivered"] = past_last_page(band.run, call)
                tails[f"batch={b} aiter"] = past_last_page(base, call)
                if b in batches:
                    tails[f"batch={b} slice_path"] = past_last_page(slice_.run, call)
            if b not in batches:
                continue
            outs = {}
            for name, fn in (("band", band.run), ("slice", slice_.run), ("aiter", base)):
                c = dict(call); c["logits"] = torch.empty_like(call["logits"])
                fn(**c); torch.cuda.synchronize()
                outs[name] = inside(call, c["logits"])
            acc[f"batch={b} {layout}"] = {"band==slice bitwise": bool(torch.equal(outs["band"], outs["slice"])),
                                          "band vs aiter snr_db": snr(outs["band"], outs["aiter"])}
            assert acc[f"batch={b} {layout}"]["band vs aiter snr_db"] > 30, acc
            arms = {"band": lambda c=call: band.run(**c), "slice": lambda c=call: slice_.run(**c),
                    "aiter": lambda c=call: base(**c)}
            if b == 64 and layout == "scattered":
                arms["band (copy)"] = lambda c=call: band.run(**c)
            t = kb.time_arms(task, arms)
            # E7: slice beats band where pages are owned (claim b), band wins on the timed shared layout (claim a:
            # the reason the band path exists)
            claim = "a" if layout == "shared" else "b"
            points.append(kb.point(place(b, layout), t["band"], t["slice"],
                                   labels=("sort prepass + 128-band body", "slice body, no band"),
                                   claim=claim, original=layout != "shared", line=44))
            points.append(kb.point(place(b, layout), t["band"], t["aiter"],
                                   labels=("sort prepass + 128-band body", "aiter deepgemm_fp8_paged_mqa_logits"),
                                   claim="b" if layout == "contiguous" else None, original=layout == "contiguous",
                                   line=44))
            if "band (copy)" in arms:
                points.append(kb.point(place(b, layout), t["band"], t["band (copy)"],
                                       labels=("band body", "band body (copy)"), control=True, line=44))
    for key, r in tails.items():
        bb, who = key.split(" ", 1)
        points.append(kb.value(place(int(bb.split("=")[1]), "scattered", arm=who), [float(r["beyond_written"])],
                               what="logits written past the last page (of %d)" % r["beyond_tokens"], unit="count",
                               claimed=None, line=52, **r))
    return {"points": points, "accuracy": acc, "past_last_page": tails,
            "finding": "band vs slice vs aiter by block-table layout at batch 64 and 256; what each body writes past "
                       "a request's last page"}
