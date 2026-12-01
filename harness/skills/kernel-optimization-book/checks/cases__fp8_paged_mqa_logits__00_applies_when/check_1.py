"""cases/fp8_paged_mqa_logits.md, line 23 (section "Applies when", no evidence cited):

"The operands of aiter's `deepgemm_fp8_paged_mqa_logits` at page size 64 with preshuffled keys and 64 heads: q fp8 e4m3
(batch, 1, 64, 128); the key pool uint8 (n_pages, 64, 1, 132), a page being 64 tokens x 128 fp8 values in aiter's 16 x
16 preshuffled tiles followed by 64 fp32 scales; fp32 weights (batch, 64); int32 `context_lens` and `block_tables`
(batch, max_blocks); fp32 logits (batch, max_seq_len) with max_seq_len = 64 * max_blocks."

A description of operands, so the check reads the code rather than a ruler: the shapes and dtypes of the tensors AKLR
hands aiter, and the layout of a page, decided by what aiter computes. aiter's output on AKLR's timing inputs is
compared with logits computed in torch from the pool decoded three ways:
  - "stated": a page's first 64*128 bytes as 16 x 16 tiles (token block of 16, 8 dim blocks, 16 tokens x 16 dims each),
    then its last 256 bytes as 64 fp32 scales;
  - "row-major page": the first 8192 bytes as (64 tokens, 128 dims) without tiles, the same scales;
  - "per-token 132": each (token, 132) row as 128 key bytes and a 4-byte scale (the layout aiter's ragged_k entry
    slices, and what the (n_pages, 64, 1, 132) shape suggests).
Only the decoding the page describes should match aiter (SNR well above 30 dB); the others should not. The delivered
FlyDSL kernel's SNR against aiter is read too, and one timing control (the delivered kernel under two labels).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "cases__fp8_paged_mqa_logits__00_applies_when", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [23]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/fp8_paged_mqa_logits_page_size64_n_heads64/"
            "db2a94175bd6e1d0.json")
LINE = 23
# (batch, n_pages, max_blocks): two of the delivered kernel's recorded sizes, the 262144-page pool, and places off
# them (a short table, a small pool, batch 256)
PLACES = [
    (1, 105428, 4097),
    (64, 262144, 4097),
    (256, 111670, 4097),
    (4, 1024, 16),
    (32, 4096, 300),
]
CHUNK = 2 ** 26


def _keys(pool, layout):
    import torch

    n_pages, page_size = pool.shape[:2]
    raw = pool.reshape(n_pages, -1)
    if layout == "stated":
        tiles = raw[:, : page_size * 128].reshape(n_pages, page_size // 16, 8, 16, 16)
        keys = tiles.transpose(2, 3).reshape(n_pages, page_size, 128)
        scales = raw[:, page_size * 128:].contiguous().view(torch.float32)
    elif layout == "row-major page":
        keys = raw[:, : page_size * 128].reshape(n_pages, page_size, 128)
        scales = raw[:, page_size * 128:].contiguous().view(torch.float32)
    else:  # per-token 132
        rows = pool.reshape(n_pages, page_size, 132)
        keys = rows[..., :128]
        scales = rows[..., 128:].contiguous().view(torch.float32).reshape(n_pages, page_size)
    return keys.contiguous().view(torch.float8_e4m3fn), scales


def _logits(q, pool, table, weights, context, layout):
    """Weighted relu logits, -inf past the context, with the keys and scales of ``layout``."""
    import torch

    keys8, scales = _keys(pool, layout)
    page_size = pool.shape[1]
    q = q[:, 0].float()
    out = q.new_empty(table.shape[0], table.shape[1] * page_size)
    n_rows = max(1, CHUNK // (out.shape[1] * 128))
    for start in range(0, out.shape[0], n_rows):
        rows = slice(start, start + n_rows)
        pages = table[rows].long()
        k = keys8[pages].float() * scales[pages].float()[..., None]       # (rows, blocks, page, 128)
        k = k.flatten(1, 2)
        out[rows] = torch.einsum("bht,bh->bt", torch.einsum("bhd,btd->bht", q[rows], k).relu(), weights[rows].float())
    positions = torch.arange(out.shape[1], device=out.device)
    return out.masked_fill(positions >= context.long()[:, None], -torch.inf)


def _snr(got, ref):
    import math
    import torch

    a, b = got.double().flatten(), ref.double().flatten()
    finite = torch.isfinite(a) & torch.isfinite(b)
    d = a[finite] - b[finite]
    noise, signal = float((d * d).sum()), float((b[finite] ** 2).sum())
    return math.inf if noise == 0 else 10 * math.log10(signal / noise)


def run():
    import torch

    points, facts = [], []
    kernel = kb.load_impl(TEMPLATE)
    for batch, n_pages, max_blocks in PLACES:
        seq = 64 * max_blocks
        task = kb.Task(kb.schema_text(TEMPLATE, workloads=[
            {"batch": batch, "n_pages": n_pages, "max_blocks": max_blocks, "max_seq_len": seq}]))
        case = task.cases[0]
        place = {"op": "fp8_paged_mqa_logits", "n_heads": 64, "page_size": 64, "batch": batch, "n_pages": n_pages,
                 "max_blocks": max_blocks, "max_seq_len": seq}
        original = (batch, n_pages) in ((1, 105428), (64, 262144), (256, 111670))
        call = task.api_call(case)
        shapes = {k: (tuple(v.shape), str(v.dtype).replace("torch.", "")) for k, v in call.items()
                  if isinstance(v, torch.Tensor)}
        facts.append({"place": place, "operands": shapes,
                      "attrs": {k: v for k, v in call.items() if not isinstance(v, torch.Tensor)}})
        with kb.card():
            ref = task.contract.baseline.baseline(**call)["logits"].clone()
            torch.cuda.synchronize()
            for layout in ("stated", "row-major page", "per-token 132"):
                mine = _logits(call["q"], call["kv_cache"], call["block_tables"], call["weights"],
                               call["context_lens"], layout)
                snr = _snr(mine, ref)
                points.append(kb.value(place, [snr], what=f"SNR dB of torch logits from the pool decoded as "
                                       f"'{layout}' against aiter's output", unit="dB", line=LINE,
                                       original=original, layout=layout))
                del mine
            torch.cuda.empty_cache()
        acc = kb.accuracy(task, kernel.run, case)["logits"]
        points.append(kb.value(place, [acc["snr_db"]], what="SNR dB of the delivered FlyDSL kernel against aiter",
                               unit="dB", line=LINE, original=original))
        if (batch, n_pages) == (4, 1024):
            t = kb.time_kernels(task, case, {"delivered": kernel.run, "delivered again": kernel.run})
            points.append(kb.point(place, t["delivered"], t["delivered again"],
                                   labels=("delivered FlyDSL kernel", "the same kernel, second label"),
                                   control=True, line=LINE))
        del call, ref
        torch.cuda.empty_cache()
    stated = [p["median"] for p in points if p.get("layout") == "stated"]
    others = [p["median"] for p in points if p.get("layout") not in (None, "stated")]
    return {"points": points, "operands": facts,
            "finding": (f"aiter's output matches the stated 16x16-tile page layout at SNR {min(stated):.1f} dB or "
                        f"more at every place; the row-major page and per-token-132 decodings reach at most "
                        f"{max(others):.1f} dB")}
