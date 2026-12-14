"""DeepSeek-V4.1-Flash on vLLM 0.34, gfx950, TP2. For `stages`: the mono decode layer (vLLM's
vllm/models/deepseek_v41/amd/mono, launches dsv41_mono K1 and K2), split by the stamps of its timeline build
(``DSV41MonoLayer(..., timeline=True)``: thread 0 of each CTA stores s_memrealtime, 100 MHz, at each stage's end).
For `scaffold --from-trace`: the shapes of its MXFP8 dense linears (`calls`, at the end of this module).

The case: one decoder layer of a decode step, built as vLLM's numerics test of these kernels builds it: random
weights in the loaded layout (the runner's own checks asserted), each rank's TP shards, R requests x T tokens past
random contexts with their SWA and compressed caches filled and a random top-512 a token. Layer kinds: r<ratio>
(compress ratio 0 / 1 / 2), suffix i an index source (K1 hands out normed rows and qr; vLLM's compressor and
indexer, which run between the launches in serving, are left out, the top-k stays the random one), suffix nf the
fold off. r2 at TP2 is the tuned build (``MonoBuild.tuned``).

Routing: the router picks top-6 of sqrt(softplus(logits)) + e_score_correction_bias and weighs the picks by the
unbiased scores, so the bias decides the choice alone. A +100 bias on K experts makes every row pick inside those
K: rank 0 reads the MoE input the step wrote (the FFN seam's normed rows in the scratch), scans K and random
subsets for the union nearest the target on the host, and broadcasts the bias; the route table K2 wrote is read
back from the scratch every step (the distinct count reported). Recorded per-token routes cannot be injected
(the routing is computed in the kernel): their distinct counts steer it.

Bytes a stage on a rank (TP2, the runner's weight shapes, scales included): attention seam 2.0 MB + the rows,
wqkv 9.2 MB, wq_b 21.0 MB; the keys a row reads (640 records of 584 B with compressed keys, 128 without), wo_a
16.8 MB, wo_b 21.0 MB, the FFN seam 2.0 MB + the rows and the peers' partials, router 3.9 MB, shared gate/up
11.8 MB, a routed expert 6.27 MB in ug (w13 and its scales) and 3.15 MB in down (w2 and its scales), the shared
down 5.9 MB with the down stage: 17.7 MB the shared expert, 9.42 MB an expert.

How it was measured, and what it read: one MI355X node, two cards, the vLLM 0.34 image; 20 steps a case after 3,
4 weight copies in turn, the routing pressed to 19 / 29 / 71 distinct experts at 6 / 12 / 48 rows and read back
so on every step. CUDA event medians: K1 22-43 us, K2 84-236 us over r2, r2i and r1. In the tuned layer (r2):
- K2's stretch before the routed experts' ug is a gap: 0-43 us at 6 rows (57% of K2) reading 61 MB, 1.4 TB/s,
  23% of the 6.2 TB/s ceiling; 0-85 us at 48 rows (40%), 90 MB, 1.1 TB/s, 17%;
- K1's attention seam before wqkv is one too: 61-69% of K1 at 0.3 TB/s;
- fences at ug and down: at 48 rows ug's earliest CTA ends 55 us after the shared stage's latest, down's 44 us
  after ug's latest (both under 1 and 7 us at 6 rows).
The timeline build alone waits for the wo_a weights at one point (an s_waitcnt before back.gemv_w), which the
served build does not: its K2 reads a little slower than the served one.
"""

from __future__ import annotations

import ast
import re

import numpy as np

from . import AdapterError

TP = 2
NO_TIMELINE = None
CLOCK_MHZ = 100.0
LAYERS = ("r2", "r2i", "r1")
ROWS = (6, 12, 48)
EXPERTS, TOPK = 384, 6
INJECTS_ROUTES = False
OPTIONS = {
    "tokens_per_req": 6,  # 1 + 5 DSpark tokens a request
    "ctx_lo": 8192,
    "ctx_hi": 9216,
    "boost": 100.0,  # the router bias that confines the picks
    "calib_seeds": 64,  # random expert subsets tried
    "generic": False,  # the generic builds where the tuned ones would run
    "seed": 0,
}

HC = 4
HIDDEN, Q_RANK, HEAD_DIM, NOPE, ROPE = 5120, 1280, 512, 448, 64
N_HEADS, O_GROUPS, O_RANK = 64, 8, 1024
WINDOW, TOPK_KEYS, SWA_BLOCK, CACHE_BLOCK = 128, 512, 32, 128
RECORD, DATA, ALIGN = 584, 576, 576
MAX_TOKENS = 48
MIX = (2 + HC) * HC
MOE_INTER = SHARED_INTER = 2304
# v0.34.0's timeline layout (layer.py, attention/front.py and back.py, stages/moe.py); Session checks it
FRONT_POINTS, BACK_POINTS, K2_SEAM_POINT, K2_POINTS = 6, 16, 16, 31
TL_STAGES = ("xq", "router", "route", "shared", "ug", "down", "reduce")

LAYER_RE = re.compile(r"^r([012])(i?)(nf)?$")


def _padded(n: int, a: int) -> int:
    return -(-n // a) * a


def parse_layer(kind: str) -> dict:
    m = LAYER_RE.match(kind)
    if not m:
        raise SystemExit(f"layer kind {kind!r}: r<0|1|2>[i][nf]")
    ratio, index = int(m[1]), bool(m[2])
    if index and not ratio:
        raise SystemExit(f"{kind}: an index source has compressed keys (ratio 1 or 2)")
    return {"ratio": ratio, "index": index, "fold": not m[3]}


def case_meta(kind: str, rows: int, tp: int = TP, opts: dict | None = None) -> dict:
    """What points() and stages() read. tuned: ``MonoBuild.tuned`` (TP2, ratio 2, the target's routing, not
    generic); gate_deferred: the tuned FFN seam's gate moved past the route when the router takes more than
    one token group (``RouteShape.router_groups``: past 16 rows)."""
    opts = {**OPTIONS, **(opts or {})}
    per = opts["tokens_per_req"]
    R, T = (rows // per, per) if per >= 1 and rows % per == 0 else (rows, 1)
    lay = parse_layer(kind)
    tuned = not opts["generic"] and tp == 2 and lay["ratio"] == 2
    groups = max(1, min(-(-rows // 16), 256 // (EXPERTS // 16 * 4)))
    return {
        "layer": kind,
        "rows": R * T,
        "requests": R,
        "tokens_per_req": T,
        **lay,
        "tp": tp,
        "tuned": tuned,
        "gate_deferred": tuned and groups > 1,
        "generic": bool(opts["generic"]),
    }


# ---------------------------------------------------------------- points and stages


def points(meta: dict) -> dict:
    """{launch: [(index, key, description)]}, each launch's start first."""
    B = K2_SEAM_POINT
    k1 = [
        (0, "k1.start", "CTA entered the attention front"),
        (1, "k1.seam_kt", "attention seam (fold+slice, norm -> X8, gate) + key table"),
        (2, "k1.wqkv", "wqkv_a GEMV"),
        (3, "k1.qkv", "q / kv norms, QX8, KV insert"),
        (4, "k1.wq_b", "wq_b GEMV + RoPE -> q"),
    ]
    k2 = [
        (0, "back.start", "CTA entered the attention back"),
        (5, "split.loaded", "split (last unit): keys + q in LDS"),
        (6, "split.qk_pv", "split (last unit): QK, softmax, PV"),
        (7, "split.published", "split (last unit): partial published"),
        (1, "back.split", "split end"),
        (2, "back.combine", "combine end"),
        (8, "back.gemv_w", "wo_a weights landed (timeline build only)"),
        (9, "woa.xo_in", "wo_a CTAs: XO flags in"),
        (10, "woa.gemv", "wo_a CTAs: GEMV done"),
        (3, "back.woa", "wo_a end"),
        (11, "wob.weights", "wo_b weights issued"),
        (12, "wob.x8b_in", "every X8B flag in"),
        (14, "wob.rows_lds", "wo_b tile 1 rows in LDS"),
        (15, "wob.gemv1", "wo_b tile 1 GEMV"),
        (13, "wob.tile1", "wo_b tile 1 pushed"),
        (4, "back.wob", "attention back end"),
        (B, "seam.reduce_slice", "FFN seam: TP reduce + slice"),
    ]
    if meta.get("tuned"):
        last = (
            ("seam.end", "FFN seam barrier") if meta.get("gate_deferred") else ("seam.gate", "FFN seam gate")
        )
        k2 += [(B + 1, "seam.norm", "FFN seam norm"), (B + 2, *last)]
    else:
        k2 += [(B + 1, "seam.gate", "FFN seam gate"), (B + 2, "seam.norm", "FFN seam norm")]
    k2 += [(B + 3 + i, f"moe.{n}", f"MoE {n}") for i, n in enumerate(TL_STAGES)]
    ug = B + 3 + len(TL_STAGES)
    k2 += [(ug, "ug.inputs", "ug inputs in LDS (<= 16 rows)"), (ug + 2, "ug.gemv_all", "ug GEMV, every wave")]
    return {"K1": k1, "K2": k2}


def _dims(tp: int) -> dict:
    H, G = N_HEADS // tp, O_GROUPS // tp
    inter = _padded(MOE_INTER // tp, 128)
    return {
        "H": H,
        "G": G,
        "group_k": H // G * HEAD_DIM,
        "inter": inter,
        "down_cols": _padded(inter // 32, 8),
        "sh": SHARED_INTER // tp,
    }


def stage_bytes(meta: dict, distinct) -> dict:
    """Bytes each stage reads on a rank (weights at their shapes, scales included; the rows' own traffic)."""
    tp, s = meta["tp"], meta["rows"]
    d = _dims(tp)
    e = distinct or min(EXPERTS, TOPK * s)
    keys = TOPK_KEYS + WINDOW if meta["ratio"] else WINDOW
    head_groups = 2 if -(-d["H"] // 16) == 2 and s * -(-(TOPK_KEYS + WINDOW) // 64) <= 256 else 1
    nchunk = -(-(TOPK_KEYS + WINDOW) // (16 * (8 // head_groups)))
    seam = MIX * HC * HIDDEN * 4 + HIDDEN * 2 + s * (2 * HC * HIDDEN * 2 + HIDDEN * 2)
    w = (O_RANK * d["G"], d["group_k"])
    return {
        "seam": seam,
        "wqkv": (Q_RANK + HEAD_DIM) * HIDDEN + (Q_RANK + HEAD_DIM) // 32 * HIDDEN // 32,
        "qkv": s * (RECORD + Q_RANK * 2),
        "wq_b": d["H"] * HEAD_DIM * Q_RANK + d["H"] * HEAD_DIM // 32 * Q_RANK // 32,
        "split": s * (keys * RECORD + d["H"] * HEAD_DIM * 2),
        "combine": s * nchunk * d["H"] * (HEAD_DIM * 2 + 8),
        "wo_a": w[0] * w[1] + w[0] // 32 * w[1] // 32,
        "wo_b": HIDDEN * w[0] + HIDDEN // 32 * w[0] // 32,
        "ffn_seam": seam + tp * s * HIDDEN * 2,
        "ffn_seam_rest": s * HIDDEN * 2,
        "xq": s * HIDDEN * 2,
        "router": EXPERTS * HIDDEN * 2,
        "route": s * EXPERTS * 4 * 4,
        "shared": 2 * d["sh"] * HIDDEN + 2 * d["sh"] // 32 * HIDDEN // 32,
        "ug": e * (2 * d["inter"] * HIDDEN // 2 + 2 * d["inter"] * HIDDEN // 32),
        "down": e * (HIDDEN * d["inter"] // 2 + HIDDEN * d["down_cols"])
        + HIDDEN * d["sh"]
        + HIDDEN // 32 * d["sh"] // 32,
        "reduce": tp * s * HIDDEN * 4,
    }


def stages(meta: dict, distinct) -> dict:
    b = stage_bytes(meta, distinct)
    seam_last = next(k for i, k, _ in points(meta)["K2"] if i == K2_SEAM_POINT + 2)

    def st(name, end, key, weights, xrank=False):
        return {"name": name, "end": end, "bytes": b[key], "weights": weights, "xrank": xrank}

    return {
        "K1": [
            st("attn seam + key table", "k1.seam_kt", "seam", True),
            st("wqkv", "k1.wqkv", "wqkv", True),
            st("q/kv norm, KV insert", "k1.qkv", "qkv", False),
            st("wq_b + rope", "k1.wq_b", "wq_b", True),
        ],
        "K2": [
            st("split attention", "back.split", "split", False),
            st("combine", "back.combine", "combine", False),
            st("wo_a", "back.woa", "wo_a", True),
            # wo_b's partials pushed to every rank, and the seam's reduce of them: the cross-rank stages
            st("wo_b + push", "back.wob", "wo_b", True, xrank=True),
            st("FFN seam reduce+slice", "seam.reduce_slice", "ffn_seam", True, xrank=True),
            st("FFN seam norm/gate", seam_last, "ffn_seam_rest", False),
            st("MoE xq", "moe.xq", "xq", False),
            st("router", "moe.router", "router", True),
            st("route", "moe.route", "route", False),
            st("shared gate/up", "moe.shared", "shared", True),
            st("ug (routed gate/up)", "moe.ug", "ug", True),
            st("down (routed + shared)", "moe.down", "down", True),
            st("MoE reduce", "moe.reduce", "reduce", False, xrank=True),
        ],
    }


def legacy(doc: dict) -> dict | None:
    """A run saved before this tool, one JSON a case with each point's medians over the steps ("timeline":
    "k1_points" / "k2_points") and no stamps: the same tables from those medians."""
    tl = doc.get("timeline")
    if not isinstance(tl, dict) or "k1_points" not in tl:
        return None
    c = doc["config"]
    meta = {
        "layer": c["layer"],
        "rows": c["s"],
        "requests": c.get("requests"),
        "tokens_per_req": c.get("tokens_per_req"),
        "ratio": c["ratio"],
        "index": c["index"],
        "fold": c["fold"],
        "tp": c["tp"],
        "tuned": c["tuned"],
        "gate_deferred": c.get("gate_deferred", False),
        "generic": c.get("generic", False),
    }

    def med(d, k):
        return None if not d.get(k) else d[k]["median"]

    agg = {"start": {"K1": 0.0}, "points": {}}
    if (k2s := tl.get("k2_start_after_k1_start_us")) is not None:
        agg["start"]["K2"] = k2s["median"]
    for launch, rows in (("K1", tl["k1_points"]), ("K2", tl["k2_points"])):
        agg["points"][launch] = {
            r["key"]: {
                "n": med(r, "n_ctas"),
                "first": med(r, "first_us"),
                "median": med(r, "median_us"),
                "last": med(r, "last_us"),
                "iters": r["iters_written"],
            }
            for r in rows
            if r.get("iters_written")
        }
    ev = doc.get("events_us", {})
    got = doc.get("distinct", {}).get("device_per_iter") or []
    distinct = float(np.median(got)) if got else doc.get("distinct", {}).get("target")
    routing = "a run saved before this tool (no stamps: its per-point medians)"
    if got:
        routing += f"; device distinct experts median {distinct:g} ({min(got)}-{max(got)})"
    return {
        "meta": meta,
        "agg": agg,
        "events_us": {"K1": med(ev, "k1"), "K2": med(ev, "k2")},
        "distinct": distinct,
        "routing": routing,
    }


# ---------------------------------------------------------------- the step's caches (vLLM's numerics test's)


def paged_cache(num_blocks: int, block: int, device):
    """[blocks, block, 584] u8 over pages of round_up(block * 584, 576) bytes, as vLLM binds a packed V4 cache."""
    import torch

    page = -(-block * RECORD // ALIGN) * ALIGN
    raw = torch.zeros(num_blocks * page, dtype=torch.uint8, device=device)
    return torch.as_strided(raw, (num_blocks, block, RECORD), (page, RECORD, 1))


def clone_paged(t):
    """A paged cache's copy in memory of its own, same shape and strides."""
    import torch

    if t is None:
        return None
    n = t.shape[0] * t.stride(0)
    raw = torch.empty(n, dtype=torch.uint8, device=t.device)
    raw.copy_(torch.as_strided(t, (n,), (1,), t.storage_offset()))
    return torch.as_strided(raw, tuple(t.shape), tuple(t.stride()))


def rope_rows(kv, positions, cos_sin):
    """GPT-J RoPE of the last 64 dims (fp32 math, bf16 out)."""
    import torch

    cs = cos_sin[positions.long()]
    cos, sin = cs[:, :32], cs[:, 32:]
    x = kv.float()
    e, o = x[:, NOPE::2].clone(), x[:, NOPE + 1 :: 2].clone()
    x[:, NOPE::2] = e * cos - o * sin
    x[:, NOPE + 1 :: 2] = e * sin + o * cos
    return x.to(torch.bfloat16)


def write_records(cache, block: int, slots, kv) -> None:
    """fp8_ds_mla records of roped bf16 rows at `slots`: 448 nope dims in e4m3 with a UE8M0 per 64, the rope
    dims in bf16, as vLLM's insert writes them."""
    import torch

    fp8, fp8_max = torch.float8_e4m3fn, 448.0
    nope = kv.float()[:, :NOPE].view(-1, 7, 64)
    exp = torch.ceil(torch.log2(nope.abs().amax(-1).clamp_min(1e-4) / fp8_max))
    q = (nope * torch.exp2(-exp)[..., None]).clamp(-fp8_max, fp8_max).reshape(-1, NOPE)
    data = torch.cat([q.to(fp8).view(torch.uint8), kv[:, NOPE:].contiguous().view(torch.uint8)], 1)
    scales = torch.zeros(kv.shape[0], 8, dtype=torch.uint8, device=kv.device)
    scales[:, :7] = (exp + 127).clamp(0, 255).to(torch.uint8)
    n = cache.untyped_storage().nbytes() - cache.storage_offset()
    flat = torch.as_strided(cache, (n,), (1,))
    slots = slots.to(kv.device).long()
    b, o = slots // block, slots % block
    d0 = b * cache.stride(0) + o * DATA
    s0 = b * cache.stride(0) + block * DATA + o * 8
    ar = torch.arange(DATA, device=kv.device)
    flat[(d0[:, None] + ar).reshape(-1)] = data.reshape(-1)
    ar = torch.arange(8, device=kv.device)
    flat[(s0[:, None] + ar).reshape(-1)] = scales.reshape(-1)


def normed_kv(n: int, kv_norm, g, device):
    import torch

    x = torch.randn(n, HEAD_DIM, generator=g).to(device)
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)) * kv_norm.float()).to(torch.bfloat16)


def decode_step(ratio, R, T, kv_norm, cos_sin, seed, ctx_lo, ctx_hi) -> dict:
    """R requests x T tokens past random contexts in [ctx_lo, ctx_hi): the step's metadata as vLLM's builders
    lay it out, its window rows and (ratio > 0) the compressed cache filled, a random top-512 a token."""
    import torch

    g = torch.Generator().manual_seed(seed)
    dev = kv_norm.device
    ctx = [int(c) for c in torch.randint(ctx_lo, ctx_hi, (R,), generator=g)]
    M = R * T
    spans = [(max(0, c - WINDOW - T) // SWA_BLOCK, (c + T - 1) // SWA_BLOCK) for c in ctx]
    n_swa = 1 + sum(hi - lo + 1 for lo, hi in spans)
    perm = (torch.randperm(n_swa - 1, generator=g) + 1).tolist()
    bt = torch.zeros(R, max(hi for _, hi in spans) + 1, dtype=torch.int64)
    for r, (lo, hi) in enumerate(spans):
        for lb in range(lo, hi + 1):
            bt[r, lb] = perm.pop()
    swa = paged_cache(n_swa, SWA_BLOCK, dev)

    def slot(r, p):
        return int(bt[r, p // SWA_BLOCK]) * SWA_BLOCK + p % SWA_BLOCK

    pos = [ctx[r] + t for r in range(R) for t in range(T)]
    t2r = [r for r in range(R) for _ in range(T)]
    swa_idx = torch.full((M, WINDOW), -1, dtype=torch.int32)
    swa_len = torch.zeros(M, dtype=torch.int32)
    for i in range(M):
        ps = range(max(pos[i] - WINDOW + 1, 0), pos[i] + 1)
        swa_idx[i, : len(ps)] = torch.tensor([slot(t2r[i], p) for p in ps])
        swa_len[i] = len(ps)
    hist = [(r, p) for r in range(R) for p in range(max(0, ctx[r] - WINDOW - T), ctx[r])]
    hp = torch.tensor([p for _, p in hist], device=dev)
    kv = rope_rows(normed_kv(len(hist), kv_norm, g, dev), hp, cos_sin)
    write_records(swa, SWA_BLOCK, torch.tensor([slot(r, p) for r, p in hist]), kv)
    step = {
        "M": M,
        "ctx": ctx,
        "positions": torch.tensor(pos, dtype=torch.int64, device=dev),
        "slot_mapping": torch.tensor([slot(t2r[i], pos[i]) for i in range(M)], dtype=torch.int64, device=dev),
        "token_to_req": torch.tensor(t2r, dtype=torch.int32, device=dev),
        "swa_indices": swa_idx.to(dev),
        "swa_lens": swa_len.to(dev),
        "swa_cache": swa,
        "topk": None,
        "comp_cache": None,
        "comp_block_table": None,
    }
    if ratio:
        entries = CACHE_BLOCK // ratio
        lens = [(c + T) // ratio for c in ctx]
        nblk = [-(-n // entries) for n in lens]
        perm = (torch.randperm(sum(nblk), generator=g) + 1).tolist()
        cbt = torch.zeros(R, max(nblk), dtype=torch.int32)
        for r in range(R):
            for b in range(nblk[r]):
                cbt[r, b] = perm.pop()
        comp = paged_cache(1 + sum(nblk), entries, dev)
        for r in range(R):
            idx = torch.arange(lens[r])
            slots = cbt[r, idx // entries].long() * entries + idx % entries
            kv = rope_rows(normed_kv(lens[r], kv_norm, g, dev), (idx * ratio).to(dev), cos_sin)
            write_records(comp, entries, slots, kv)
        topk = torch.full((M, TOPK_KEYS), -1, dtype=torch.int32)
        for i in range(M):
            cand = (pos[i] + 1) // ratio
            topk[i, : min(cand, TOPK_KEYS)] = torch.randperm(cand, generator=g)[:TOPK_KEYS].to(torch.int32)
        step.update(topk=topk.to(dev), comp_cache=comp, comp_block_table=cbt.to(dev))
    return step


def layer_inputs(M: int, device):
    """x, residual, post mix, res mix, pre mix at the attention seam, the same on every rank."""
    import torch

    bf = torch.bfloat16
    gi = torch.Generator().manual_seed(11)
    res = torch.randn(M, HC, HIDDEN, generator=gi)
    res = (res * torch.rsqrt(res.pow(2).mean(-1, keepdim=True))).to(bf).to(device)
    x = (torch.randn(M, HIDDEN, generator=gi) * 0.5).to(bf).to(device)
    comb = torch.rand(M, HC, HC, generator=gi) + 0.1
    for _ in range(20):
        comb = comb / comb.sum(-1, keepdim=True)
        comb = comb / comb.sum(-2, keepdim=True)
    post = (torch.sigmoid(torch.randn(M, HC, 1, generator=gi)) * 2).to(device)
    pre = (torch.sigmoid(torch.randn(M, HC, generator=gi)) + 1e-6).to(device)
    return x.contiguous(), res.contiguous(), post.contiguous(), comb.to(device).contiguous(), pre.contiguous()


# ---------------------------------------------------------------- weights


def rope_table(max_pos: int, device, base: float = 10000.0):
    """[positions, 64] f32, 32 cos then 32 sin (the kernels' layout; plain RoPE, not the checkpoint's YaRN:
    values only need to be finite)."""
    import torch

    inv = 1.0 / (base ** (torch.arange(0, ROPE, 2, dtype=torch.float64) / ROPE))
    f = torch.outer(torch.arange(max_pos, dtype=torch.float64), inv)
    return torch.cat([f.cos(), f.sin()], 1).float().contiguous().to(device)


def make_weights(tp: int, rank: int, device, seed: int, max_pos: int) -> dict:
    """One layer's tensors on this rank in vLLM's loaded layout: replicated ones from CPU generators seeded alike
    on every rank, TP shards from device generators seeded per rank (values as the numerics test draws them)."""
    import torch

    bf, f32, u8 = torch.bfloat16, torch.float32, torch.uint8
    e4m3, fp4 = torch.float8_e4m3fn, torch.float4_e2m1fn_x2
    d = _dims(tp)
    g = torch.Generator().manual_seed(seed + 1000)
    gr = torch.Generator().manual_seed(seed + 2000)
    gs = torch.Generator(device=device).manual_seed(seed + 1001 + rank)
    gd = torch.Generator(device=device).manual_seed(seed + 2001 + rank)

    def rep(*shape, s=1.0):
        return (torch.randn(*shape, generator=g) * s).to(device)

    def mxfp8(n, k, gen):
        dev = gen.device
        w = torch.randn(n, k, generator=gen, device=dev).clamp(-6, 6).to(e4m3)
        sc = torch.randint(118, 123, (n // 32, k // 32), generator=gen, device=dev, dtype=u8)
        return w.to(device).contiguous(), sc.to(device).contiguous()

    w = {}
    for sub in ("attn", "ffn"):
        w[f"hc_{sub}_fn"] = rep(MIX, HC * HIDDEN, s=0.01).to(f32).contiguous()
        w[f"hc_{sub}_scale"] = (rep(3, s=0.5).abs() + 0.5).to(f32).contiguous()
        w[f"hc_{sub}_base"] = rep(MIX, s=0.1).to(f32).contiguous()
        w[f"{sub}_norm"] = (1 + rep(HIDDEN, s=0.1)).to(bf).contiguous()
    w["wqkv"], w["wqkv_s"] = mxfp8(Q_RANK + HEAD_DIM, HIDDEN, g)
    w["q_norm"] = (1 + rep(Q_RANK, s=0.1)).to(bf).contiguous()
    w["kv_norm"] = (1 + rep(HEAD_DIM, s=0.1)).to(bf).contiguous()
    w["wq_b"], w["wq_b_s"] = mxfp8(d["H"] * HEAD_DIM, Q_RANK, gs)
    w["wo_a"], w["wo_a_s"] = mxfp8(d["G"] * O_RANK, d["group_k"], gs)
    w["wo_b"], w["wo_b_s"] = mxfp8(HIDDEN, d["G"] * O_RANK, gs)
    w["sink"] = torch.randn(d["H"], generator=gs, device=device).to(f32).contiguous()
    w["cos_sin"] = rope_table(max_pos, device)
    w["gate_w"] = (torch.randn(EXPERTS, HIDDEN, generator=gr) * 0.02).to(bf).to(device)
    w["bias"] = (torch.randn(EXPERTS, generator=gr) * 0.02).to(f32).to(device)
    inter, inter_real = d["inter"], MOE_INTER // tp
    w13 = torch.randint(0, 256, (EXPERTS, 2 * inter, HIDDEN // 2), generator=gd, device=device, dtype=u8)
    w2 = torch.randint(0, 256, (EXPERTS, HIDDEN, inter // 2), generator=gd, device=device, dtype=u8)
    if inter > inter_real:  # the loader's padding, zero
        for half in (0, inter):
            w13[:, half + inter_real : half + inter] = 0
        w2[..., inter_real // 2 :] = 0
    w["w13"], w["w2"] = w13.view(fp4), w2.view(fp4)
    w["w13_s"] = torch.randint(
        118, 122, (EXPERTS * 2 * inter, HIDDEN // 32), generator=gd, device=device, dtype=u8
    )
    w["w2_s"] = torch.randint(
        118, 122, (EXPERTS * HIDDEN, d["down_cols"]), generator=gd, device=device, dtype=u8
    )
    w["sgu"], w["sgu_s"] = mxfp8(2 * d["sh"], HIDDEN, gs)
    w["sw2"], w["sw2_s"] = mxfp8(HIDDEN, d["sh"], gs)
    return w


def clone_weights(w: dict) -> dict:
    """Every tensor in memory of its own (1-byte dtypes copied as bytes: FP4 may have no copy kernel)."""
    import torch

    out = {}
    for k, v in w.items():
        one_byte = v.element_size() == 1 and v.dtype != torch.uint8
        out[k] = v.view(torch.uint8).clone().view(v.dtype) if one_byte else v.clone()
    return out


# ---------------------------------------------------------------- routing


def host_topk(score, bias, topk: int = TOPK):
    return (score + bias.float()).topk(topk, dim=1).indices


def calibrate_bias(score, base_bias, target: int, boost: float, seeds: int):
    """A bias whose rows' top-6 union is nearest `target`: +boost on K experts of a random subset (each row then
    picks inside it), K and the subset searched. -> (bias [E] f32 CPU, info)."""
    import torch

    E, best = score.shape[1], None
    for seed in range(seeds):
        perm = torch.randperm(E, generator=torch.Generator().manual_seed(4242 + seed))
        for k in range(TOPK, E + 1):
            b = base_bias.clone()
            b[perm[:k]] += boost
            u = int(host_topk(score, b).unique().numel())
            if best is None or abs(u - target) < best[0]:
                best = (abs(u - target), seed, k, b, u)
            if u >= target + 2 * TOPK:  # the union grows about with k: past it
                break
        if best[0] == 0:
            break
    _, seed, k, b, u = best
    return b, {"subset_seed": seed, "boosted_experts": k, "host_distinct": u}


# ---------------------------------------------------------------- the GPU side


class _LaunchTimer:
    """Stands in for the runner module's ``_run_compiled``: while `events` is a list, each launch goes between two
    CUDA events on the current stream (the runner launches on it)."""

    def __init__(self, orig):
        self.orig, self.events = orig, None

    def __call__(self, launcher, *args):
        if self.events is None:
            return self.orig(launcher, *args)
        import torch

        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        out = self.orig(launcher, *args)
        b.record()
        self.events.append((a, b))
        return out


def _noop_select(normed, qr):
    """An index source's compressor and indexer, left out: the top-k stays the step's random one."""
    return None


class Session:
    """One TP rank's runner (timeline build) and its weight copies."""

    def __init__(self, ctx):
        import torch

        self.ctx, self.opts = ctx, ctx.options
        props = torch.cuda.get_device_properties(ctx.device)
        arch = getattr(props, "gcnArchName", "").split(":")[0]
        if not arch.startswith("gfx950"):
            raise SystemExit(f"deepseek_v41's adapter builds gfx950 weights; this GPU is {arch!r}")
        if props.multi_processor_count < 256:
            raise SystemExit(
                f"the mono kernels keep 256 CTAs resident; this GPU has {props.multi_processor_count} CUs"
            )
        import vllm.models.deepseek_v41.amd.mono.runner as mono_runner
        from vllm.models.deepseek_v41.amd.mono.attention.back import BACK_POINTS as BP
        from vllm.models.deepseek_v41.amd.mono.attention.front import FRONT_POINTS as FP
        from vllm.models.deepseek_v41.amd.mono.attention.plan import Dims as AttnDims
        from vllm.models.deepseek_v41.amd.mono.common.arch import GFX942
        from vllm.models.deepseek_v41.amd.mono.layer import K2_POINTS as K2P
        from vllm.models.deepseek_v41.amd.mono.layer import K2_SEAM_POINT as K2S
        from vllm.models.deepseek_v41.amd.mono.layer import scratch_layout
        from vllm.models.deepseek_v41.amd.mono.stages.moe import TL_STAGES as TLS
        from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import MoeBuild, route_shape

        if GFX942:
            raise SystemExit("FlyDSL targets gfx942 (the ARCH variable?): this adapter builds gfx950 weights")
        if (FP, BP, K2S, K2P, tuple(TLS)) != (FRONT_POINTS, BACK_POINTS, K2_SEAM_POINT, K2_POINTS, TL_STAGES):
            raise SystemExit("this vLLM's mono timeline layout is not v0.34.0's: update the adapter's points")
        self.runner_mod = mono_runner
        self.scratch_layout, self.MoeBuild, self.route_shape = scratch_layout, MoeBuild, route_shape
        self.AttnDims = AttnDims
        self.timer = _LaunchTimer(mono_runner._run_compiled)
        mono_runner._run_compiled = self.timer
        o = self.opts
        self.max_pos = o["ctx_hi"] + 2 * MAX_TOKENS + 128
        master = make_weights(ctx.world, ctx.rank, ctx.device, o["seed"], self.max_pos)
        self.copies = [master] + [clone_weights(master) for _ in range(ctx.copies - 1)]
        self.base_bias = master["bias"].detach().cpu().clone()
        torch.cuda.synchronize()
        gib = sum(v.numel() * v.element_size() for v in master.values()) / 2**30
        ctx.say(f"deepseek_v41: {ctx.copies} weight copies of {gib:.2f} GiB a rank")
        self.runner = mono_runner.DSV41MonoLayer(
            ctx.world, ctx.rank, ctx.group, ctx.device, timeline=True, generic=bool(o["generic"])
        )

    def set_bias(self, bias) -> None:
        import torch

        for c in self.copies:
            c["bias"].copy_(bias.to(self.ctx.device))
        torch.cuda.synchronize()

    def mono_weights(self, w: dict, ratio: int):
        m = self.runner_mod
        attn = m.AttnWeights(
            layer_id=21, wqkv=w["wqkv"], wqkv_scale=w["wqkv_s"], q_norm=w["q_norm"], kv_norm=w["kv_norm"],
            wq_b=w["wq_b"], wq_b_scale=w["wq_b_s"], wo_a=w["wo_a"], wo_a_scale=w["wo_a_s"], wo_b=w["wo_b"],
            wo_b_scale=w["wo_b_s"], attn_sink=w["sink"], cos_sin=w["cos_sin"], ratio=ratio,
        )  # fmt: skip
        attn.check(self.AttnDims(self.ctx.world))
        mw = m.MonoLayerWeights(
            attn=attn, hc_attn_fn=w["hc_attn_fn"], hc_attn_scale=w["hc_attn_scale"],
            hc_attn_base=w["hc_attn_base"], attn_norm=w["attn_norm"], hc_ffn_fn=w["hc_ffn_fn"],
            hc_ffn_scale=w["hc_ffn_scale"], hc_ffn_base=w["hc_ffn_base"], ffn_norm=w["ffn_norm"],
            gate_w=w["gate_w"], bias=w["bias"], w13=w["w13"], w13_s=w["w13_s"], w2=w["w2"], w2_s=w["w2_s"],
            sgu=w["sgu"], sgu_s=w["sgu_s"], sw2=w["sw2"], sw2_s=w["sw2_s"],
        )  # fmt: skip
        mw.check(self.ctx.world)
        return mw

    def case(self, kind: str, rows: int) -> "Case":
        return Case(self, kind, rows)

    def close(self) -> None:
        import torch

        torch.cuda.synchronize()
        self.runner.peer.close()
        self.runner_mod._run_compiled = self.timer.orig


class Case:
    """One (layer kind, rows): the step, its caches on every weight copy, the inputs."""

    def __init__(self, session: Session, kind: str, rows: int):
        import torch

        self.s, ctx, o = session, session.ctx, session.opts
        self.meta = case_meta(kind, rows, ctx.world, o)
        M, ratio = self.meta["rows"], self.meta["ratio"]
        runner = session.runner
        self.tuned = runner.tuned(M, ratio)
        rs = session.route_shape(session.MoeBuild(tokens=M, tp=ctx.world, tuned=True))
        deferred = self.tuned and rs.router_groups[0] > 1
        if (self.tuned, deferred) != (self.meta["tuned"], self.meta["gate_deferred"]):
            raise SystemExit(
                f"{kind} at {M} rows: this vLLM builds it otherwise than the adapter's points assume"
            )
        master = session.copies[0]
        self.step = decode_step(
            ratio, self.meta["requests"], self.meta["tokens_per_req"], master["kv_norm"], master["cos_sin"],
            seed=7 + 1000 * ratio + M, ctx_lo=o["ctx_lo"], ctx_hi=o["ctx_hi"],
        )  # fmt: skip
        self.meta["ctx"] = self.step["ctx"]
        st = self.step
        self.caches = [(st["swa_cache"], st["comp_cache"])] + [
            (clone_paged(st["swa_cache"]), clone_paged(st["comp_cache"])) for _ in session.copies[1:]
        ]
        self.mws = [session.mono_weights(c, ratio) for c in session.copies]
        self.inputs = layer_inputs(M, ctx.device)
        self.outs = runner._outs(M, self.inputs[1])
        self.copies = len(session.copies)
        self.layout = session.scratch_layout(M, ctx.world, tuned=self.tuned)
        self.score = None
        self.bias_for: dict = {}
        self.meta["calibration"] = {}
        torch.cuda.synchronize()

    def run(self, copy: int, timed) -> None:
        st, (swa, comp) = self.step, self.caches[copy]
        x, res, post, comb, pre = self.inputs
        self.s.timer.events = timed
        try:
            self.s.runner.forward(
                self.mws[copy], x, res, post, comb, pre, st["positions"], st["slot_mapping"], swa,
                st["swa_indices"], st["swa_lens"], st["token_to_req"], topk_indices=st["topk"],
                comp_cache=comp, comp_block_table=st["comp_block_table"], outs=self.outs,
                fold=self.meta["fold"], select=_noop_select if self.meta["index"] else None,
            )  # fmt: skip
        finally:
            self.s.timer.events = None

    def stamps(self) -> dict:
        r = self.s.runner
        return {"K1": r.tl1.cpu().numpy(), "K2": r.tl2.cpu().numpy()}

    def _scratch(self, region: str, nbytes: int):
        off, _ = self.layout[region]
        return self.s.runner.scratch(self.meta["rows"], self.tuned)[off : off + nbytes]

    def route_ids(self):
        """Every row's top-6 from the route table K2 wrote (copy 0's (id, tag) pairs)."""
        import torch

        M = self.meta["rows"]
        pairs = self._scratch("route", M * 2 * TOPK * 8).view(torch.int32)
        return pairs.view(M, 2 * TOPK, 2)[:, :TOPK, 0].clone()

    def distinct(self) -> int:
        return int(self.route_ids().unique().numel())

    def route(self, target) -> None:
        """Confine the routing to about `target` distinct experts (None: the natural routing). Collective."""
        import torch
        import torch.distributed as dist

        s = self.s
        if not target:
            s.set_bias(s.base_bias)
            return
        if target not in self.bias_for:
            if self.score is None:
                M = self.meta["rows"]
                x = self._scratch("normed", M * HIDDEN * 2).view(torch.bfloat16).view(M, HIDDEN)
                logits = x.float() @ self.mws[0].gate_w.float().t()
                self.score = torch.nn.functional.softplus(logits).sqrt().cpu()
            tgt = max(TOPK, min(int(target), EXPERTS, TOPK * self.meta["rows"]))
            bias, info = torch.empty(EXPERTS, dtype=torch.float32), [None]
            if s.ctx.rank == 0:
                bias, info[0] = calibrate_bias(
                    self.score, s.base_bias, tgt, s.opts["boost"], s.opts["calib_seeds"]
                )
            dist.broadcast(bias, src=0, group=s.ctx.group)
            dist.broadcast_object_list(info, src=0, group=s.ctx.group)
            self.bias_for[target] = bias
            self.meta["calibration"][str(target)] = info[0]
        s.set_bias(self.bias_for[target])


# ---------------------------------------------------------------- scaffold --from-trace: the dense linears' calls
# The shapes of its MXFP8 dense linears (32 x 32 weight blocks, E8M0 scales). Every dense linear of a layer runs through
# vLLM's block32 MXFP8 GEMM on ROCm (`rocm_mxfp8_block32_gemm_quant`, `rocm_mxfp8_block32_gemm`): bf16 rows in, an e4m3
# weight (n, k) with one E8M0 scale per 32 x 32 block, bf16 out. Their (n, k) a rank are the config's, split by the
# tensor parallelism where vLLM splits them (references/models/deepseek_v41.md): the fused wq_a|wkv and the indexer's
# wq_b are replicated, wq_b and the shared expert's gate_up split their outputs, wo_b and the shared expert's down their
# inputs. vLLM's own tile table for the GEMM (`_TUNED` in the caller's module, keyed by (n, k)) says which of them it
# tuned; one it did not runs its default tiles, which the notes say.

_OPS = ("rocm_mxfp8_block32_gemm_quant", "rocm_mxfp8_block32_gemm")


def linears(config: dict, tp: int) -> dict[str, tuple[int, int, int]]:
    """(n, k) a rank of each dense linear, by name, and how many times a step makes it (its layers): the backbone's
    five a layer, the indexer's wq_b on the index-source layers, the Engram layers' wkv (its value and hc_mult keys,
    split by output) and the DSpark draft's input projection (the target layers' hidden states side by side). The
    draft's layers are the backbone's decoder layer at the same shapes, once a step each, and each also runs its
    fused wq_a|wkv over the projected context to store the context KV (DSparkDeepseekV4Model's
    precompute_and_store_context_kv): twice a step for that one."""
    hidden, q_lora, head = config["hidden_size"], config["q_lora_rank"], config["head_dim"]
    shared = config["moe_intermediate_size"] * config.get("n_shared_experts", 1)
    o_in = config["o_groups"] * config["o_lora_rank"]
    layers = config["num_hidden_layers"]
    draft = (config.get("num_nextn_predict_layers") or 0) if config.get("dspark_target_layer_ids") else 0
    engram = config.get("engram_layer_ids") or []
    wkv = hidden * (config.get("hc_mult", 1) + 1)
    for name, size in (
        ("heads x head_dim", config["num_attention_heads"] * head),
        ("o_groups x o_lora_rank", o_in),
        ("shared expert intermediate", shared),
        *((("Engram wkv", wkv),) if engram else ()),
    ):
        if size % tp:
            raise AdapterError(f"{name} {size} does not split over {tp} ranks")
    found = {
        "fused wq_a|wkv": (q_lora + head, hidden, layers + 2 * draft),
        "wq_b": (config["num_attention_heads"] * head // tp, q_lora, layers + draft),
        "wo_b": (hidden, o_in // tp, layers + draft),
        "shared expert gate_up": (2 * shared // tp, hidden, layers + draft),
        "shared expert down": (hidden, shared // tp, layers + draft),
    }
    if config.get("index_n_heads"):
        found["indexer wq_b"] = (
            config["index_n_heads"] * config["index_head_dim"],
            q_lora,
            len(config.get("index_source_layer_ids") or []) or layers,
        )
    if engram:
        orders = config["engram_max_ngram_size"] - 1  # the 2- to max-grams
        found["Engram wkv"] = (
            wkv // tp,
            config["engram_n_heads"] * config["engram_head_dim"] * orders,
            len(engram),
        )
    if config.get("dspark_target_layer_ids"):
        found["DSpark draft input projection"] = (hidden, hidden * len(config["dspark_target_layer_ids"]), 1)
    return found


def tuned(source, module: str) -> set[tuple[int, int]]:
    """The (n, k) keys of vLLM's tile table in `module`."""
    found = source.module_tree(module)
    for node in found[1].body if found else ():
        target = (
            node.target
            if isinstance(node, ast.AnnAssign)
            else (node.targets[0] if isinstance(node, ast.Assign) else None)
        )
        if isinstance(target, ast.Name) and target.id == "_TUNED" and isinstance(node.value, ast.Dict):
            return {tuple(ast.literal_eval(k)) for k in node.value.keys if k is not None}
    return set()


def calls(*, op, caller, params, tensors, config, tp, rows, source) -> dict:
    if op not in _OPS:
        raise AdapterError(f"deepseek_v41 knows the calls of {', '.join(_OPS)}, not of {op or caller}")
    if config.get("quantization_config", {}).get("weight_block_size") not in ([32, 32], None):
        raise AdapterError("the checkpoint's weight blocks are not 32 x 32")
    scale = config.get("quantization_config", {}).get("scale_fmt", "ue8m0")
    scale_dtype = {"ue8m0": "float8_e8m0"}.get(scale)
    if scale_dtype is None:
        raise AdapterError(f"scale format {scale} has no AKLR dtype here")
    roles = {}
    for name in tensors:
        roles[name] = "scale" if "scale" in name else "weight" if "weight" in name else "x"
    if sorted(roles.values()) != ["scale", "weight", "x"]:
        raise AdapterError(f"{caller}'s tensors {tensors} are not an activation, a weight and its scale")
    table = tuned(source, caller.rsplit(".", 1)[0])
    out = []
    for label, (n, k, per_step) in linears(config, tp).items():
        if table and (n, k) not in table:
            label += " (not in vLLM's tile table: its default tiles)"
        for r in rows:
            shapes = {
                "x": ([r, k], "bfloat16", None),
                "weight": ([n, k], "float8_e4m3fn", None),
                "scale": ([-(-n // 32), k // 32], scale_dtype, "uint8"),
            }
            args = {}
            for name, role in roles.items():
                shape, dtype, stored = shapes[role]
                args[name] = {"shape": shape, "dtype": dtype, **({"stored_as": stored} if stored else {})}
            for name in params:
                if name not in args and "dtype" in name:
                    args[name] = config.get("dtype", "bfloat16")
            out.append(
                {
                    "rows": r,
                    "label": label,
                    "per_step": per_step,
                    "args": args,
                    "result": [{"shape": [r, n], "dtype": "bfloat16"}],
                }
            )
    return {"format": "fk-calls/1", "function": caller, "calls": out}
