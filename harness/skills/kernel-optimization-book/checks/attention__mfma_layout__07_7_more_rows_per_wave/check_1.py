"""attention/mfma_layout.md section 7 "More rows per wave", line 166 (evidence E16):

"*(field, E16)* D=64 forward, rows per wave doubled: non-MFMA instructions per unit of work 194 -> 151.5, sclk +9.2%
at the power cap, but loop-carried VGPRs 100 -> 192, occupancy 4 -> 2 waves per SIMD, cycles +11.5%: net -0.86%.
Price the occupancy step first (`registers_occupancy.md` section 3)."

E16's kernel (a gpt-oss D=64 FlyDSL forward with a ROWS_PER_WAVE knob) is not on this machine. The relation is
measured on aiter's Triton flash-attention forward (aiter.ops.triton.attention.mha.flash_attn_func), whose gfx950
default for D <= 64 is BLOCK_M=128 with 4 warps (32 query rows per wave); the other arm is BLOCK_M=256 with 4
warps (64 rows per wave, every K/V tile shared by twice the rows), everything else of the config the same. The
original place is E16's shape: B=4, Hq=64, Hkv=8, S=8192, D=64 (causal assumed). Other places: non-causal; short
sequences where the 128-row tile count is near or under 2x256 CUs (S=512, 1024, 2048, B=1); D=128 (register
budget doubles for O). The compiled kernels' VGPR count and spills are recorded beside each point.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "attention__mfma_layout__07_7_more_rows_per_wave", "page": "attention/mfma_layout.md",
        "statements": [166]}

# any task gives AKLR's graph clock; the arms below are plain closures on their own tensors
CLOCK_TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

PLACES = [  # (batch, hq, hkv, seq, d, causal)
    (4, 64, 8, 8192, 64, True),    # E16's shape
    (4, 64, 8, 8192, 64, False),
    (1, 64, 8, 2048, 64, True),    # 128-row tiles: 1024 (4 per CU); 256-row: 512
    (1, 64, 8, 1024, 64, True),    # 512 / 256 tiles
    (1, 64, 8, 512, 64, True),     # 256 / 128 tiles: the 64-row arm leaves half the CUs idle
    (4, 64, 8, 8192, 128, True),   # D=128: O state per lane doubles
]


def _config(d, rows_per_wave, waves_per_eu=None):
    from aiter.ops.triton._triton_kernels.attention.mha import _get_config
    import torch
    cfg = dict(_get_config(False, torch.bfloat16, head_dim_v=d, causal=True, max_seqlen_q=8192,
                           max_seqlen_k=8192, batch_heads=256))
    cfg["BLOCK_M"] = rows_per_wave * cfg["num_warps"]
    if waves_per_eu is not None:
        cfg["waves_per_eu"] = waves_per_eu
    return cfg


_REGS = {}


def _regs(key):
    """(vgprs, spills) of the _attn_fwd variant compiled for ``key`` (the newest cache entry when the call that
    preceded this compiled one, else what was recorded for the same key before)."""
    from aiter.ops.triton._triton_kernels.attention import mha as km
    try:
        caches = km._attn_fwd.device_caches
        kernels = [k for dev in caches.values() for k in dev[0].values()]
        if len(kernels) > _REGS.get("_n", 0):
            k = kernels[-1]
            _REGS[key] = {"n_regs": getattr(k, "n_regs", None), "n_spills": getattr(k, "n_spills", None)}
            _REGS["_n"] = len(kernels)
        return _REGS.get(key)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def run():
    import torch
    from aiter.ops.triton.attention.mha import flash_attn_func

    task = kb.Task(kb.schema_text(CLOCK_TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))

    points, notes = [], []
    torch.manual_seed(0)
    for i, (b, hq, hkv, s, d, causal) in enumerate(PLACES):
        q = torch.randn(b, s, hq, d, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(b, s, hkv, d, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(b, s, hkv, d, dtype=torch.bfloat16, device="cuda")
        c32, c64, c64w1 = _config(d, 32), _config(d, 64), _config(d, 64, waves_per_eu=1)
        f32 = lambda c=c32: flash_attn_func(q, k, v, causal=causal, config=c)
        f64 = lambda c=c64: flash_attn_func(q, k, v, causal=causal, config=c)
        f64w1 = lambda c=c64w1: flash_attn_func(q, k, v, causal=causal, config=c)
        # accuracy: both arms against torch SDPA (GQA expanded) in fp32 on a slice of heads
        o32 = f32()
        r32 = _regs((d, causal, 32, c32["waves_per_eu"]))
        o64 = f64()
        r64 = _regs((d, causal, 64, c64["waves_per_eu"]))
        o64w1 = f64w1()
        r64w1 = _regs((d, causal, 64, 1))
        hs = slice(0, 8)
        qq = q[:, :, hs].transpose(1, 2).float()
        kk = k[:, :, :1].transpose(1, 2).float().expand(-1, 8, -1, -1)
        vv = v[:, :, :1].transpose(1, 2).float().expand(-1, 8, -1, -1)
        bb = slice(0, 1)
        ref = torch.nn.functional.scaled_dot_product_attention(qq[bb], kk[bb], vv[bb], is_causal=causal)
        def snr(o):
            o = o[bb, :, hs].transpose(1, 2).float()
            return float(10 * torch.log10(ref.pow(2).mean() / (o - ref).pow(2).mean()))
        acc = {"snr_db_32rows": snr(o32), "snr_db_64rows": snr(o64), "snr_db_64rows_wpe1": snr(o64w1)}
        assert min(acc.values()) > 35, acc  # the reference's own bf16-input SNR is ~54 dB at every place
        del ref, qq, kk, vv, o32, o64, o64w1
        place = {"op": "attention_fwd", "batch": b, "n_heads": hq, "n_kv_heads": hkv, "seq": s, "head_dim": d,
                 "causal": causal, "kernel": "aiter triton _attn_fwd, 4 warps"}
        arms = {"32_rows_per_wave": f32, "64_rows_per_wave": f64, "64_rows_per_wave_wpe1": f64w1}
        if i == 0:
            arms["32_rows_per_wave_again"] = lambda c=c32: flash_attn_func(q, k, v, causal=causal, config=c)
        t = kb.time_arms(task, arms, rounds=16)
        points.append(kb.point(place, t["64_rows_per_wave"], t["32_rows_per_wave"],
                               labels=("64 rows/wave (BLOCK_M 256, 4 warps)", "32 rows/wave (BLOCK_M 128, 4 warps)"),
                               claim=None, original=(i == 0), line=166, accuracy=acc,
                               regs={"32": r32, "64": r64}))
        points.append(kb.point(place, t["64_rows_per_wave_wpe1"], t["32_rows_per_wave"],
                               labels=("64 rows/wave, waves_per_eu=1 (no register cap)",
                                       "32 rows/wave (BLOCK_M 128, 4 warps)"),
                               claim=None, original=(i == 0), line=166, accuracy=acc,
                               regs={"32": r32, "64_wpe1": r64w1}))
        if i == 0:
            points.append(kb.point(place, t["32_rows_per_wave"], t["32_rows_per_wave_again"],
                                   labels=("32 rows/wave", "32 rows/wave, second label"), control=True, line=166))
        del q, k, v
        torch.cuda.empty_cache()
    return {"points": points, "regs": {str(k): v for k, v in _REGS.items()},
            "finding": "doubling rows per wave at 4 warps: see per-place gap_pct (b slower than a)"}
