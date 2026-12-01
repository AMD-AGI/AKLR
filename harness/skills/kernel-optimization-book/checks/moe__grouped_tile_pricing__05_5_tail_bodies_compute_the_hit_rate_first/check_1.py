"""moe/grouped_tile_pricing.md §5, line 180 (E39):

"Two M-side tail bodies of an MXFP4 wgrad (32 and 64 MFMAs per phase) were each back-calculated to make their
tail tile ~17% faster. Measured on N-side bodies with those MFMA counts, the saving was almost all fixed (2.4 and
1.5 us per tile, under 1% per phase), so it shrinks as K grows; on a 128-column last block the half-N body also
saved 2% per phase."

The Turbo MXFP4 grouped wgrad (ca1fdd67) is not on this machine. The relation is general: a narrower body on a
boundary tile whose right part is dead, every tile a boundary tile, swept over K. Measured here on the delivered
FlyDSL bf16 GEMM builder (gemm_n1024_k4096, its plain MFMA launcher `_build_launcher`), same grid in both arms:
  - "full 128-wide body": tile 128x128 (BK 64, 2x2 waves) on a 128-column output; it stands for the full body run
    on a tile of which only the first 64 (or 32) columns are live: it does the same MFMAs and loads
  - "half-N body": tile 128x64 on the 64 live columns; "quarter-N body": tile 128x32 on the 32 live columns.
m = 32768 (256 tiles, one dispatch round on 256 CUs), K = 512, 2048, 8192, 32768 (8, 32, 128, 512 K phases of 64);
m = 131072 at K = 2048 (1024 tiles, four rounds of the full body) and m = 8192 at K = 2048 (64 tiles, a quarter of the CUs). The per-tile fixed part and the per-phase part of the saving
are fitted from the K sweep in the finding.
"""
import statistics
import sys
import tempfile

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__05_5_tail_bodies_compute_the_hit_rate_first",
        "page": "moe/grouped_tile_pricing.md", "statements": [180]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
FULL = (128, 128, 64, 2, 2)
HALF = (128, 64, 64, 2, 2)
QUARTER = (128, 32, 64, 2, 2)
PLACES = [(32768, 512), (32768, 2048), (32768, 8192), (32768, 32768), (131072, 2048), (8192, 2048)]


def _snr_db(out, ref):
    import torch
    err = (out.float() - ref.float()).pow(2).mean()
    sig = ref.float().pow(2).mean()
    return float("inf") if err == 0 else float(10 * torch.log10(sig / err))


def run():
    import torch
    mod = kb.load_dir(kb.unpack_impl(GEMM, tempfile.mkdtemp(prefix="kb_tail_")))
    task = kb.Task(kb.schema_text(GEMM, workloads=[{"m": 64}]))
    points, fits = [], {}
    torch.manual_seed(0)
    for m, k in PLACES:
        a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(128, k, dtype=torch.bfloat16, device="cuda")
        arms, outs = {}, {}
        for name, n, cfg in (("full", 128, FULL), ("half", 64, HALF), ("quarter", 32, QUARTER)):
            launch = mod._build_launcher(m, n, k, cfg)
            bn = b[:n].contiguous()
            out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
            launch(a, bn, out, stream=mod.fx.Stream(torch.cuda.current_stream()))
            torch.cuda.synchronize()
            ref = (a[:4096].float() @ bn.float().T)
            snr = _snr_db(out[:4096], ref)
            assert snr > 40, (name, m, k, snr)  # bf16 output of a K-long fp32 sum: ~50 dB expected
            outs[name] = snr

            def call(launch=launch, bn=bn, out=out):
                launch(a, bn, out, stream=mod.fx.Stream(torch.cuda.current_stream()))
            arms[name] = call
        if (m, k) == (32768, 2048):
            arms["full (control)"] = arms["full"]
        t = kb.time_arms(task, arms, rounds=16)
        place = {"op": "gemm", "n_live": 64, "tile_n": 128, "m": m, "k": k, "k_phases": k // 64,
                 "tiles": m // 128, "dtype": "bf16", "kernel": "flydsl gemm_n1024_k4096 _build_launcher"}
        points.append(kb.point(dict(place), t["half"], t["full"],
                               labels=("half-N body 128x64 on 64 live columns", "full 128x128 body on 64 live columns"),
                               claim="a", original=False, line=180, snr_db=outs))
        place_q = dict(place, n_live=32)
        points.append(kb.point(place_q, t["quarter"], t["full"],
                               labels=("quarter-N body 128x32 on 32 live columns", "full 128x128 body on 32 live columns"),
                               claim="a", original=False, line=180))
        if "full (control)" in t:
            points.append(kb.point(dict(place, n_live=128), t["full"], t["full (control)"],
                                   labels=("full 128x128 body", "full 128x128 body (same arm)"),
                                   control=True, line=180))
        med = {key: statistics.median(v) for key, v in t.items()}
        fits[(m, k)] = med
        points.append(kb.value(dict(place), [f - h for f, h in zip(t["full"], t["half"])],
                               what="saving of the half-N body per launch (us)", line=180))
        points.append(kb.value(place_q, [f - q for f, q in zip(t["full"], t["quarter"])],
                               what="saving of the quarter-N body per launch (us)", line=180))
        del a, b
        torch.cuda.empty_cache()
    # fit saving(K) = F + phases * P over the m = 32768 sweep (one tile per CU, so per-launch = per-tile)
    lines = []
    for body in ("half", "quarter"):
        xs = [k // 64 for (m, k) in sorted(fits) if m == 32768]
        ys = [fits[(32768, k)]["full"] - fits[(32768, k)][body] for k in (512, 2048, 8192, 32768)]
        fulls = [fits[(32768, k)]["full"] for k in (512, 2048, 8192, 32768)]
        xm, ym = statistics.mean(xs), statistics.mean(ys)
        p = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
        f = ym - p * xm
        per_phase_full = (fulls[-1] - fulls[0]) / (xs[-1] - xs[0])
        lines.append(f"{body}: saving = {f:.2f} us fixed + {p:.3f} us/phase "
                     f"({100 * p / per_phase_full:.1f}% of the full body's {per_phase_full:.3f} us/phase); "
                     f"savings at 8/32/128/512 phases {', '.join(f'{y:.2f}' for y in ys)} us of "
                     f"{', '.join(f'{x:.1f}' for x in fulls)} us")
    return {"points": points, "finding": "; ".join(lines)}
