"""flydsl/gemm.md, small_m §6 Memory-side knobs (no evidence cited; both describe aiter's code).

line 397: "B's cache policy cannot be raced in aiter's generic kernel: its global->LDS copy is inline asm with `sc0`
fixed (`splitk_hgemm.py:542-557`)."
line 399: "aiter's generic kernel has no XCD band remap: it always keeps the plain order (`swizzle_for_cache_reuse`,
`splitk_hgemm.py:353-357`)."

On this machine's aiter (0.1.30.dev236) there is no splitk_hgemm.py; the generic gfx950 bf16 kernel is
aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py, and flydsl_hgemm() has a `b_non_temporal` knob (B's async
global->LDS loads with aux=2, the non-temporal hint) and a `group_m` knob (BlockSwizzle: an XCD remap plus M
grouping, applied when group_m > 0, the grid has >= 256 tiles and a multiple of 8). This check races both knobs
on that kernel: b_non_temporal True against False at small and moderate m, B below L2, between L2 and MALL;
group_m 4 against 0 at a grid above the 256-tile threshold and at one below it (where the code keeps the plain
order, so the two arms are the same order)."""
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__35_small_m_6_memory_side_knobs", "page": "flydsl/gemm.md", "statements": [397, 399]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def arm(**cfg):
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm

    def run(*, a, b, trans_b, bias, out_dtype, out):
        flydsl_hgemm(a, b, out=out, policy="ft", **cfg)
    return run


def small(m):
    # aiter's tuned row at m=16 n=256 k=7168 without its split-K (t16x64x128x4 w1x2x1)
    return dict(block_m=16, block_n=64, block_k=128, stages=4, m_waves=1, n_waves=2)


def big():
    return dict(block_m=128, block_n=128, block_k=64, stages=2, m_waves=2, n_waves=2)


def race(points, notes, n, k, ms, cfg_of, knob, on, off, line, claim, control_at=None):
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        cfg = cfg_of(m)
        a_run, b_run = arm(**cfg, **{knob: on}), arm(**cfg, **{knob: off})
        for label, fn in (("on", a_run), ("off", b_run)):
            acc = kb.accuracy(task, fn, case)
            snr = min(v.get("snr_db", -1) for v in acc.values())
            notes.append(f"{knob} n{n} k{k} {case} {label} snr {snr:.1f} dB")
            assert snr > 30, (knob, case, label, acc)
        arms = {"on": a_run, "off": b_run}
        if control_at == m:
            arms["on_again"] = a_run
        t = kb.time_kernels(task, case, arms)
        tiles = -(-m // cfg["block_m"]) * -(-n // cfg["block_n"])
        place = {"op": "gemm", "n": n, "k": k, "m": m, "kernel": "aiter flydsl_hgemm ft",
                 "tile": f"{cfg['block_m']}x{cfg['block_n']}x{cfg['block_k']}", "tiles": tiles,
                 "b_mib": round(n * k * 2 / 2**20, 1)}
        labels = {"b_non_temporal": ("B loads non-temporal (bnt)", "B loads default cache policy"),
                  "group_m": (f"XCD remap + group_m {on}", "plain tile order (group_m 0)")}[knob]
        points.append(kb.point(place, t["on"], t["off"], labels=labels, claim=claim(tiles), line=line))
        if "on_again" in t:
            points.append(kb.point(place, t["on"], t["on_again"], labels=(labels[0], "same build, second label"),
                                   control=True, line=line))


def run():
    points, notes = [], []
    # 397: is the cache policy of B a knob that changes time? (the page says it cannot be raced: claim None)
    race(points, notes, 7168, 7168, [16], small, "b_non_temporal", True, False, 397, lambda t: None, control_at=16)
    race(points, notes, 1024, 512, [16], small, "b_non_temporal", True, False, 397, lambda t: None)
    # dropped: the tile of aiter's tuned table's one _bnt row (m=128 n=7168 k=12288, t128x160x64x3 ks5 w2x2x1):
    # with split_k=5 the GPU hung (HW exception) in 2 of 3 fresh processes, with split_k=1 a process hung
    race(points, notes, 7168, 4096, [128, 256, 1024], lambda m: big(), "b_non_temporal", True, False, 397, lambda t: None,
         control_at=1024)
    # 399: the page says the order is always plain, i.e. group_m changes nothing: claim 'tie' everywhere
    race(points, notes, 7168, 4096, [64, 1024, 4096], lambda m: big(), "group_m", 4, 0, 399, lambda t: "tie")
    return {"points": points, "notes": notes,
            "finding": "aiter's generic gfx950 kernel exposes both a B non-temporal knob and an XCD remap (group_m); "
                       "the points give their effect"}
