"""moe/grouped_host_autotune.md section 3, "Cache compiled objects and launch closures, keyed on static shape".

line 83 (E8): "`M_total` changes from call to call wherever the token count does ...; a compile cache keyed on it
compiles per distinct count and keeps growing."
line 74: "Key the race on the static shape plus, at most, a coarse regime derived from M; never on `M_total` itself."
line 65: "Never key on tensor identity alone ... an identity-keyed cache ... returns stale data when an id is reused."

Primus-Turbo (the kernels E8 and the page cite) is not on this machine. The relation is measured on a delivered
FlyDSL MoE kernel that has exactly the pattern: fused_moe MXFP4 (model_dim 4096, 32 experts, topk 2), whose
`_build(M, D, I, E, K, G)` is an unbounded `functools.cache` keyed on the token count, with M a Constexpr of every
stage. Per distinct n_tokens we read: compile-cache entries, host wall time of the first call (trace + MLIR
compile, fresh FlyDSL disk cache) against a repeat call, and host RSS growth. Host wall time (time.perf_counter
around a synchronized call) is the ruler for compile cost; it is not a GPU-time reading. The GPU control is AKLR's
ruler on the same kernel under two labels. Line 65's relation (id and data_ptr reuse of per-step activations) is
read on fresh CUDA tensors made the way a step makes them.
"""
import sys; sys.path.insert(0, "/exp")
import os, tempfile, time, statistics, gc, weakref
os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="kb_flydsl_cold_")   # every compile is real
import kbcheck as kb

META = {"order": "moe__grouped_host_autotune__03_3_cache_compiled_objects_and_launch_clos",
        "page": "moe/grouped_host_autotune.md", "statements": [65, 74, 83]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096"
            "_n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
# distinct token counts as a step sees them; all in the kernel's SMALL regime (one tile body for M < 512)
COUNTS = [64, 65, 66, 67, 72, 80, 96, 100, 128, 160]
COUNTS2 = [168, 176, 184, 192, 200, 208, 216, 224, 232, 240]   # second series, cache bounded to 4 (cleared past 4)
CAP = 4
OP = {"op": "fused_moe", "model_dim": 4096, "n_experts": 32, "topk": 2, "inter_dim": 4096}


def rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return float("nan")


def run():
    import torch
    points = []
    mod = kb.load_dir(kb.unpack_impl(TEMPLATE))
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": m} for m in COUNTS + COUNTS2]))
    by_m = {int(c.split("=")[1]): c for c in task.cases}

    # warm the process (torch, HIP, MLIR import, baseline) on a count outside the series, then clear the cache
    warm = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_tokens": 48}]))
    acc = kb.accuracy(warm, mod.run, warm.cases[0])
    snr0 = acc["out"]["snr_db"] if "out" in acc else min(v.get("snr_db", 0) for v in acc.values())
    mod._build.cache_clear(); gc.collect()

    first, repeat, entries, rss = {}, {}, [], [rss_mb()]
    with kb.card():
        for m in COUNTS:
            case = by_m[m]
            call = task.kernel_call(case); torch.cuda.synchronize()
            t0 = time.perf_counter(); mod.run(**call); torch.cuda.synchronize()
            first[m] = time.perf_counter() - t0
            reps = []
            for _ in range(5):
                t0 = time.perf_counter(); mod.run(**call); torch.cuda.synchronize()
                reps.append(time.perf_counter() - t0)
            repeat[m] = statistics.median(reps)
            gc.collect()
            entries.append(mod._build.cache_info().currsize)
            rss.append(rss_mb())
        # bounded: clear the whole cache past CAP entries, the way MX4's _bound_caches does
        mod._build.cache_clear(); gc.collect()
        rss_b = [rss_mb()]
        for m in COUNTS2:
            mod.run(**task.kernel_call(by_m[m])); torch.cuda.synchronize()
            if mod._build.cache_info().currsize > CAP:
                mod._build.cache_clear()
            gc.collect()
            rss_b.append(rss_mb())
    disk = sum(1 for _ in __import__("pathlib").Path(os.environ["FLYDSL_RUNTIME_CACHE_DIR"]).rglob("*.pkl"))
    accs = {m: kb.accuracy(task, mod.run, by_m[m]) for m in (COUNTS[0], COUNTS[-1])}

    series = {"n_tokens": f"{COUNTS[0]}..{COUNTS[-1]} ({len(COUNTS)} distinct)"}
    points.append(kb.value({**OP, **series}, [float(entries[-1])], what="compile-cache entries after the distinct counts",
                           claimed=float(len(COUNTS)), unit="count", line=83, original=False))
    points.append(kb.value({**OP, **series}, [float(disk)], what="FlyDSL disk-cache artifacts written",
                           unit="count", line=83))
    points.append(kb.value({**OP, **series}, list(first.values()), what="host seconds of the first call of a new count (compile)",
                           unit="s", line=83))
    points.append(kb.value({**OP, **series}, list(repeat.values()), what="host seconds of a repeat call of a cached count",
                           unit="s", line=83))
    growth = [b - a for a, b in zip(rss, rss[1:])]
    points.append(kb.value({**OP, **series}, growth, what="host RSS growth per new count (MB)", unit="MB", line=83))

    series2 = {"n_tokens": f"{COUNTS2[0]}..{COUNTS2[-1]} ({len(COUNTS2)} distinct, cache cleared past {CAP})"}
    points.append(kb.value({**OP, **series2}, [b - a for a, b in zip(rss_b, rss_b[1:])],
                           what="host RSS growth per new count (MB), bounded cache", unit="MB", line=83))

    # line 74: how many tile bodies the token count actually selects (the regime a key would need) over 1..65536
    bodies = {}
    for m in range(1, 65537):
        bodies.setdefault(tuple(sorted(mod._config(m).items())), m)
    points.append(kb.value({**OP, "n_tokens": "1..65536"}, [float(len(bodies))],
                           what="distinct tile configurations _config(M) selects (regimes)", unit="count", line=74,
                           regime_starts=sorted(bodies.values())))

    # line 65: a fresh per-step activation reuses the freed one's id and data_ptr; _version starts at 0 each time
    same_id = same_ptr = same_triple = dead_ref = 0
    steps = 200
    x = torch.randn(96, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(steps):
        key, ref = (id(x), x.data_ptr(), x._version), weakref.ref(x)
        del x
        x = torch.randn(96, 4096, device="cuda", dtype=torch.bfloat16)   # next step's activations, new values
        same_id += id(x) == key[0]; same_ptr += x.data_ptr() == key[1]
        same_triple += (id(x), x.data_ptr(), x._version) == key
        dead_ref += ref() is None
    act = {"op": "fused_moe", "n_tokens": 96, "model_dim": 4096, "tensor": "per-step activation"}
    points.append(kb.value(act, [same_id / steps], what="fraction of steps whose new activation has the freed one's id()",
                           unit="fraction", line=65))
    points.append(kb.value(act, [same_ptr / steps], what="fraction of steps with the freed one's data_ptr", unit="fraction", line=65))
    points.append(kb.value(act, [same_triple / steps], what="fraction of steps where (id, data_ptr, _version) all match the freed one",
                           unit="fraction", line=65))
    points.append(kb.value(act, [dead_ref / steps], what="fraction of steps where a weakref to the old one is dead", unit="fraction", line=65))

    # the control: the delivered kernel under two labels, AKLR's GPU ruler
    case = by_m[96]
    t = kb.time_kernels(task, case, {"moe": mod.run, "moe again": mod.run})
    points.append(kb.point({**OP, "n_tokens": 96}, t["moe"], t["moe again"], labels=("delivered fused_moe", "same, second label"),
                           control=True, line=83))

    finding = (f"{len(COUNTS)} distinct token counts gave {entries[-1]} compile-cache entries and {disk} disk artifacts; "
               f"first call of a new count {statistics.median(first.values()):.2f} s median against "
               f"{1e3 * statistics.median(repeat.values()):.2f} ms cached; RSS +{rss[-1] - rss[0]:.0f} MB over the series, +{rss_b[-1] - rss_b[0]:.0f} MB over {len(COUNTS2)} more counts with the cache cleared past {CAP}; "
               f"_config selects {len(bodies)} bodies over 1..65536; activation id reused {same_id}/{steps}, "
               f"(id,ptr,_version) {same_triple}/{steps}, weakref dead {dead_ref}/{steps}; "
               f"SNR warm {snr0:.1f} dB, series {[{k: round(v.get('snr_db', 0), 1) for k, v in a.items()} for a in accs.values()]}")
    return {"points": points, "finding": finding, "entries": entries, "rss_mb": rss, "rss_bounded_mb": rss_b,
            "first_s": first, "repeat_s": repeat}
