"""pitfalls/state_kept_across_calls.md, section "Root cause", line 54 (evidence E5):

"3. Work that depends on the state's history, timed on state replayed in place. The op's state is an input the
kernel updates in place (delta_state, conv_state), and the GDN decode kernel stores only the 64 B segments of it
whose bits changed (code: ../cases/gdn_step_gluon.md §8). Replayed on one call's tensors, each call starts from the
state the last one left; the one-token recurrence settles toward a fixed point, fewer segments change and the kernel
stores less: from 100% of the delta_state segments at calls 1-4 to 52% at call 64 and 20% after 400, and no
conv_state stores from call 4 (field, E5). A serving step brings new tokens, so its state changes on every call.
The kernel itself keeps nothing."

What this check measures, on the delivered Qwen3.5 GDN decode kernels (gdn_decode, Gluon in Triton):
1. Share of the live slots' 64 B segments of delta_state / conv_state whose bits one call changes (= what the
   masked store of the kernel writes), replayed in place from the initial draw, at calls 1..500 (n_tokens 64).
2. AKLR's ruler (CUDA graph, 1 GiB flush before each call) on: kernel with the state replayed in place, against the
   same kernel with delta_state and conv_state copied back from their initial draw before every call. The copy
   is issued inside the cache flush that precedes each timed call (aklr.core.utils.testing.flush_l2_cache wrapped
   in this process), so it sits outside the call's profiler scope and the 1 GiB flush after it evicts the copied
   state: both arms read the state from HBM. The same for the baseline (sglang's GDN decode) at the original place.
   Places: the masked-store kernels at n_tokens 8, 16, 32, 64, 96, 120, 128 (11 of the 12 delivered gdn_decode
   kernels mask their state store on changed bits) and the one full-store kernel (n_tokens 256) as the negative
   control of the mechanism. A protocol control at 64 and 256: the kernel in place, with a copy of the same bytes
   between two scratch buffers issued in the flush (the refresh's cost and cache effect without its values).
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__state_kept_across_calls__01_root_cause", "page": "pitfalls/state_kept_across_calls.md",
        "statements": [54]}

D = "/exp/aklr/aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode_n_v_heads16_key_dim128_value_dim128_conv_dim3072/"
PLACES = [  # (kernel json, n_tokens, n_slots, store)
    ("caa6bfbe5226d564.json", 64, 127, "masked"),
    ("efa0df00c780a4a6.json", 16, 31, "masked"),
    ("160456b3a455b4dd.json", 32, 63, "masked"),
    ("96a9673ae2e645b6.json", 96, 191, "masked"),
    ("e36cb5e782086e77.json", 120, 239, "masked"),
    ("a18b5dac1bfc64a1.json", 8, 15, "masked"),
    ("01bbeb5c39019086.json", 128, 255, "masked"),
    ("996d6b34c60d0c48.json", 256, 511, "full"),  # the one delivered kernel whose state store is not masked
]
SHARE_AT = {8, 64, 128, 256}
LINE = 54
_ACTIVE = [None]  # the refresh the next flush issues (set by the arm being read), None for in place


def _install_refresh_hook():
    import aklr.core.utils.testing as testing
    if getattr(testing.flush_l2_cache, "_kb_refresh", False):
        return
    original = testing.flush_l2_cache

    def flush_with_refresh():
        if _ACTIVE[0] is not None:
            _ACTIVE[0]()
        original()
    flush_with_refresh._kb_refresh = True
    testing.flush_l2_cache = flush_with_refresh


def _segment_shares(task, kernel, case, calls):
    import torch
    call = task.kernel_call(case)
    live = call["cache_indices"][call["cache_indices"] >= 0].long()
    ds, cs = call["delta_state"], call["conv_state"]
    out = {}
    with kb.card():
        for i in range(1, max(calls) + 1):
            d0 = ds[live].view(torch.int32).reshape(len(live), -1, 16).clone()
            c0 = cs[live].reshape(len(live), -1).view(torch.int32).reshape(len(live), -1, 16).clone()
            kernel.run(**call)
            torch.cuda.synchronize()
            if i in calls:
                d1 = ds[live].view(torch.int32).reshape(len(live), -1, 16)
                c1 = cs[live].reshape(len(live), -1).view(torch.int32).reshape(len(live), -1, 16)
                out[i] = ((d0 != d1).any(-1).float().mean().item(), (c0 != c1).any(-1).float().mean().item())
    return out


def _refresher(call):
    import torch
    snaps = {k: call[k].clone() for k in ("delta_state", "conv_state")}

    def refresh():
        for k, v in snaps.items():
            call[k].copy_(v)
    return refresh


def run():
    import torch
    _install_refresh_hook()
    points, notes = [], []
    for name, n_tokens, n_slots, store in PLACES:
        template = D + name
        task = kb.Task(kb.schema_text(template, workloads=[{"n_tokens": n_tokens, "n_slots": n_slots}]))
        kernel = kb.load_impl(template)
        case = task.cases[0]
        ax = kb._case_axes(case)
        assert int(ax["n_tokens"]) == n_tokens and int(ax["n_slots"]) == n_slots, case
        acc = kb.accuracy(task, kernel.run, case)
        notes.append(f"{case} accuracy {acc}")
        place = {"op": "gdn_decode", "n_tokens": n_tokens, "n_slots": n_slots, "state_store": store}
        original = n_tokens == 64

        if n_tokens in SHARE_AT:
            calls = [1, 2, 3, 4, 5, 16, 64, 200, 400, 500]
            claimed = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 16: 0.83, 64: 0.52, 200: 0.31, 400: 0.20, 500: 0.20}
            shares = _segment_shares(task, kernel, case, calls)
            for i, (d, c) in shares.items():
                points.append(kb.value({**place, "call": i}, [d], what="share of live delta_state 64B segments changed",
                                       claimed=claimed.get(i) if original else None, unit="share", original=original, line=LINE))
                points.append(kb.value({**place, "call": i}, [c], what="share of live conv_state 64B segments changed",
                                       claimed=(1.0 if i < 4 else None) if original else None, unit="share", original=original, line=LINE))

        k_in, k_fresh = task.kernel_call(case), task.kernel_call(case)
        r_k = _refresher(k_fresh)
        arms = {
            "kernel, state in place": lambda: (_ACTIVE.__setitem__(0, None), kernel.run(**k_in)),
            "kernel, state refreshed before each call": lambda: (_ACTIVE.__setitem__(0, r_k), kernel.run(**k_fresh)),
        }
        if n_tokens in (64, 256):
            k_dum = task.kernel_call(case)
            scratch = {k: (k_dum[k].clone(), k_dum[k].clone()) for k in ("delta_state", "conv_state")}
            dummy = lambda: [dst.copy_(src) for src, dst in scratch.values()]
            arms["kernel, state in place, same-size copy in the flush"] = (
                lambda: (_ACTIVE.__setitem__(0, dummy), kernel.run(**k_dum)))
        if original:
            k_ctl = task.kernel_call(case)
            arms["kernel, state in place (control copy)"] = lambda: (_ACTIVE.__setitem__(0, None), kernel.run(**k_ctl))
            base = task.contract.baseline.baseline
            b_in, b_fresh = task.api_call(case), task.api_call(case)
            r_b = _refresher(b_fresh)
            arms["baseline, state in place"] = lambda: (_ACTIVE.__setitem__(0, None), base(**b_in))
            arms["baseline, state refreshed before each call"] = lambda: (_ACTIVE.__setitem__(0, r_b), base(**b_fresh))
        times = {k: kb._at_case(v, case) for k, v in kb.time_arms(task, arms, rounds=16).items()}
        _ACTIVE[0] = None
        points.append(kb.point(place, times["kernel, state in place"], times["kernel, state refreshed before each call"],
                               labels=("kernel, state in place", "kernel, state refreshed before each call"),
                               claim=("a" if store == "masked" else "tie"), original=original, line=LINE))
        if n_tokens in (64, 256):
            points.append(kb.point(place, times["kernel, state in place"],
                                   times["kernel, state in place, same-size copy in the flush"],
                                   labels=("kernel, state in place", "kernel, state in place, same-size copy in the flush"),
                                   claim="tie", original=original, line=LINE, protocol_control=True))
        if original:
            points.append(kb.point(place, times["kernel, state in place"], times["kernel, state in place (control copy)"],
                                   labels=("kernel, state in place", "kernel, state in place (control copy)"),
                                   control=True, line=LINE))
            points.append(kb.point(place, times["baseline, state in place"],
                                   times["baseline, state refreshed before each call"],
                                   labels=("baseline, state in place", "baseline, state refreshed before each call"),
                                   claim="tie", original=True, line=LINE))
            for arm in ("kernel, state in place", "kernel, state refreshed before each call"):
                base_arm = arm.replace("kernel", "baseline")
                points.append(kb.point({**place, "versus": "baseline, same state protocol"}, times[arm], times[base_arm],
                                       labels=(arm, base_arm), claim="a", original=True, line=LINE))
        del task, kernel
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "masked-store GDN decode: segment share changed per in-place call and in-place vs refreshed time"}
