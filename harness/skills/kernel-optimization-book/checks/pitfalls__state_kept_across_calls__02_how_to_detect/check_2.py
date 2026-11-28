"""pitfalls/state_kept_across_calls.md, section "How to detect", line 77 (no evidence cited; the page's E5 / the
GDN case's E20 is the measurement behind it):

"Time an op that updates its state in place with the state refreshed. Copy the state back from its initial draw
before every timed call, outside the window, and compare with in-place replay: a kernel that reads faster in place
while the baseline does not has work that depends on the state's history (form 3). Count what one call stores,
from the initial state and after many in-place calls."

Kernels (delivered, Qwen3.5 GDN decode, Gluon in the triton plugin):
  160456b3a455b4dd (n_tokens 32, n_slots 63) and 4f52a10b3298920b (n_tokens 192, n_slots 383): stores only the
  64 B / 16 B state segments whose bits changed (_store_changed_state);
  01bbeb5c39019086 (n_tokens 128): no changed-segment mask, the negative control of the method.
Arms on AKLR's graph timer (1 GiB flush before each call):
  in place      : the call replayed on its own tensors (the state evolves over the timer's hundreds of calls)
  refreshed     : delta_state and conv_state copied back from their initial draw, then the call; the timer sums
                  every kernel of a call, so the copy cannot be left outside the window: an arm of the copies alone
                  is read in the same round and subtracted per round (refreshed = (copy + call) - copy). The copy
                  leaves the state in cache, which favours the refreshed arm, i.e. works against the claim.
Same for the op's baseline (sglang's GDN decode) on tensors of its own.
Store count: share of 64 B delta_state segments of the live slots whose bits one kernel call changed, at call 1
from the initial draw and at call 400 of in-place replay.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__state_kept_across_calls__02_how_to_detect",
        "page": "pitfalls/state_kept_across_calls.md", "statements": [77]}

ROOT = "/exp/aklr/aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode_n_v_heads16_key_dim128_value_dim128_conv_dim3072/"
KERNELS = [("160456b3a455b4dd", "changed-segment store", True),
           ("4f52a10b3298920b", "changed-segment store", True),
           ("01bbeb5c39019086", "full state store", False)]
STATE = ("delta_state", "conv_state")


def changed_share(before, after, live):
    import torch
    seg = 16  # fp32 words per 64 B
    b = before[live].reshape(-1, seg).view(torch.int32)
    a = after[live].reshape(-1, seg).view(torch.int32)
    return float((a != b).any(dim=1).float().mean())


def run():
    import torch
    points, notes = [], []
    for ident, kind, masked in KERNELS:
        path = ROOT + ident + ".json"
        task = kb.Task.of_file(path)
        kernel = kb.load_impl(path)
        case = task.cases[0]
        ax = {k: int(v) for k, v in kb._case_axes(case).items()}
        acc = kb.accuracy(task, kernel.run, case)
        notes.append(f"{ident} {case} accuracy {acc}")
        call = task.kernel_call(case)
        init = {n: call[n].clone() for n in STATE}
        api, base = task.api_call(case), task.contract.baseline.baseline
        api_init = {n: api[n].clone() for n in STATE}

        # store count, not timed
        live = call["cache_indices"][call["cache_indices"] >= 0].long()
        shares = {}
        for i in range(1, 401):
            before = call["delta_state"].clone()
            kernel.run(**call)
            if i in (1, 4, 64, 400):
                torch.cuda.synchronize()
                shares[i] = changed_share(before, call["delta_state"], live)
        for n in STATE:
            call[n].copy_(init[n])
        torch.cuda.synchronize()

        def copy_k():
            for n in STATE:
                call[n].copy_(init[n])

        def copy_b():
            for n in STATE:
                api[n].copy_(api_init[n])

        arms = {
            "kernel in place": lambda: kernel.run(**call),
            "kernel in place (again)": lambda: kernel.run(**call),
            "kernel copy+call": lambda: (copy_k(), kernel.run(**call)),
            "copy only": copy_k,
            "baseline in place": lambda: base(**api),
            "baseline copy+call": lambda: (copy_b(), base(**api)),
            "baseline copy only": copy_b,
        }
        t = kb.time_arms(task, arms, rounds=12)
        rk = kb._at_case([x - c for x, c in zip(t["kernel copy+call"], t["copy only"])], case)
        rb = kb._at_case([x - c for x, c in zip(t["baseline copy+call"], t["baseline copy only"])], case)
        pk = kb._at_case(t["kernel in place"], case)
        pb = kb._at_case(t["baseline in place"], case)
        place = {"op": "gdn_decode", **ax, "kernel": f"{ident} ({kind})"}
        points.append(kb.point(place, pk, rk, labels=(f"{kind} kernel, state replayed in place",
                                                      f"{kind} kernel, state refreshed before each call"),
                               claim="a" if masked else "tie", original=False, line=77))
        points.append(kb.point({**place, "kernel": "sglang baseline"}, pb, rb,
                               labels=("baseline, state replayed in place", "baseline, state refreshed before each call"),
                               claim="tie", original=False, line=77))
        if ident == KERNELS[0][0]:
            points.append(kb.point(place, pk, kb._at_case(t["kernel in place (again)"], case),
                                   labels=(f"{kind} kernel, in place", f"{kind} kernel, in place (again)"),
                                   control=True, line=77))
        for i, s in shares.items():
            points.append(kb.value({**place, "call": i}, [s], what="share of live delta_state 64 B segments one call changed",
                                   unit="fraction", line=77))
        med = lambda v: sorted(v)[len(v) // 2]
        notes.append(f"{ident} {case}: kernel in place {med(pk):.1f}us refreshed {med(rk):.1f}us (copy {med(t['copy only']):.1f}us); "
                     f"baseline in place {med(pb):.1f}us refreshed {med(rb):.1f}us; changed share {shares}")
        del call, api, init, api_init, t, arms
        torch.cuda.empty_cache()
    return {"points": points, "finding": " | ".join(notes)}
