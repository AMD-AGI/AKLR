"""Shared set-up of this order's checks: the delivered cooperative-merge MLA decode (mla_decode_fwd_cprr, 5 queries x
128 heads, fp8 KV, bounded-wait in-launch merge of up to MERGEKS=8 chunks a row) and its variants in this folder,
each a copy of the delivered decode_large.py with one constant or one line changed (see VARIANTS)."""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/mla_decode_fwd_cprr_query_length5_n_heads128/0f365b7665693aaf.json"
# folder: what differs from the delivered decode_large.py
VARIANTS = {
    "combine": "MERGEKS = 0: the same producer split, partials merged by a second (combine) launch",
    "last_merges_all": "WAIT_TICKS = 0: every waiter abandons at once, the split that completes the mask merges all",
    "last_merges_all15": "WAIT_TICKS = 0 and MERGEKS = 15",
    "merged15": "MERGEKS = 15: in-launch bounded-wait merge allowed up to 15 splits a row",
    "poll_sleep2": "s_sleep 2 in the bounded wait's poll loop",
    "poll_sleep8": "s_sleep 8 in the bounded wait's poll loop",
    "sc1_none": "SC1 = 0: partial/LSE/flag stores and loads without cache-policy bits",
    "sc0_dlc": "SC1 = 5 (SC0|DLC) on the same stores and loads",
    "sc1_sc0": "SC1 = 17 (SC1|SC0, system scope) on the same stores and loads",
    "no_wait": "write_anyway with WAIT_TICKS = 0: a waiter not completed at its first poll merges its slice at once",
    "write_anyway": "MERGEKS = 15 and a waiter whose 2000-tick wait runs out merges its own slice anyway (no abandon)",
}
_task = None


def task():
    global _task
    if _task is None:
        _task = kb.Task.of_file(TEMPLATE)
    return _task


def case_of(batch):
    return next(c for c in task().cases if c.split(",")[0] == f"batch={batch}")


def delivered():
    return kb.load_impl(TEMPLATE).run


def variant(name, split=None):
    """A variant's run; split: {batch: chunks a row} overriding the kernel.py table for this module only."""
    mod = kb.load_dir(HERE / name)
    if split:
        mod.SPLIT.update(split)
    return mod.run


def snr(t, run, case):
    return kb.accuracy(t, run, case)["o"]["snr_db"]


def mismatches(t, run, ref_run, case, trials=4):
    """Elements of o and lse that differ bitwise (NaN counted as differing) between run and ref_run on the same
    inputs, summed over trials, and the largest |difference| of o. Before each trial run is called once on inputs
    with another q_scale, so a partial it reads before its writer stored it holds other values (the caching allocator
    hands the next call the same scratch)."""
    import torch

    total, worst = 0, 0.0
    with kb.card():
        for i in range(trials):
            poison = t.kernel_call(case)
            poison["q_scale"].mul_(3.1 + i)
            run(**poison)
            call = t.kernel_call(case)
            call["q_scale"].mul_(1.0 + 0.37 * i)
            ref = dict(call, o=torch.empty_like(call["o"]), lse=torch.empty_like(call["lse"]))
            run(**call)
            ref_run(**ref)
            torch.cuda.synchronize()
            for name, view in (("o", torch.int16), ("lse", torch.int32)):
                total += int((call[name].view(view) != ref[name].view(view)).sum())
            d = (call["o"].float() - ref["o"].float()).abs()
            worst = max(worst, float(torch.nan_to_num(d, nan=float("inf")).max()))
    return total, worst
