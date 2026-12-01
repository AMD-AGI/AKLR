"""flydsl/gemm.md line 541 (attribution §9 Readings you cannot trust), evidence E7:
"- Do not time with `FLYDSL_DUMP_IR=1`. *(field, E7)* On an attention kernel, a dumped run read +15%; three normal
runs read ±0.2%. That run was also a single repetition, which the card warns about on its own"

E7's kernel (GLM-5.2 sparse-MLA decode producer) is not on this machine. The relation is general: does a kernel
compiled with FLYDSL_DUMP_IR=1 read slower than the same source compiled without it? Two copies of one delivered
kernel are loaded as separate packages (separate JitFunctions, separate caches); the "dump" copy makes its first
call (its compile) with FLYDSL_DUMP_IR=1 set and FLYDSL_DUMP_DIR pointed at a temporary folder, the variable is then
removed, and the "normal" copy compiles without it. Both are timed on the same tensors in the same rounds.
Places: a FlyDSL bf16 GEMM (n=1024, k=7168) at m=1 (GEMV), 8, 128 (split-K-free skinny kernel), a FlyDSL bf16 GEMM n=1280, k=7168 at m=8192 (compute-bound) and a FlyDSL
sparse-MLA decode kernel (the attention kind E7 names) at batch 1 and 64.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__48_attribution_9_readings_you_cannot_trust", "page": "flydsl/gemm.md",
        "statements": [541]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
GEMM_BIG = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
MLA = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_lse_sparse_lens_extra_extra_idx_"
       "extra_lens_sinks_kv_cache_float8_e4m3fn_extra_kv_cache_float8_e4m3fn_padded_pages_query_length1_n_heads64_"
       "page_size256_n_indices128_extra_page_size2_n_extra_indices8256/09f5a6dd679e5878.json")


def _call(task, case):
    """The kernel's call; the sparse-MLA schema leaves sm_scale None (the baseline's default) and the kernel needs a
    number, so both copies get FlashMLA's default 1/sqrt(512) (the same call for both arms)."""
    call = task.kernel_call(case)
    if "sm_scale" in call and call["sm_scale"] is None:
        call["sm_scale"] = 512 ** -0.5
    return call


def _copies(task, template, case, call):
    """(dump copy, normal copy, number of files the dump wrote). The dump copy compiles first, so neither copy
    can have been handed the other's binary by an in-process cache."""
    dump_dir = tempfile.mkdtemp(prefix="kb_dumpir_")
    dumped = kb.load_dir(kb.unpack_impl(template))
    os.environ["FLYDSL_DUMP_IR"] = "1"
    os.environ["FLYDSL_DUMP_DIR"] = dump_dir
    try:
        dumped.run(**call)
    finally:
        os.environ.pop("FLYDSL_DUMP_IR", None)
        os.environ.pop("FLYDSL_DUMP_DIR", None)
    normal = kb.load_dir(kb.unpack_impl(template))
    normal.run(**call)
    files = sum(1 for p in Path(dump_dir).rglob("*") if p.is_file())
    return dumped, normal, files


def _measure(points, notes, template, axes, workloads, op, control_case=None):
    task = kb.Task(kb.schema_text(template, axes=axes, workloads=workloads))
    for case in task.cases:
        import torch
        call = _call(task, case)
        dumped, normal, files = _copies(task, template, case, call)
        if op == "gemm":
            acc = {label: kb.accuracy(task, k.run, case) for label, k in (("dump", dumped), ("normal", normal))}
            check = f"accuracy against baseline dump={acc['dump']} normal={acc['normal']}"
        else:
            outs = []
            for k in (dumped, normal):
                c = _call(task, case)
                k.run(**c)
                outs.append(c["output"].clone())
            check = f"dump output == normal output bitwise: {bool(torch.equal(outs[0], outs[1]))}"
        assert files > 0, "the dump copy wrote no IR: it was not compiled under FLYDSL_DUMP_IR=1"
        notes.append(f"{op} {case}: dump files={files}, {check}")
        place = {"op": op, **axes, **kb._case_axes(case)}
        arms = {"compiled under FLYDSL_DUMP_IR=1": dumped.run, "compiled normally": normal.run}
        if case == control_case:
            arms["compiled normally (2nd label)"] = normal.run
        times = kb.time_arms(task, {label: (lambda r=r: r(**call)) for label, r in arms.items()})
        times = {label: kb._at_case(v, case) for label, v in times.items()}
        points.append(kb.point(place, times["compiled under FLYDSL_DUMP_IR=1"], times["compiled normally"],
                               labels=("compiled under FLYDSL_DUMP_IR=1", "compiled normally"), claim="b",
                               original=False, line=541))
        if case == control_case:
            points.append(kb.point(place, times["compiled normally"], times["compiled normally (2nd label)"],
                                   labels=("compiled normally", "compiled normally (2nd label)"), control=True,
                                   line=541))
        # how far one single reading strays from the median of 16: what a single repetition can show on its own
        normal_t = sorted(times["compiled normally"])
        med = normal_t[len(normal_t) // 2]
        points.append(kb.value(place, [max(abs(t / med - 1) for t in normal_t) * 100],
                               what="largest deviation of one reading from the 16-round median, normal copy",
                               unit="%", line=541))


def run():
    points, notes = [], []
    _measure(points, notes, GEMM, {"n": 1024, "k": 7168}, [{"m": 1}, {"m": 8}, {"m": 128}], "gemm",
             control_case="m=8")
    _measure(points, notes, GEMM_BIG, {"n": 1280, "k": 7168}, [{"m": 8192}], "gemm")
    _measure(points, notes, MLA, {}, [{"batch": 1, "n_pages": 11167, "n_extra_pages": 111670},
                                      {"batch": 64, "n_pages": 11167, "n_extra_pages": 111670}], "mla_sparse_decode")
    for n in notes:
        print(n)
    return {"points": points, "finding": "A kernel compiled under FLYDSL_DUMP_IR=1 against the same source compiled "
                                         "normally, same tensors, graph ruler; see the points. " + " | ".join(notes)}
