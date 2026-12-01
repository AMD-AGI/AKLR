"""Shared by the checks of this folder: the delivered kernel, the task, and two placements of the same inputs."""
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

KERNEL = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/fp8_paged_mqa_logits_page_size64_n_heads64/db2a94175bd6e1d0.json"
X, Y = "flydsl whole-page kernel (db2a9417)", "aiter deepgemm_fp8_paged_mqa_logits"
FILLERS_GIB = (0, 4)
SNR_DB = 30.0


def axes_of(case):
    return {k: int(float(v)) for k, v in kb._case_axes(case).items()}


def copy_of(task, case):
    """The case's timing inputs once, as (api call, kernel call) on the same tensors."""
    import torch

    from aklr.core.contract import semantics

    request = task.requests[case]
    api = task.api_call(case)
    call = {key: api[key] for key in task.schema.kernel_call_keys if key in api}
    for name in task.contract.allocated_outputs:
        call[name] = torch.empty(task.contract.storage_shape_of(name, request.point),
                                 dtype=semantics.torch_dtypes(request.point.dtypes[name])[0], device=task.device)
    return api, call


def measure(task, kernel, case, *, line, claim="a", original=False, control=False, extra=None):
    """Both arms on the same tensors, at two placements in this process (a copy allocated after a 0 GiB and after
    a 4 GiB filler, both held), all arms in one time_arms call. Returns points and a note."""
    import torch

    ax = axes_of(case)
    place = {"op": "fp8_paged_mqa_logits", "n_heads": 64, "page_size": 64, **ax}
    acc = kb.accuracy(task, kernel.run, case)["logits"]
    if not acc.get("snr_db", 0) >= SNR_DB:
        return [], f"{case}: SNR {acc.get('snr_db')} dB < {SNR_DB}, not timed"
    baseline = task.contract.baseline.baseline
    held, arms = [], {}
    for gib in FILLERS_GIB:
        if gib:
            held.append(torch.empty(gib * 2**30, dtype=torch.uint8, device="cuda"))
        api, call = copy_of(task, case)
        arms[f"X@{gib}"] = lambda call=call: kernel.run(**call)
        arms[f"Y@{gib}"] = lambda api=api: baseline(**api)
        if control and gib == 0:
            arms["X@0 2nd"] = lambda call=call: kernel.run(**call)
    times = kb.time_arms(task, arms)
    t = {k: kb._at_case(v, case) for k, v in times.items()}
    points, notes = [], []
    for gib in FILLERS_GIB:
        pt = kb.point({**place, "inputs": f"both arms on one copy, allocated after a {gib} GiB filler"},
                      t[f"X@{gib}"], t[f"Y@{gib}"], labels=(X, Y), claim=claim, original=original, line=line,
                      snr_db=acc["snr_db"], **(extra or {}))
        points.append(pt)
        notes.append(f"{pt['ratio']:.3f}")
    if control:
        points.append(kb.point({**place, "inputs": "one copy, after a 0 GiB filler"}, t["X@0"], t["X@0 2nd"],
                               labels=(X, f"{X}, 2nd label"), control=True, line=line))
    del held, arms
    torch.cuda.empty_cache()
    return points, f"b{ax['batch']}/p{ax['n_pages']}/mb{ax['max_blocks']}: aiter/flydsl {' & '.join(notes)}"
