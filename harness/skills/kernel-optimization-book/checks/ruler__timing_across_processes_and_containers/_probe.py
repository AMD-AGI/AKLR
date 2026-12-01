"""What a paired reading of two kernels depends on that a process changes: shared by the checks of this folder.

Each case reads four arms in one time_arms call: kernel X and kernel Y each on two copies of the same timing inputs
(copy 1 allocated first, copy 2 second, the same values: AKLR seeds the draw by the schema's name and workload).
  ruler pairing   X on copy 1 against Y on copy 2   (what kb.time_kernels(..., baseline=True) does: the kernel on
                  kernel_call's tensors, the baseline on api_call's, two allocations)
  shared pairing  X and Y on the same copy
  allocation      the same kernel on copy 2 against copy 1 (no kernel difference at all)
"""
import hashlib
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

AKLR = os.environ.get("KBCHECK_AKLR", "/exp/aklr")
MQA = f"{AKLR}/aklr/plugins/aiter/provider/mla/impls/flydsl/fp8_paged_mqa_logits_page_size64_n_heads64/db2a94175bd6e1d0.json"
GEMM = f"{AKLR}/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MB = 4097
N_PAGES = 111670


def mqa_task(batches):
    return kb.Task(kb.schema_text(MQA, workloads=[
        {"batch": b, "n_pages": N_PAGES, "max_blocks": MB, "max_seq_len": 64 * MB} for b in batches]))


def gemm_task(ms):
    return kb.Task(kb.schema_text(GEMM, workloads=[{"m": m} for m in ms]))


def _digest(t):
    import torch

    return hashlib.sha1(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:12]


def copies(task, case, n=2):
    """``n`` copies of the case's timing inputs, each as (api call, kernel call) sharing their input tensors."""
    import torch

    from aklr.core.contract import semantics

    out = []
    request = task.requests[case]
    for _ in range(n):
        api = task.api_call(case)
        call = {key: api[key] for key in task.schema.kernel_call_keys if key in api}
        for name in task.contract.allocated_outputs:
            call[name] = torch.empty(task.contract.storage_shape_of(name, request.point),
                                     dtype=semantics.torch_dtypes(request.point.dtypes[name])[0], device=task.device)
        out.append((api, call))
    return out


def describe(api):
    """Hashes of the inputs that define a gather (the block table, the pool) and where the pool sits."""
    import torch

    info = {}
    for key, value in api.items():
        if isinstance(value, torch.Tensor) and value.is_cuda and key in ("block_tables", "kv_cache", "a", "b", "x", "w"):
            info[key] = {"sha1": _digest(value), "ptr_hex": hex(value.data_ptr()),
                         "ptr_mod_2mib_kib": (value.data_ptr() % 2**21) / 1024,
                         "mib": value.numel() * value.element_size() / 2**20}
    return info


def read_case(task, case, kernel_run, x_label, y_label="aiter baseline", rounds=16, seed=0, arms_order=None):
    """Four arms: X and Y (the op's baseline) each on two copies of the inputs. Returns readings and descriptions."""
    baseline = task.contract.baseline.baseline
    (api1, call1), (api2, call2) = copies(task, case)
    arms = {
        f"{x_label} @copy1": lambda: kernel_run(**call1),
        f"{y_label} @copy1": lambda: baseline(**api1),
        f"{x_label} @copy2": lambda: kernel_run(**call2),
        f"{y_label} @copy2": lambda: baseline(**api2),
    }
    if arms_order == "reverse":
        arms = dict(reversed(list(arms.items())))
    times = kb.time_arms(task, arms, rounds=rounds, seed=seed)
    return times, {"copy1": describe(api1), "copy2": describe(api2)}


def points_of(place, times, x_label, y_label="aiter baseline", line=1, claim=None, **extra):
    """The comparisons of one read_case: the ruler's pairing, the shared pairing, and the two allocation pairs."""
    X1, Y1, X2, Y2 = (times[f"{x_label} @copy1"], times[f"{y_label} @copy1"],
                      times[f"{x_label} @copy2"], times[f"{y_label} @copy2"])
    return [
        kb.point({**place, "pairing": "ruler: X copy1, Y copy2"}, X1, Y2, labels=(x_label, y_label),
                 claim=claim, line=line, **extra),
        kb.point({**place, "pairing": "shared inputs, copy1"}, X1, Y1, labels=(x_label, y_label),
                 claim=claim, line=line, **extra),
        kb.point({**place, "pairing": "shared inputs, copy2"}, X2, Y2, labels=(x_label, y_label),
                 claim=claim, line=line, **extra),
        kb.point({**place, "pairing": "allocation"}, X1, X2, labels=(f"{x_label} on copy1", f"{x_label} on copy2"),
                 claim="tie", line=line, **extra),
        kb.point({**place, "pairing": "allocation"}, Y1, Y2, labels=(f"{y_label} on copy1", f"{y_label} on copy2"),
                 claim="tie", line=line, **extra),
    ]
