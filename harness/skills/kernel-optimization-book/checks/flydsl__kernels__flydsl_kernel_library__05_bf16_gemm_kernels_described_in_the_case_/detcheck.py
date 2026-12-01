"""Shared by check_1.py and check_2.py: is a bf16 GEMM kernel deterministic (the same bytes every call)?

For one kernel and a few m (chosen so every fold form the kernel's table uses is reached), the kernel is called
REPEATS times per m on the same inputs. The m are interleaved (m1, m2, ..., m1, m2, ...), so the per-call
workspaces (`torch.empty`, from the caching allocator) are blocks that a call of another size left behind, and
before every call the allocator's free blocks are poisoned: a tensor of the call's workspace size and of 64 MiB
is filled with random bytes (or 0xFF, or zeros: one pattern per repeat) and freed. Every output is compared
bitwise with the first output of the same m. The card is held (`kb.card`), the background pad may still run:
the kernels do not always have the GPU to themselves, as in a served model.

Per place, two values: the count of output elements that differ from the first call over all repeats (the
statement says 0), and a 48-bit prefix of the sha256 of the first output (the same across the 3 fresh
processes when the inputs are and the kernel is deterministic across processes).
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
IMPLS = kb.AKLR_ROOT / "aklr/plugins/aiter/provider/gemm/impls/flydsl"
REPEATS = 12


def _poison(torch, nbytes, pattern):
    for size in (nbytes, 64 << 20):
        t = torch.empty(max(size, 4) // 4, dtype=torch.int32, device="cuda")
        if pattern == 0:
            t.random_()
        elif pattern == 1:
            t.fill_(-1)
        else:
            t.zero_()
        del t


def _sha(torch, x):
    return hashlib.sha256(x.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()


def _artifacts():
    """Every compiled artifact in this process's FlyDSL cache folder (set by the check), as {path: subfolder}."""
    import glob
    import os

    root = os.environ.get("FLYDSL_RUNTIME_CACHE_DIR")
    return {f: Path(f).parent.name for f in glob.glob(f"{root}/*/*.pkl")} if root else {}


def _repeat(torch, fn, ms_n, first, diffs):
    """REPEATS calls per case, interleaved over the cases, poisoned scratch before each; bitwise diff counts."""
    for r in range(REPEATS):
        for case, call in first.items():
            m, n = ms_n[case]
            _poison(torch, 4 * m * n * 8, r % 3)
            out = fn(case)
            torch.cuda.synchronize()
            same = out.view(torch.int16) == call.view(torch.int16)
            diffs[case].append(float((~same).sum().item()))


def measure(line, n, k, ms, *, impl=None, folder=None, original=True, label="", baseline=True):
    """Points for one kernel. ``impl`` a delivered definition's JSON (under IMPLS), ``folder`` a kernel.py of
    this check's folder (the retired kernels). The task always comes from the shape's current definition.
    With ``baseline``, aiter's baseline is called the same way on the same inputs, for comparison."""
    import torch

    import isa

    template = IMPLS / f"gemm_n{n}_k{k}" / (impl or "")
    if folder:
        template = next(p for p in sorted((IMPLS / f"gemm_n{n}_k{k}").glob("*.json")))
    task = kb.Task(kb.schema_text(template, workloads=[{"m": m} for m in ms]))
    kernel = kb.load_dir(HERE / folder) if folder else kb.load_impl(template)
    before = _artifacts()
    points, notes = [], []
    calls, snr, ms_n = {}, {}, {}
    for case in task.cases:
        acc = kb.accuracy(task, kernel.run, case)
        snr[case] = acc["out"].get("snr_db")
        calls[case] = task.kernel_call(case)
        ms_n[case] = (int(kb._case_axes(case)["m"]), n)
    api = {case: task.api_call(case) for case in task.cases} if baseline else {}
    base_fn = task.contract.baseline.baseline

    def run_kernel(case):
        calls[case]["out"].fill_(float("nan"))
        kernel.run(**calls[case])
        return calls[case]["out"]

    def run_base(case):
        got = base_fn(**api[case])
        return got["out"] if hasattr(got, "keys") else got

    arms = [("delivered", run_kernel)] + ([("aiter baseline", run_base)] if baseline else [])
    results = {}
    with kb.card():
        for arm, fn in arms:
            first = {}
            for case in task.cases:
                first[case] = fn(case).clone()
                torch.cuda.synchronize()
            diffs = {case: [] for case in task.cases}
            _repeat(torch, fn, ms_n, first, diffs)
            results[arm] = (first, diffs)
    new = {f: sub for f, sub in _artifacts().items() if f not in before}
    for arm, (first, diffs) in results.items():
        for case in task.cases:
            m = ms_n[case][0]
            place = {"op": "gemm", "n": n, "k": k, "m": m,
                     "kernel": label if arm == "delivered" else "aiter baseline (as AKLR calls it)"}
            bad = sum(diffs[case])
            points.append(kb.value(place, kb._at_case(diffs[case], case),
                                   what=f"output elements differing from the first call, per repeat ({REPEATS} "
                                        "repeats, scratch poisoned, sizes interleaved)",
                                   claimed=None, unit="elements", original=original and arm == "delivered",
                                   line=line, snr_db=snr[case] if arm == "delivered" else None, expected=0))
            digest = _sha(torch, first[case])
            points.append(kb.value(place, kb._at_case([float(int(digest[:12], 16))], case),
                                   what="sha256 prefix (48 bits) of the first output, as an integer",
                                   claimed=None, unit="hash", original=original and arm == "delivered",
                                   line=line, sha256=digest))
            notes.append(f"{arm} n{n} k{k} m{m}: {int(bad)} differing elements over {REPEATS} calls"
                         + (f", snr {snr[case]:.1f} dB vs baseline" if arm == "delivered" else "")
                         + f", sha {digest[:12]}")
    # the compiled code: artifacts this kernel's calls added (aiter's own launcher is the baseline's)
    try:
        found = {}
        root = Path(next(iter(new))).parent.parent if new else None
        if root is not None:
            import tempfile, shutil
            for f, sub in new.items():
                tmp = Path(tempfile.mkdtemp()) / sub
                tmp.mkdir()
                shutil.copy(f, tmp)
                for name, info in isa.scan(tmp.parent).items():
                    found[(sub, name)] = info
        for (sub, name), info in sorted(found.items()):
            who = "aiter baseline" if sub.startswith("gemm_a16w16") else label
            count = float(sum(info["atomics"].values()))
            place = {"op": "gemm", "n": n, "k": k, "kernel": who, "code_object": name}
            points.append(kb.value(place, [count], what="atomic instructions in the compiled code object "
                                   "(global/buffer/flat/ds atomics, llvm-objdump)", claimed=None, unit="instructions",
                                   line=line, atomics=info["atomics"], instructions=info["instructions"]))
            notes.append(f"ISA {who} {name}: {int(count)} atomic instructions {info['atomics'] or ''} "
                         f"of {info['instructions']}")
    except Exception as error:  # the disassembly is a second witness; its absence does not void the readings
        notes.append(f"ISA scan failed: {error!r}")
    del calls, api
    torch.cuda.empty_cache()
    return points, notes, task, kernel


HOGS = 248          # of 256 CUs: each hog holds a whole CU's LDS (hog.hip)
HOG_MS = 3000.0


def stress(line, n, k, ms, *, impl=None, folder=None, label="", hog_ms=HOG_MS):
    """The same kernel when it does not get the whole GPU: HOGS workgroups that each hold a CU's LDS are queued
    on another stream for hog_ms just before the call, so only 256 - HOGS CUs take the GEMM's workgroups until
    they end (as when another stream's kernel overlaps it in a served model). The output is compared bitwise
    with the same call's output on the idle GPU. Two values per place: elements differing, elements NaN."""
    import time

    import torch

    import hog

    template = IMPLS / f"gemm_n{n}_k{k}" / (impl or "")
    if folder:
        template = next(p for p in sorted((IMPLS / f"gemm_n{n}_k{k}").glob("*.json")))
    task = kb.Task(kb.schema_text(template, workloads=[{"m": m} for m in ms]))
    kernel = kb.load_dir(HERE / folder) if folder else kb.load_impl(template)
    side = torch.cuda.Stream()
    points, notes = [], []
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        with kb.card():
            call = task.kernel_call(case)
            kernel.run(**call)
            torch.cuda.synchronize()
            ref = call["out"].clone()
            call["out"].fill_(0.0)
            torch.cuda.synchronize()
            hog.launch(side, HOGS, hog_ms)
            time.sleep(0.05)  # the hogs are on their CUs before the GEMM is queued
            start = time.time()
            kernel.run(**call)
            torch.cuda.current_stream().synchronize()
            wall = time.time() - start
            torch.cuda.synchronize()
            out = call["out"]
            diff = float((out.view(torch.int16) != ref.view(torch.int16)).sum().item())
            nan = float(torch.isnan(out).sum().item())
            finite = torch.isfinite(out) & torch.isfinite(ref)
            err = (out.float() - ref.float())[finite].abs()
            max_err = float(err.max().item()) if err.numel() else 0.0
            ref_max = float(ref.float().abs().max().item())
        place = {"op": "gemm", "n": n, "k": k, "m": m, "kernel": label,
                 "condition": f"{HOGS} of 256 CUs' LDS held by another stream for {hog_ms / 1000:g} s"}
        points.append(kb.value(place, kb._at_case([diff], case), what="output elements differing from the idle-GPU "
                               "output of the same call", claimed=None, unit="elements", line=line,
                               numel=out.numel(), wall_s=wall, max_abs_err_finite=max_err, max_abs_ref=ref_max))
        points.append(kb.value(place, kb._at_case([nan], case), what="output elements NaN", claimed=None,
                               unit="elements", line=line, numel=out.numel()))
        notes.append(f"n{n} k{k} m{m} under {HOGS} hogs {hog_ms / 1000:g}s: {int(diff)} differ, {int(nan)} NaN of "
                     f"{out.numel()}, largest finite error {max_err:.3g} (|ref| max {ref_max:.3g}), call returned after "
                     f"{wall:.2f}s")
        del call, ref
    torch.cuda.empty_cache()
    return points, notes
