"""flydsl/debug-flydsl-kernel.md, section "What the cache key sees", lines 39, 53, 65 (E1 on line 53):

39: "plain helpers captured by closure wherever they live; **plain helpers read as module globals only if defined in
    the same directory**"
53: "So these changes do **not** invalidate a compiled kernel: methods of a helper class you instantiate inside the
    kernel, plain helpers from another directory read as module globals ..., functions reached through a module
    attribute ..., a `dict` / `list` / object captured by closure ..., and environment variables your own code reads.
    A kernel that stores `cfg["v"]` from a closure `dict` keeps the value it was first compiled with, even in a second
    process sharing the cache directory, while the same kernel reading a closure `float` recompiles; a raw-tensor
    kernel launched at different row counts reuses one cache entry. ... `FLYDSL_EXTRA_SOURCE_DIRS` pointing at the
    helper directory covers only edits to the `.py` files in that directory, not an environment variable your code
    reads (E1)."
65: "A captured `dict` is never in the key: not in one process, not through a second call of the factory, not across
    processes sharing the cache directory. A captured scalar enters the key on the jit object's first call ...:
    changing it afterwards on the same jit object reuses the old binary, while a new jit object or a new process
    recompiles."
E1: [2026-11, gfx950, FlyDSL 0.3.2, N=1] helper in FLYDSL_EXTRA_SOURCE_DIRS returning an env var 1 -> 2: new process
    still 1; FLYDSL_RUNTIME_ENABLE_CACHE=0 or a cleared cache 2; same jit object with ENABLE_CACHE=0 still 1; an edit of
    the helper's source recompiled with the directory set, not without.

What is measured: a probe kernel y = x + V (int32, 2048 elements, probe/kern.py) where V is read at trace time from
one source (closure dict, closure scalar, an environment variable read by our code, a helper from another directory
read as a module global / through a module attribute / as a method of a class instantiated in the kernel). V is
changed 1 -> 2 between two calls (same jit object, a new factory call, or a second process sharing the
FLYDSL_RUNTIME_CACHE_DIR) and the value the kernel stores is read back: 1 means the old binary ran, 2 a new one.
Each scenario runs in fresh subprocesses (probe/probe.py) with a new cache directory, on two launch paths: FlyDSL's
own JitFunction.__call__ ("flydsl"), and AKLR's launch cache (aklr/core/jit/flydsl_cache.py, which kb.load_dir and
FlyDSLBuilder install for modules named _aklr_flydsl_*: "aklr"). `claimed` is what the page predicts. The installed
FlyDSL is 0.5.0, not the page's 0.3.2. One control: a delivered FlyDSL GEMM loaded twice, timed under two labels.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__debug-flydsl-kernel__01_what_the_cache_key_sees", "page": "flydsl/debug-flydsl-kernel.md",
        "statements": [39, 53, 65, 83]}
HERE = Path(__file__).resolve().parent
PROBE = HERE / "probe" / "probe.py"
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

HELPER = "def helper_value():\n    return {v}\n\n\nclass HelperCls:\n    def value(self):\n        return {v}\n"

M = lambda src, v=1: {"op": "make", "source": src, "v": v}
C = {"op": "call"}
S2 = {"op": "set", "v": 2}
E2 = {"op": "env", "v": 2}

# (name, line, change, processes, page's prediction of the last call, extra env, EXTRA_SOURCE_DIRS on)
# a process is (helper version written before it, its steps, its own extra env)
SCENARIOS = [
    ("dict", 65, "mutate cfg['v'] on the same jit object", [(1, [M("dict"), C, S2, C], {})], 1, False),
    ("dict", 65, "second factory call (new jit object)", [(1, [M("dict"), C, M("dict", 2), C], {})], 1, False),
    ("dict", 53, "second process sharing the cache", [(1, [M("dict"), C], {}), (1, [M("dict", 2), C], {})], 1, False),
    ("closure scalar", 65, "rebind on the same jit object", [(1, [M("scalar"), C, S2, C], {})], 1, False),
    ("closure scalar", 65, "second factory call (new jit object)", [(1, [M("scalar"), C, M("scalar", 2), C], {})], 2, False),
    ("closure scalar", 53, "second process sharing the cache", [(1, [M("scalar"), C], {}), (1, [M("scalar", 2), C], {})], 2, False),
    ("env var read by own code", 53, "same jit object, ENABLE_CACHE=0",
     [(1, [M("env_own"), C, E2, C], {"FLYDSL_RUNTIME_ENABLE_CACHE": "0"})], 1, False),
    ("env var read by own code", 53, "second process sharing the cache",
     [(1, [M("env_own"), C], {}), (1, [E2, M("env_own"), C], {})], 1, False),
    ("env var read by own code", 53, "second process, ENABLE_CACHE=0",
     [(1, [M("env_own"), C], {}), (1, [E2, M("env_own"), C], {"FLYDSL_RUNTIME_ENABLE_CACHE": "0"})], 2, False),
    ("env var read by own code", 53, "second process sharing the cache, EXTRA_SOURCE_DIRS on helper dir",
     [(1, [M("env_own"), C], {}), (1, [E2, M("env_own"), C], {})], 1, True),
    ("helper from another dir, module global", 39, "helper file edited, second process",
     [(1, [M("helper_global"), C], {}), (2, [M("helper_global"), C], {})], 1, False),
    ("helper from another dir, module global", 53, "helper file edited, second process, EXTRA_SOURCE_DIRS on helper dir",
     [(1, [M("helper_global"), C], {}), (2, [M("helper_global"), C], {})], 2, True),
    ("helper via module attribute", 53, "helper file edited, second process",
     [(1, [M("helper_attr"), C], {}), (2, [M("helper_attr"), C], {})], 1, False),
    ("method of helper class made in kernel", 53, "helper file edited, second process",
     [(1, [M("helper_class"), C], {}), (2, [M("helper_class"), C], {})], 1, False),
]


def _proc(path, steps, env):
    r = subprocess.run([sys.executable, str(PROBE), json.dumps(steps), path], env=env, capture_output=True,
                       text=True, timeout=300)
    line = [l for l in r.stdout.splitlines() if l.startswith("KBPROBE ")]
    if not line:
        raise RuntimeError(f"probe failed: {r.stdout[-2000:]} {r.stderr[-3000:]}")
    return json.loads(line[-1][8:])


def _scenario(path, procs, extra_dirs):
    tmp = Path(tempfile.mkdtemp(prefix="kbcachekey_"))
    hdir = tmp / "helpers"
    hdir.mkdir()
    base = {k: v for k, v in os.environ.items() if not k.startswith("FLYDSL_")}
    base.update({"FLYDSL_RUNTIME_CACHE_DIR": str(tmp / "cache"), "PYTHONPATH": str(hdir), "KBPROBE_V": "1",
                 "PYTHONDONTWRITEBYTECODE": "1"})
    if extra_dirs:
        base["FLYDSL_EXTRA_SOURCE_DIRS"] = str(hdir)
    reads = []
    for version, steps, env in procs:
        (hdir / "kbprobe_helper.py").write_text(HELPER.format(v=version))
        reads += _proc(path, steps, {**base, **env})
    entries = len(list((tmp / "cache").rglob("*.pkl")))
    if not all(r["uniform"] for r in reads) or reads[0]["value"] != 1:
        raise RuntimeError(f"probe output wrong: {reads}")
    return reads, entries, tmp


def run():
    points, notes = [], []
    for path in ("flydsl", "aklr"):
        for source, line, change, procs, predicted, extra in SCENARIOS:
            reads, entries, _ = _scenario(path, procs, extra)
            got = reads[-1]["value"]
            place = {"op": "flydsl_cache_key", "source": source, "change": change, "launch_path": path,
                     "flydsl": "0.5.0"}
            points.append(kb.value(place, [float(got)], what="value the kernel stored after V changed 1 -> 2 "
                                   "(1 = old binary ran, 2 = recompiled)", claimed=float(predicted), unit="value",
                                   line=line))
            notes.append(f"{path} {source} / {change}: {got} (page {predicted}), {entries} disk entries")
        # raw tensor at two row counts: one disk entry?
        tmp = Path(tempfile.mkdtemp(prefix="kbcachekey_rows_"))
        (tmp / "kbprobe_helper.py").write_text(HELPER.format(v=1))
        env = {k: v for k, v in os.environ.items() if not k.startswith("FLYDSL_")}
        env.update({"FLYDSL_RUNTIME_CACHE_DIR": str(tmp / "cache"), "PYTHONPATH": str(tmp), "KBPROBE_V": "1"})
        _proc(path, [M("scalar"), {"op": "call", "rows": 2048}, {"op": "call", "rows": 8192},
                     {"op": "call", "rows": 65536}], env)
        entries = len(list((tmp / "cache").rglob("*.pkl")))
        points.append(kb.value({"op": "flydsl_cache_key", "source": "raw torch.Tensor rows 2048/8192/65536",
                                "change": "row count", "launch_path": path, "flydsl": "0.5.0"}, [float(entries)],
                               what="disk cache entries after three row counts", claimed=1.0, unit="entries",
                               line=53))
        notes.append(f"{path} raw tensor rows 2048/8192/65536: {entries} disk entries")

    # line 83: two real variants (V = 1 and V = 2, different binaries) can share register counts
    isa = {}
    for v in (1, 2):
        tmp = Path(tempfile.mkdtemp(prefix="kbcachekey_isa_"))
        (tmp / "kbprobe_helper.py").write_text(HELPER.format(v=1))
        env = {k: x for k, x in os.environ.items() if not k.startswith("FLYDSL_")}
        env.update({"FLYDSL_DUMP_IR": "1", "FLYDSL_DUMP_DIR": str(tmp / "dump"), "PYTHONPATH": str(tmp),
                    "KBPROBE_V": "1", "FLYDSL_RUNTIME_CACHE_DIR": str(tmp / "cache")})
        assert _proc("flydsl", [M("scalar", v), C], env)[0]["value"] == v
        text = next((tmp / "dump").rglob("*final_isa.s")).read_text()
        regs = {k: int(line.split(":")[1]) for line in text.splitlines() for k in (".vgpr_count", ".sgpr_count")
                if line.strip().startswith(k + ":")}
        body = "\n".join(l for l in text.splitlines() if l.strip().startswith(("v_", "s_", "buffer_", "global_")))
        isa[v] = (regs, body)
    same_regs = isa[1][0] == isa[2][0]
    differ = isa[1][1] != isa[2][1]
    points.append(kb.value({"op": "flydsl_isa", "variants": "probe V=1 vs V=2 (different binaries)",
                            "flydsl": "0.5.0"}, [float(same_regs and differ)],
                           what="1 if the two binaries' instructions differ while VGPR/SGPR counts are equal",
                           claimed=1.0, unit="flag", line=83))
    notes.append(f"line 83: V=1 vs V=2 ISA differs {differ}, register counts {isa[1][0]} vs {isa[2][0]}")

    # control (and line 83: does one binary under two labels give byte-identical readings on this ruler?)
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    one, two = kb.load_impl(GEMM), kb.load_impl(GEMM)
    case = task.cases[0]
    acc = kb.accuracy(task, one.run, case)
    times = kb.time_kernels(task, case, {"gemm load 1": one.run, "gemm load 2 (same source)": two.run})
    identical = sum(a == b for a, b in zip(times["gemm load 1"], times["gemm load 2 (same source)"]))
    points.append(kb.point({"op": "gemm", "n": 1024, "k": 7168, "m": 1}, times["gemm load 1"],
                           times["gemm load 2 (same source)"], labels=("gemm load 1", "gemm load 2 (same source)"),
                           control=True, line=83))
    notes.append(f"control: same GEMM source loaded twice, {identical}/{len(times['gemm load 1'])} rounds "
                 f"byte-identical; accuracy {acc}")
    return {"points": points, "finding": "; ".join(notes)}
