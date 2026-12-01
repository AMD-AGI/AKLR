"""gemm/wait_free_fold.md line 221 (§ How to confirm it took effect), citing E8:
"The final ISA has no loop around the flag or plane loads, and no `s_sleep`. A compare-and-swap loop that retries
only because the value it expected was out of date (a stale word on the first try, or another split's swap in
between) is not a wait: it never depends on a split that has not run. The per-element tagged slots show
`buffer_store_dwordx4 sc0 sc1`, then `s_waitcnt vmcnt(0)`, then one `buffer_load_dwordx4 sc0 sc1` per split (E8)."

A reading of the compiled code, not a timing: each delivered wait-free fold kernel is compiled at a split-K m with
FLYDSL_DEBUG_DUMP_ASM=1 (in a subprocess, cache off) and its final ISA is read. Per kernel, kb.value counts:
s_sleep; loops (a branch back to an earlier label) whose body holds a scoped (sc1) load; loops whose body holds an
atomic (the compare-and-swap retry); buffer_wbl2 / buffer_inv; scoped stores; scoped loads, and whether a
`s_waitcnt vmcnt(0)` sits between the last scoped store and the first scoped load. As a positive control, the
same reader on p1A built with FOLD 4 (its folder re-reads partner slots with s_sleep until tagged) must find a
loop around scoped loads and s_sleep; that variant also runs in check_1's stress test.
"""
import glob
import os
import re
import subprocess
import sys
import tempfile
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__05_how_to_confirm_it_took_effect", "page": "gemm/wait_free_fold.md",
        "statements": [221]}

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = [
    ("gemm_n384_k7168/f6d4b839f507a44f.json", 384, 7168, 256, "launch-tagged per-element slots", 4),
    ("gemm_n2048_k7168/2a721151661b6ac1.json", 2048, 7168, 64, "launch-tagged per-(tile, wave) slots", 4),
    ("gemm_n6144_k16384/83ba6c53658c6b24.json", 6144, 16384, 256, "counter, compare-and-swap retry", None),
    ("gemm_n6144_k16384/bcdd859c59f09017.json", 6144, 16384, 128, "counter, last arriver folds", None),
    ("gemm_n256_k6144/e144986609f2bd34.json", 256, 6144, 512, "two-split exchange arrival", 2),
    ("gemm_n64_k4096/1ceb094e60e8e93a.json", 64, 4096, 4096, "reset-then-add launch-tagged counter", 4),
]
EXTRA = [  # the A/B kernels of /shared/ab_kernels, copied beside this check (N 896, K 7168)
    ("p1A", 896, 7168, 64, "p1A: tagged slots, splits of a tile on one XCD", 8),
    ("p1A", 896, 7168, 128, "p1A: counter, one folder", 8),
    ("p1B", 896, 7168, 64, "p1B: every split reads its partners' 32-bit tags", None),
]
# the reader's positive control: p1A with FOLD 4 at m 128, whose folder re-reads its partners' slots in a loop
# with s_sleep 1 (bounded at 2^20 tries) until their tags show, after the counter says all have arrived
CONTROL = ("p1A_fold4", 896, 7168, 128, "p1A FOLD 4: counter, then re-read partner slots with s_sleep", 8)

LOAD = re.compile(r"\b(buffer_load|global_load|flat_load|s_load|s_buffer_load|buffer_atomic|global_atomic|flat_atomic)")


def dump(path, n, k, m):
    d = tempfile.mkdtemp(prefix="isa_")
    env = {**os.environ, "KBCHECK_NO_TRACER": "1", "FLYDSL_DEBUG_DUMP_ASM": "1", "FLYDSL_DUMP_DIR": d,
           "FLYDSL_RUNTIME_ENABLE_CACHE": "0"}
    p = subprocess.run([sys.executable, os.path.join(HERE, "isa_dump.py"), path, str(n), str(k), str(m)],
                       env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return {f: open(f).read().splitlines() for f in glob.glob(d + "/**/*.s", recursive=True)}


def analyse(lines):
    code = [l.split(";")[0].rstrip() for l in lines]
    labels = {l[:-1]: i for i, l in enumerate(code) if re.match(r"^\.?[\w.$]+:$", l)}
    loops = []
    for i, l in enumerate(code):
        mm = re.match(r"\s+s_(cbranch_\w+|branch)\s+(\S+)", l)
        if mm and mm.group(2) in labels and labels[mm.group(2)] < i:
            loops.append(code[labels[mm.group(2)]:i + 1])
    scoped_loop = [b for b in loops if any(LOAD.search(x) and "sc1" in x and "atomic" not in x for x in b)]
    plain_flag_loop = [b for b in loops if any(LOAD.search(x) and "atomic" not in x and ("sc1" in x or "glc" in x)
                                               for x in b) and not any("_load_dword" in x and " nt" in x for x in b)]
    atomic_loop = [b for b in loops if any("atomic" in x for x in b)]
    st = [i for i, x in enumerate(code) if re.search(r"(buffer|global)_store\w*.*\bsc0 sc1\b", x)]
    ld = [i for i, x in enumerate(code) if re.search(r"(buffer|global)_load\w*.*\bsc0 sc1\b", x)]
    wait_between = bool(st and ld) and any("s_waitcnt" in code[j] and "vmcnt(0)" in code[j]
                                            for j in range(max(st), max(ld)) if j < len(code))
    first_ld_after = [i for i in ld if st and i > max(st)]
    wait_before_first = bool(first_ld_after) and any(
        "s_waitcnt" in code[j] and "vmcnt(0)" in code[j] for j in range(max(st), first_ld_after[0]))
    return {
        "s_sleep": sum("s_sleep" in x for x in code),
        "loops": len(loops),
        "loops_with_scoped_load": len(scoped_loop),
        "loops_with_atomic": len(atomic_loop),
        "cache_maintenance": sum(("buffer_wbl2" in x or "buffer_inv" in x) for x in code),
        "scoped_stores": len(st), "scoped_loads": len(ld),
        "scoped_dwordx4_stores": sum("dwordx4" in code[i] for i in st),
        "scoped_dwordx4_loads": sum("dwordx4" in code[i] for i in ld),
        "vmcnt0_between_last_store_and_first_later_load": int(wait_before_first),
        "atomics": sum("atomic" in x for x in code),
        "sc1_stores": sum(bool(re.search(r"(buffer|global)_store\w*.*\bsc1\b", x)) for x in code),
        "sc1_loads": sum(bool(re.search(r"(buffer|global)_load\w*.*\bsc1\b", x)) for x in code),
        "spin_like_loops": len(plain_flag_loop),
    }


def run():
    points, log = [], []
    for rel, n, k, m, form, split in KERNELS + EXTRA + [CONTROL]:
        path = IMPLS + rel if rel.endswith(".json") else os.path.join(HERE, rel)
        files = dump(path, n, k, m)
        for f, lines in sorted(files.items()):
            r = analyse(lines)
            kname = os.path.basename(os.path.dirname(f))
            place = {"op": "gemm", "n": n, "k": k, "m": m, "fold": form, "isa_kernel": kname,
                     "kernel": rel}
            log.append(f"{rel} m={m} {kname}: {r}")
            control = rel == CONTROL[0]
            for what, claimed in (("s_sleep", None), ("loops_with_scoped_load", None), ("cache_maintenance", None),
                                  ("loops_with_atomic", None), ("vmcnt0_between_last_store_and_first_later_load", 1),
                                  ("scoped_dwordx4_stores", None), ("scoped_dwordx4_loads", None), ("loops", None),
                                  ("sc1_stores", None), ("sc1_loads", None), ("atomics", None)):
                points.append(kb.value(place, [r[what]], what=what + (" (the statement: 0)" if what in (
                    "s_sleep", "loops_with_scoped_load", "cache_maintenance") else ""), claimed=claimed, unit="count", line=221,
                                       control=control, original=(form == "launch-tagged per-element slots"),
                                       split=split))
    print("\n".join(log))
    return {"points": points, "log": log,
            "finding": "ISA of six delivered wait-free folds read for s_sleep, loops around scoped loads, "
                       "store / vmcnt(0) / load order; p1A FOLD 4 (bounded re-read loop with s_sleep) as the reader's positive control"}


if __name__ == "__main__":
    run()
