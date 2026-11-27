"""gemm/schedule_and_locality.md section 4 "gfx950 has one memory counter for loads and stores", line 225 (unmarked):

"`s_waitcnt vmcnt(N)` and `s_waitcnt lgkmcnt(N)` assemble for gfx950; `s_waitcnt_vscnt`, `s_wait_loadcnt`,
`s_wait_storecnt` and `s_wait_dscnt` do not (the assembler reports "instruction not supported on this GPU" ...).
Stores in flight count in `vmcnt`, so waiting for a load also waits for every earlier store. Consequences:
- Dripping C stores into the main loop serializes them against the next operand wait."
and line 240's "lgkmcnt 15 is the encoding limit of the 4-bit field".

Part 1 (no GPU): each mnemonic is fed to llvm-mc -mcpu=gfx950; 1 = assembles, 0 = rejected.
Part 2: a HIP probe (probe/probe.cpp), one wave per workgroup, all memory ops inline asm so the waits are exactly the
hand-written ones. Ruler: s_memtime cycles of the timed region inside the wave (median over the launch's waves),
NOT the kbcheck graph ruler: the statement is about how long one wait stalls a wave, which the kernel's end time
hides (a kernel ends only after its stores drain). Arms run in a shuffled order every round, so rounds pair them.
  load after S stores, vmcnt(0)   S global_store_dwordx4, 1 global_load_dword, s_waitcnt vmcnt(0)
  load before S stores, vmcnt(S)  1 load, S stores, s_waitcnt vmcnt(S): waits for the load only (in-order counter)
  S stores, vmcnt(0)              the stores' drain time
  16-step loop, stores dripped    16 x {S/16 stores, load, vmcnt(0), use}
  16-step loop, stores after      16 x {load, vmcnt(0), use}, then the S stores (not waited in the region)
Places: 256 workgroups (1 wave per CU, latency-bound) and 1024 / 2048 (4 / 8 waves per CU, store-bandwidth-bound).
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__schedule_and_locality__04_4_gfx950_has_one_memory_counter_for_load",
        "page": "gemm/schedule_and_locality.md", "statements": [225, 240]}
HERE = Path(__file__).resolve().parent
SRC = HERE / "probe" / "probe.cpp"
ROUNDS = 16
BLOCKS = (256, 1024, 2048)
MNEMONICS = {  # text -> what the page says (1 assembles, 0 rejected)
    "s_waitcnt vmcnt(3)": 1, "s_waitcnt lgkmcnt(3)": 1, "s_waitcnt vmcnt(63)": 1, "s_waitcnt vmcnt(64)": 0,
    "s_waitcnt lgkmcnt(15)": 1, "s_waitcnt lgkmcnt(16)": 0,
    "s_waitcnt_vscnt null, 0": 0, "s_wait_loadcnt 0": 0, "s_wait_storecnt 0": 0, "s_wait_dscnt 0": 0,
}


def llvm_mc():
    for cand in ("/opt/rocm/llvm/bin/llvm-mc", "llvm-mc"):
        try:
            subprocess.run([cand, "--version"], capture_output=True, check=True)
            return cand
        except (OSError, subprocess.CalledProcessError):
            pass
    raise RuntimeError("no llvm-mc")


def run():
    points, notes = [], []
    mc = llvm_mc()
    for text, said in MNEMONICS.items():
        r = subprocess.run([mc, "-arch=amdgcn", "-mcpu=gfx950", "-show-encoding"], input=text, text=True,
                           capture_output=True)
        ok = int(r.returncode == 0 and "error" not in r.stderr)
        line = 240 if "lgkmcnt(1" in text else 225
        notes.append(f"{text}: {'assembles' if ok else r.stderr.strip().splitlines()[0]}")
        points.append(kb.value({"op": "isa", "mcpu": "gfx950", "instruction": text}, [float(ok)],
                               what="1 if llvm-mc assembles it for gfx950, 0 if it rejects it", claimed=float(said) or None,
                               unit="flag", line=line, page_says=said, rejected_as=r.stderr.strip()[:120]))

    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        subprocess.run(["hipcc", "-O3", "--offload-arch=gfx950", str(SRC), "-o", str(exe)], check=True,
                       capture_output=True)
        for blocks in BLOCKS:
            with kb.card(), kb.quiet(timeout=60):
                out = subprocess.run([str(exe), str(ROUNDS), str(blocks)], check=True, capture_output=True,
                                     text=True).stdout
            arms = {}
            for ln in out.splitlines():
                f = ln.split()
                if len(f) == 5:
                    arms.setdefault((int(f[1]), int(f[2]), int(f[3])), []).append(float(f[4]))
            first = {}
            for (i, mode, s) in sorted(arms):
                first.setdefault((mode, s), arms[(i, mode, s)])  # the lowest index; the last (3, 16) is the control
            ctl = [v for (i, mode, s), v in sorted(arms.items()) if (mode, s) == (3, 16)]
            def A(mode, s):
                return first[(mode, s)]
            base = {"op": "vmem_wait_probe", "workgroups": blocks, "waves_per_cu": blocks // 256,
                    "ruler": "s_memtime cycles in the wave, median over waves"}
            points.append(kb.point({**base, "stores": 16}, ctl[0], ctl[1],
                                   labels=("load after 16 stores, vmcnt(0)", "load after 16 stores, vmcnt(0) (again)"),
                                   control=True, line=225))
            for s in (1, 4, 16, 32, 48):
                place = {**base, "stores": s}
                points.append(kb.point(place, A(2, s), A(3, s),
                                       labels=(f"1 load then {s} stores, vmcnt({s}) (waits for the load only)",
                                               f"{s} stores then 1 load, vmcnt(0)"), claim="a", line=225))
                points.append(kb.point(place, A(0, s), A(3, s),
                                       labels=(f"{s} stores, vmcnt(0) (store drain)", f"{s} stores then 1 load, vmcnt(0)"),
                                       claim=None, line=225))  # the wait lasts at least the drain: a or tie
            for s in (16, 64):
                place = {**base, "stores": s, "steps": 16}
                points.append(kb.point(place, A(6, s), A(5, s),
                                       labels=(f"16 x (load, vmcnt(0), use), {s} stores after the loop",
                                               f"16 x ({s // 16} stores, load, vmcnt(0), use): stores dripped in"),
                                       claim="a", line=225))
            notes.append(f"blocks {blocks}: load alone {sorted(A(4, 0))[ROUNDS // 2]:.0f} cyc; " + ", ".join(
                f"S={s}: issue {sorted(A(1, s))[ROUNDS // 2]:.0f} drain {sorted(A(0, s))[ROUNDS // 2]:.0f} "
                f"load-first {sorted(A(2, s))[ROUNDS // 2]:.0f} load-after {sorted(A(3, s))[ROUNDS // 2]:.0f}"
                for s in (1, 4, 16, 32, 48)))
    return {"points": points, "notes": notes,
            "finding": "gfx950 assembles only s_waitcnt vmcnt/lgkmcnt (vmcnt<=63, lgkmcnt<=15); a vmcnt wait for a "
                       "load issued after S stores lasts as long as the S stores' drain, a load issued before them "
                       "is waited by vmcnt(S) in load latency"}
