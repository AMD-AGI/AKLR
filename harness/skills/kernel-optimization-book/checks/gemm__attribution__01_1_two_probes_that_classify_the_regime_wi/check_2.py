"""gemm/attribution.md line 33 (E1, E42): "Wall time does not move -> compute is fully hidden. Drop every 'fewer
instructions / less VALU / fewer LDS issues' candidate at once. (field, E1) On an attention kernel, +76% MFMAs cost
+0.1%. The probe says nothing about occupancy: in a memory-latency-bound microbenchmark where twice the MFMAs cost
+0.1%, 1, 4 and 8 waves per SIMD instead of 2 took 1.86x, 0.57x and 0.39x the time (field, E42). Time occupancy
candidates separately."

E1's kernel (sparse-MLA prefill in an aiter fork) is not on this machine. E42's microbenchmark is rebuilt here in
Triton: every lane follows a dependent pointer chase through a random int32 table; between one load and the next
the wave issues NM bf16 MFMAs (tl.dot 16x32x16 into one accumulator; operands loaded once, so no extra memory
traffic). One-wave workgroups, grid = 1024 * w (256 CUs x 4 SIMDs x w), total chase steps held fixed, so w is the
waves per SIMD. The MFMA count of each variant is read from its ISA (v_mfma in the code object)."""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import triton
import triton.language as tl

META = {"order": "gemm__attribution__01_1_two_probes_that_classify_the_regime_wi", "page": "gemm/attribution.md",
        "statements": [33]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
STEPS_AT_W1 = 2048


@triton.jit
def chase(table, ab, out, acc_out, steps, mask_n, NM: tl.constexpr):
    pid = tl.program_id(0)
    lanes = pid * 64 + tl.arange(0, 64)
    idx = (lanes * 7919) & mask_n
    r16 = tl.arange(0, 16)
    r32 = tl.arange(0, 32)
    a = tl.load(ab + r16[:, None] * 32 + r32[None, :])
    b = tl.load(ab + 512 + r32[:, None] * 16 + r16[None, :])
    acc = tl.zeros([16, 16], dtype=tl.float32)
    for _ in range(steps):
        nxt = tl.load(table + idx)
        for _j in tl.static_range(NM):
            acc = tl.dot(a, b, acc)
        idx = nxt
    tl.store(out + lanes, idx)
    tl.store(acc_out + pid * 256 + r16[:, None] * 16 + r16[None, :], acc)


@triton.jit
def chase1(table, ab, out, acc_out, steps, mask_n, NM: tl.constexpr):
    # one chain per wave: a uniform address, so the wave waits on one miss per step (latency-bound)
    pid = tl.program_id(0)
    idx = (pid * 7919) & mask_n
    r16 = tl.arange(0, 16)
    r32 = tl.arange(0, 32)
    a = tl.load(ab + r16[:, None] * 32 + r32[None, :])
    b = tl.load(ab + 512 + r32[:, None] * 16 + r16[None, :])
    acc = tl.zeros([16, 16], dtype=tl.float32)
    for _ in range(steps):
        nxt = tl.load(table + idx)
        for _j in tl.static_range(NM):
            acc = tl.dot(a, b, acc)
        idx = nxt
    tl.store(out + pid, idx)
    tl.store(acc_out + pid * 256 + r16[:, None] * 16 + r16[None, :], acc)


def make(torch, table_mib, w, nm, kernel=None):
    kernel = kernel or chase
    n = table_mib * 2**20 // 4
    gen = torch.Generator(device="cuda").manual_seed(1)
    table = torch.randint(0, n, (n,), device="cuda", dtype=torch.int32, generator=gen)
    ab = torch.randn(1024, device="cuda").to(torch.bfloat16) * 0.01
    grid = 1024 * w
    out = torch.empty(grid * 64, device="cuda", dtype=torch.int32)
    acc = torch.empty(grid * 256, device="cuda", dtype=torch.float32)
    steps = STEPS_AT_W1 // w
    def call():
        return kernel[(grid,)](table, ab, out, acc, steps, n - 1, NM=nm, num_warps=1)
    compiled = call()
    torch.cuda.synchronize()
    mfma = compiled.asm["amdgcn"].count("v_mfma")
    return call, mfma, (table, ab, out, acc)


def run():
    import torch
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points = []

    def place(table_mib, w, extra=None):
        return {"op": "pointer_chase_microbench", "table_mib": table_mib, "waves_per_simd": w, **(extra or {})}

    # compute additivity: NM MFMAs per chase step against 8, at (table, waves per SIMD)
    for table_mib, w, nms in ((1024, 2, (8, 16, 64, 256)), (1024, 8, (8, 16, 64)), (2, 2, (8, 16, 64))):
        arms, keep = {}, []
        for nm in nms:
            call, mfma, held = make(torch, table_mib, w, nm)
            arms[f"nm{nm}"] = call; keep.append(held)
            points.append(kb.value(place(table_mib, w, {"mfma_per_step": nm}), [mfma], what="v_mfma in the ISA",
                                   unit="count", line=33))
        original = table_mib == 1024 and w == 2
        if original:
            arms["nm8_again"] = arms["nm8"]
        times = kb.time_arms(task, arms, rounds=16)
        for nm in nms[1:]:
            claim = "tie" if nm == 16 and original else None
            points.append(kb.point(place(table_mib, w, {"mfma_per_step": f"8 vs {nm}"}), times["nm8"],
                                   times[f"nm{nm}"], labels=("8 MFMA per chase step", f"{nm} MFMA per chase step"),
                                   claim=claim, original=(original and nm == 16), line=33))
        if original:
            points.append(kb.point(place(table_mib, w, {"mfma_per_step": 8}), times["nm8"], times["nm8_again"],
                                   labels=("8 MFMA per step", "8 MFMA per step again"), control=True, line=33))
        del arms, keep
        torch.cuda.empty_cache()

    # occupancy at 8 MFMA per step, total chase steps fixed: w waves per SIMD against 2, for 64 chains per wave
    # (a gather of 64 lines a step) and for one chain per wave (one miss a step); the second also gets 8 vs 16
    claimed = {1: 1.863, 4: 0.568, 8: 0.393}
    for chains, kernel in (("64 per wave", chase), ("1 per wave", chase1)):
      arms, keep = {}, []
      for w in (1, 2, 4, 8):
        call, _, held = make(torch, 1024, w, 8, kernel)
        arms[f"w{w}"] = call; keep.append(held)
      if chains == "1 per wave":
        call, mfma, held = make(torch, 1024, 2, 16, kernel)
        arms["w2_nm16"] = call; keep.append(held)
      times = kb.time_arms(task, arms, rounds=16)
      if chains == "1 per wave":
        points.append(kb.point(place(1024, 2, {"chains": chains, "mfma_per_step": "8 vs 16"}), times["w2"],
                               times["w2_nm16"], labels=("8 MFMA per chase step", "16 MFMA per chase step"),
                               claim="tie", line=33))
      for w in (1, 4, 8):
        ratios = [t / t2 for t, t2 in zip(times[f"w{w}"], times["w2"])]
        points.append(kb.value(place(1024, w, {"chains": chains, "mfma_per_step": 8}), ratios,
                               what=f"time at {w} waves/SIMD over time at 2", unit="ratio", claimed=claimed[w],
                               original=True, line=33))
        points.append(kb.point(place(1024, f"2 vs {w}", {"chains": chains, "mfma_per_step": 8}), times["w2"],
                               times[f"w{w}"], labels=("2 waves per SIMD", f"{w} waves per SIMD"),
                               claim="a" if w == 1 else "b", original=True, line=33))
    return {"points": points, "finding": "pointer-chase microbenchmark: MFMA additivity by MFMA count, table size and "
                                         "occupancy; time by waves per SIMD at fixed work"}
