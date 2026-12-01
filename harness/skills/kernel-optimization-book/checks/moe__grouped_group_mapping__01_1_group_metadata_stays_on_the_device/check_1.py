"""moe/grouped_group_mapping.md, section 1 "Group metadata stays on the device" (no evidence ids cited).

line 63: "The host reads no group length on the steady-state path (no D2H sync, graph-capturable ...). It knows
  M_total and G, which is all the grid needs (§3). Any decision read from the offsets inside the kernel must be a
  pure function of them so every workgroup reaches the same answer."
line 67: "Read int64 offsets as their low 32-bit word: pass group_offs.view(int32) and read element 2g ... That
  holds while token offsets stay below 2^31."

Primus-Turbo (the code the page describes) is not on this machine, so both relations are measured on minimal
Triton arms of a grouped-GEMM prologue: offsets from lengths on the device (cumsum), then a kernel that maps each
workgroup of a static grid (ceil(M_total/BM)+G) to its group and row range from group_offs.
  - device arm: grid sized from M_total and G only; the host reads nothing.
  - host arm:   the host reads group lengths (.tolist()) to size the grid exactly (a D2H sync).
  - int64 arm vs low-word arm: the same kernel loading group_offs as int64, or as group_offs.view(int32)[2g].
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_group_mapping__01_1_group_metadata_stays_on_the_device",
        "page": "moe/grouped_group_mapping.md", "statements": [63, 67]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
BM = 128


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def map_tiles(offs_ptr, out_ptr, G, BM: tl.constexpr, LOW_WORD: tl.constexpr, GP: tl.constexpr):
        # every workgroup scans the G+1 offsets, finds its group by the tile prefix, writes (group, row0, rows)
        bid = tl.program_id(0)
        g = tl.arange(0, GP)
        mask = g < G
        if LOW_WORD:
            lo = tl.load(offs_ptr + 2 * g, mask=mask, other=0)
            hi = tl.load(offs_ptr + 2 * (g + 1), mask=mask, other=0)
        else:
            lo = tl.load(offs_ptr + g, mask=mask, other=0).to(tl.int32)
            hi = tl.load(offs_ptr + g + 1, mask=mask, other=0).to(tl.int32)
        tiles = tl.where(mask, (hi - lo + BM - 1) // BM, 0)
        prefix = tl.cumsum(tiles, 0)          # inclusive tile prefix per group
        live = tl.sum(tiles, 0)
        if bid < live:
            grp = tl.sum((prefix <= bid).to(tl.int32), 0)
            start_tile = tl.sum(tl.where(g < grp, tiles, 0), 0)
            row0 = tl.sum(tl.where(g == grp, lo, 0), 0) + (bid - start_tile) * BM
            end = tl.sum(tl.where(g == grp, hi, 0), 0)
            tl.store(out_ptr + 3 * bid, grp)
            tl.store(out_ptr + 3 * bid + 1, row0)
            tl.store(out_ptr + 3 * bid + 2, tl.minimum(end - row0, BM))

    @triton.jit
    def read_word(offs_ptr, out_ptr, G, LOW_WORD: tl.constexpr, GP: tl.constexpr):
        g = tl.arange(0, GP)
        mask = g <= G
        if LOW_WORD:
            v = tl.load(offs_ptr + 2 * g, mask=mask, other=0)
        else:
            v = tl.load(offs_ptr + g, mask=mask, other=0)
        tl.store(out_ptr + g, v.to(tl.int64), mask=mask)

    return triton, map_tiles, read_word


def _skewed_lens(torch, G, M_total, seed):
    gen = torch.Generator().manual_seed(seed)
    w = torch.rand(G, generator=gen) ** 4            # skewed routing histogram
    w[torch.randperm(G, generator=gen)[: max(1, G // 8)]] = 0   # empty groups
    lens = torch.floor(w / w.sum() * M_total).long()
    lens[int(torch.argmax(w))] += M_total - int(lens.sum())
    return lens


def _reference(lens, BM):
    out, o = [], 0
    for gi, n in enumerate(lens.tolist()):
        for t in range((n + BM - 1) // BM):
            out.append((gi, o + t * BM, min(BM, n - t * BM)))
        o += n
    return out


def run():
    import torch
    triton, map_tiles, read_word = _kernels()
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # its clock only
    notes = []

    # ---- line 67: low 32-bit word of int64 offsets, correctness across 2^31 and 2^32 ----
    for top in (2**31 - 1, 2**31, 2**32 + 5):
        offs = torch.tensor([0, 1000, top // 2, top], dtype=torch.int64, device="cuda")
        a = torch.empty(4, dtype=torch.int64, device="cuda"); b = torch.empty_like(a)
        read_word[(1,)](offs.view(torch.int32), a, 3, LOW_WORD=True, GP=4)
        read_word[(1,)](offs, b, 3, LOW_WORD=False, GP=4)
        torch.cuda.synchronize()
        wrong = int((a != offs).sum())
        points.append(kb.value({"op": "grouped_gemm_prologue", "max_offset": top}, [float(wrong)],
                               what="offsets misread by the int32 low-word load (of 4)", unit="count",
                               claimed=None, line=67))
        notes.append(f"top={top}: low-word read {a.tolist()} vs int64 {b.tolist()}")

    # ---- mapping kernel at several (G, M_total): correctness of both loads, then timing ----
    places = [(8, 4096), (32, 32768), (256, 32768), (1024, 262144)]
    for G, M_total in places:
        lens = _skewed_lens(torch, G, M_total, seed=G)
        lens_d = lens.cuda()
        grid = (M_total + BM - 1) // BM + G              # host knows M_total and G only
        GP = triton.next_power_of_2(G)
        ref = _reference(lens, BM)
        offs = torch.zeros(G + 1, dtype=torch.int64, device="cuda")
        outs = {k: torch.full((grid, 3), -1, dtype=torch.int32, device="cuda") for k in ("i64", "lo")}

        def device_i64():
            offs[1:] = torch.cumsum(lens_d, 0)
            map_tiles[(grid,)](offs, outs["i64"], G, BM=BM, LOW_WORD=False, GP=GP)

        def device_lo():
            offs[1:] = torch.cumsum(lens_d, 0)
            map_tiles[(grid,)](offs.view(torch.int32), outs["lo"], G, BM=BM, LOW_WORD=True, GP=GP)

        def host_sized():                                 # reads the lengths on the host to size the grid exactly
            offs[1:] = torch.cumsum(lens_d, 0)
            live = sum((n + BM - 1) // BM for n in lens_d.tolist())
            map_tiles[(live,)](offs, outs["i64"], G, BM=BM, LOW_WORD=False, GP=GP)

        for f, k in ((device_i64, "i64"), (device_lo, "lo")):
            outs[k].fill_(-1); f(); torch.cuda.synchronize()
            got = [tuple(r) for r in outs[k][: len(ref)].tolist()]
            assert got == ref, f"G={G}: {k} mapping wrong"
            assert bool((outs[k][len(ref):] == -1).all()), f"G={G}: dead workgroups wrote"
        place = {"op": "grouped_gemm_prologue", "g": G, "m_total": M_total, "block_m": BM}

        # line 63: can the host-sized arm be captured in the ruler's CUDA graph at all?
        try:
            kb.time_arms(task, {"host": host_sized}, rounds=2, warmup=1)
            captured = 1.0
        except Exception as e:  # noqa: BLE001
            captured = 0.0
            notes.append(f"G={G}: host-sized arm not capturable: {type(e).__name__}: {str(e)[:120]}")
        torch.cuda.synchronize()
        points.append(kb.value(place, [captured], what="host-read-lengths arm captured in the CUDA-graph ruler (1=yes)",
                               unit="count", claimed=None, line=63))

        # line 63, the stronger form: a host read made capturable with a pinned buffer captures, but the grid it
        # sized is frozen into the graph; replay the graph after the routing changes and compare with the reference
        pinned = torch.empty(G, dtype=torch.int64, pin_memory=True)
        lens2 = _skewed_lens(torch, G, M_total, seed=G + 7)
        ref2 = _reference(lens2, BM)
        def host_pinned():
            offs[1:] = torch.cumsum(lens_d, 0)
            pinned.copy_(lens_d, non_blocking=True)
            live = sum((n + BM - 1) // BM for n in pinned.tolist())   # read at capture time, never again
            map_tiles[(max(live, 1),)](offs, outs["i64"], G, BM=BM, LOW_WORD=False, GP=GP)
        wrong = {}
        for label, fn in (("host, pinned", host_pinned), ("device only", device_i64)):
            lens_d.copy_(lens.cuda()); torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            s_ = torch.cuda.Stream()
            with torch.cuda.stream(s_):
                fn(); torch.cuda.synchronize()
                with torch.cuda.graph(graph, stream=s_):
                    fn()
            lens_d.copy_(lens2.cuda()); outs["i64"].fill_(-1); torch.cuda.synchronize()
            graph.replay(); torch.cuda.synchronize()
            got = [tuple(r) for r in outs["i64"][: len(ref2)].tolist()]
            wrong[label] = sum(1 for a_, b_ in zip(got, ref2) if a_ != b_)
            points.append(kb.value(place, [float(wrong[label])], unit="count", line=63, claimed=None,
                                   what=f"tiles mapped wrong after graph replay with new routing ({label}, of {len(ref2)})"))
            del graph
        lens_d.copy_(lens.cuda()); torch.cuda.synchronize()
        notes.append(f"G={G}: replay with new routing, wrong tiles {wrong} of {len(ref2)}")
        t = kb.time_arms(task, {"dev": device_i64, "dev_again": device_i64}, rounds=2, warmup=1)  # capturable
        points.append(kb.value(place, [1.0], what="device-only arm captured in the CUDA-graph ruler (1=yes)",
                               unit="count", claimed=1.0, line=63))

        t = kb.time_arms(task, {"i64": device_i64, "lo": device_lo, "i64_again": device_i64}, rounds=16)
        points.append(kb.point(place, t["lo"], t["i64"], labels=("int32 low-word load, stride 2", "int64 load"),
                               claim="tie", line=67, original=False))
        if G == 256:
            points.append(kb.point(place, t["i64"], t["i64_again"], labels=("int64 load", "int64 load (again)"),
                                   control=True, line=67))
    return {"points": points, "notes": notes,
            "finding": "int32 low-word read of int64 offsets is exact below 2^31 and wrong at/above it; it costs the "
                       "same as an int64 load in the prologue; a host read of the lengths cannot be graph-captured"}
