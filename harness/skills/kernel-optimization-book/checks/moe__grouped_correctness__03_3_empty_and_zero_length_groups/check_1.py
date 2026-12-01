"""moe/grouped_correctness.md, section 3 "Empty and zero-length groups":

line 59 (E2): "Clamp record counts at zero with a signed max before any unsigned clamp. A per-tile record count
such as `M_g · OUT − tile_offset` goes negative for an empty group; a later unsigned minimum against
`0xFFFFFFFF` turns it into the maximum, the descriptor stops bounding the loads and the kernel faults. The fault
appeared only with empty groups; balanced inputs and other backends ran clean. The fix is one scalar op per
tile, outside the main loop."

line 64 (E3): "Every path that builds a descriptor needs the clamp. A fix in the shared helper does not reach a
kernel that builds its descriptor inline ..."

The Turbo FlyDSL fp8 variable-K wgrad of E2/E3 is in no repository here. The relation is a property of the
buffer descriptor, measured on a minimal grouped load (probe/kernel.py): one workgroup per tile, record count
M_g*OUT - t*TILE dwords, every lane loading one dword of its tile. Data is 7 everywhere inside the allocation
(no load leaves it, so nothing can fault on a shared card); a bounded load past the record count returns 0. The
reading per place is the number of dwords past the group's extent that came back with data ("leaked"), for the
record count handed over unclamped, through the unsigned minimum only, through the signed max then the unsigned
minimum, and through aiter's shared helper buffer_ops.create_buffer_resource_from_addr (mode 3). The cost of
the signed max is timed on the probe (a kernel with nothing else in it: an upper bound for a GEMM's tile).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb
import torch

META = {"order": "moe__grouped_correctness__03_3_empty_and_zero_length_groups",
        "page": "moe/grouped_correctness.md", "statements": [59, 64]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096_"
            "n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
MODES = {0: "record count unclamped", 1: "unsigned min 0xFFFFFFFF only", 2: "signed max 0, then unsigned min",
         3: "aiter shared helper (create_buffer_resource_from_addr), runtime count"}

# G=32 groups of up to CAP=8 rows (tokens), OUT=256 dwords per row, TILE=64 dwords per tile
G, CAP, OUT, TILE = 32, 8, 256, 64


def distributions():
    gen = torch.Generator().manual_seed(0)
    out = {}
    out["balanced, 0 empty of 32"] = torch.full((G,), CAP, dtype=torch.int32)
    one = torch.full((G,), CAP, dtype=torch.int32); one[5] = 0
    out["1 empty of 32"] = one
    many = torch.randint(1, CAP + 1, (G,), generator=gen, dtype=torch.int32); many[torch.randperm(G, generator=gen)[:13]] = 0
    out["13 empty of 32 (E2)"] = many
    ragged = torch.randint(1, CAP, (G,), generator=gen, dtype=torch.int32)
    out["ragged, 0 empty, every group short of the tile range"] = ragged
    alle = torch.zeros((G,), dtype=torch.int32)
    out["all 32 empty"] = alle
    return out


def run():
    probe = kb.load_dir(os.path.join(HERE, "probe"))
    if not hasattr(probe, "run_helper"):
        raise RuntimeError("probe/kernel.py lacks run_helper")
    points = []
    data = torch.full((G, CAP * OUT), 7, dtype=torch.int32, device="cuda")
    layouts = {"tiles along the grouped (token) dim over a fixed capacity": CAP * OUT // TILE,
               "tiles along OUT only (wgrad: tile offset < OUT)": OUT // TILE}
    for (layout, tiles), (name, counts_cpu) in [(l, d) for l in layouts.items() for d in distributions().items()]:
        counts = counts_cpu.cuda()
        span = tiles * TILE
        idx = torch.arange(span, device="cuda")[None, :]
        valid = idx < counts[:, None] * OUT
        empties = int((counts_cpu == 0).sum())
        for mode, label in MODES.items():
            out = torch.full((G, span), -1, dtype=torch.int32, device="cuda")
            if mode == 3:
                probe.run_helper(data, counts, out, OUT=OUT, TILE=TILE, CAP=CAP, TILES=tiles)
            else:
                probe.run(data, counts, out, mode=mode, OUT=OUT, TILE=TILE, CAP=CAP, TILES=tiles)
            torch.cuda.synchronize()
            wrong_inside = int((out[valid] != 7).sum())
            assert wrong_inside == 0, f"{name} {label}: {wrong_inside} loads inside the group came back wrong"
            leaked = int((out[~valid] != 0).sum())
            place = {"op": "grouped_load_probe", "groups": G, "empty_groups": empties, "distribution": name, "tile_layout": layout,
                     "record_count": label}
            points.append(kb.value(place, [float(leaked)], what="dwords past the group's extent that returned data",
                                   unit="dwords", line=64 if mode == 3 else 59, original=(name.endswith("(E2)") and "wgrad" in layout),
                                   past_extent=int((~valid).sum())))
    # cost of the clamp: the probe with a bigger grid, balanced groups (identical outputs), ruler of AKLR
    big_cap = 64
    data_b = torch.full((G, big_cap * OUT), 7, dtype=torch.int32, device="cuda")
    counts_b = torch.full((G,), big_cap, dtype=torch.int32, device="cuda")
    counts_b[:13] = 0
    outs = {m: torch.empty((G, big_cap * OUT), dtype=torch.int32, device="cuda") for m in (1, 2)}
    arms = {"unsigned min only": lambda: probe.run(data_b, counts_b, outs[1], mode=1, OUT=OUT, TILE=TILE, CAP=big_cap),
            "signed max then unsigned min": lambda: probe.run(data_b, counts_b, outs[2], mode=2, OUT=OUT, TILE=TILE,
                                                              CAP=big_cap),
            "signed max then unsigned min (control)": lambda: probe.run(data_b, counts_b, outs[2], mode=2, OUT=OUT,
                                                                        TILE=TILE, CAP=big_cap)}
    t = kb.time_arms(timing_task(), arms)
    place = {"op": "grouped_load_probe", "groups": G, "empty_groups": 13, "rows_per_group": big_cap,
             "tiles": G * big_cap * OUT // TILE}
    points.append(kb.point(place, t["signed max then unsigned min"], t["unsigned min only"],
                           labels=("signed max then unsigned min", "unsigned min only"), claim="tie", line=59))
    points.append(kb.point(place, t["signed max then unsigned min"], t["signed max then unsigned min (control)"],
                           labels=("signed max then unsigned min", "signed max then unsigned min (control)"),
                           control=True, line=59))
    return {"points": points,
            "finding": "a negative per-tile record count, unclamped or through an unsigned min only, unbounds the "
                       "descriptor (every dword past the group's extent read back) at every distribution with a "
                       "tile past a group's end, empty or not; the signed max first leaks none; aiter's shared "
                       "helper passes a runtime count through unclamped"}


def timing_task():
    # any task gives AKLR's clock; the fused_moe template of the delivered kernel, at its own first workload
    return kb.Task(open(TEMPLATE).read())
