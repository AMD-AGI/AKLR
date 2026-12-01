"""moe/grouped_scheduling.md line 90 (evidence E4, E5):
"Contiguous slices trade balance for locality. (E4) MXFP8 NT: 8 slices made the heavy-skew down configs 2.8-3.0%
slower, balanced unchanged. (E5) MXFP4 NT: 8 slices without an N band beat 1 slice with a 4-wide N band by 7-8% on
the two worst (skewed) configs, and 1 slice ran the balanced down configs 2.3-3.2% slower than 8; ... Sweep per
layout, and put both a narrow-N and a wide-N short-K shape in the screen."

Turbo's MXFP8/MXFP4 grouped NT kernels are not on this machine. The relation (8 contiguous XCD slices against the
identity order, balanced routing against skewed routing) is measured on the delivered FlyDSL MXFP4 fused MoE (see
check_1.py for the arms) at n_tokens 65536, model_dim 4096, 32 local of 257 experts, top-2, inter_dim 4096 and 512.
Routing: 'balanced' is the task's own uniform top-k ids; 'heavy' puts the first choice of half of the tokens on one
local expert (~32.8k of ~49k local routes on it); 'geo1.3' draws every token's first choice among the 32 local experts
with weight 1.3^-i. The second choice stays as the task drew it (made distinct from the first).
Accuracy: every arm against the op's baseline on the same skewed inputs.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__02_2_xcd_placement_which_way_the_remap_shou",
        "page": "moe/grouped_scheduling.md", "statements": [90]}

HERE = Path(__file__).resolve().parent
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096_"
            "n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")
NAMES = {"x8g4": "8 contiguous XCD slices, GROUP_M 4 (delivered)", "x1g4": "identity XCD order, GROUP_M 4",
         "x1g1": "identity XCD order, GROUP_M 1", "x8g1": "8 contiguous XCD slices, GROUP_M 1"}


def skew(ids, mask, kind):
    import torch
    g = torch.Generator(device="cpu").manual_seed(7)
    local = torch.nonzero(mask.cpu()).flatten()
    ids = ids.clone()
    n = ids.shape[0]
    if kind == "balanced":
        return ids
    if kind == "heavy":
        pick = torch.rand(n, generator=g) < 0.5
        first = torch.where(pick, local[0].expand(n), ids[:, 0].cpu())
    else:  # geo1.3
        w = torch.tensor([1.3 ** -i for i in range(len(local))])
        first = local[torch.multinomial(w, n, replacement=True, generator=g)]
    first = first.to(ids.device, ids.dtype)
    old0 = ids[:, 0].clone()
    clash = ids[:, 1] == first
    ids[:, 1] = torch.where(clash, torch.where(old0 == first, (first + 1) % mask.numel(), old0), ids[:, 1])
    ids[:, 0] = first
    assert bool((ids[:, 0] != ids[:, 1]).all())
    return ids


def snr(ref, out):
    import math
    ref, out = ref.float(), out.float()
    err = (ref - out).pow(2).sum().item()
    return math.inf if err == 0 else 10 * math.log10(ref.pow(2).sum().item() / err)


def run():
    import subprocess
    import torch
    if not (HERE / "variants" / "x1g1" / "kernel.py").exists():
        subprocess.run([sys.executable, str(HERE / "make_variants.py")], check=True)
    arms = {n: kb.load_dir(HERE / "variants" / n) for n in NAMES}
    points, notes = [], []
    for inter_dim in (4096, 512):
        axes = {"inter_dim": inter_dim, "inter_blocks": inter_dim // 32, "gate_up_rows": 2 * inter_dim}
        task = kb.Task(kb.schema_text(TEMPLATE, axes=axes, workloads=[{"n_tokens": 65536}]))
        case = task.cases[0]
        for kind in ("balanced", "heavy", "geo1.3"):
            with kb.card():
                call = task.kernel_call(case)
                api = task.api_call(case)
                call["topk_ids"] = skew(call["topk_ids"], call["expert_mask"], kind)
                api["topk_ids"] = call["topk_ids"].clone()
                for key in ("hidden_states", "w1", "w2", "topk_weights", "w1_scale", "w2_scale", "expert_mask"):
                    api[key] = call[key]
                ref = task.contract.baseline.baseline(**api)
                ref = ref if isinstance(ref, torch.Tensor) else (ref["out"] if isinstance(ref, dict) else ref[0])
                own = {}
                for n, k in arms.items():
                    k.run(**call)
                    torch.cuda.synchronize()
                    own[n] = snr(ref, call["out"])
                local = call["expert_mask"].bool()
                counts = torch.bincount(call["topk_ids"].flatten().long(), minlength=local.numel())[local]
            notes.append(f"inter {inter_dim} {kind}: snr {own}; local routes max {int(counts.max())} "
                         f"min {int(counts.min())} total {int(counts.sum())}")
            assert all(abs(s - own["x8g4"]) < 0.5 for s in own.values()) and own["x8g4"] > 20, own
            t = kb.time_arms(task, {n: (lambda r=k.run: r(**call)) for n, k in arms.items()}, rounds=16)
            t = {n: kb._at_case(v, case) for n, v in t.items()}
            place = {"op": "fused_moe", "n_tokens": 65536, "model_dim": 4096, "inter_dim": inter_dim,
                     "n_experts": 32, "global_experts": 257, "topk": 2, "dtype": "mxfp4", "routing": kind,
                     "max_local_routes": int(counts.max())}
            points.append(kb.point(place, t["x8g4"], t["x1g4"], labels=(NAMES["x8g4"], NAMES["x1g4"]),
                                   claim=None, line=90))
            points.append(kb.point(place, t["x8g1"], t["x1g1"], labels=(NAMES["x8g1"], NAMES["x1g1"]),
                                   claim=None, line=90))
            points.append(kb.point(place, t["x8g4"], t["x1g1"], labels=(NAMES["x8g4"], NAMES["x1g1"]),
                                   claim=None, line=90))
            if inter_dim == 4096 and kind == "heavy":
                t2 = kb.time_arms(task, {"a": lambda: arms["x8g4"].run(**call), "b": lambda: arms["x8g4"].run(**call)})
                points.append(kb.point(place, kb._at_case(t2["a"], case), kb._at_case(t2["b"], case),
                                       labels=(NAMES["x8g4"], NAMES["x8g4"] + " again"), control=True, line=90))
    return {"points": points, "notes": notes,
            "finding": "8 contiguous slices against identity order under balanced and skewed routing (see points)"}
