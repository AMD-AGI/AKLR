"""patterns/memory_bound.md, section "Rule out first", line 51 (evidence E1):

"Bytes from a guess. For a MoE, count the experts the timed inputs' routes touch, not the uniform estimate
E_local * (1 - (1 - k/E)^tokens): under expert parallelism the two differ (88 against 97 local experts at 112
tokens), and so does the floor (field, E1)."

Original place: Kimi-K3 SiTUv2 fused MoE, EP8 (112 of 896 experts local, top-16, inter 3072) at 112 tokens, and the
TP variant (896 experts, inter 384). The count is read from AKLR's own timing inputs (topk_ids, expert_mask) of the
delivered kernels' schemas; the uniform estimate is the formula; a Monte-Carlo of uniform routing (16 distinct
experts per token, 2000 draws, CPU) gives the spread a single input set has around the formula. The floor is
proportional to the touched count (bytes per expert fixed), so its relative gap is the count's.
A timed control (one torch copy under two labels) is included as every check carries one.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "patterns__memory_bound__02_rule_out_first", "page": "patterns/memory_bound.md", "statements": [51]}
ROOT = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
EP = ROOT + ("fused_moe_situv2_has_expert_mask_act_quant8_gate_up_interleaved_model_dim3584_n_experts112_topk16_"
             "inter_dim3072_global_experts896/a1882dbbadc2d374.json")
TP = ROOT + ("fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/"
             "279f0e732d27c757.json")
TOKENS = [8, 32, 40, 64, 112, 384, 2732]


def _uniform_mc(E, local, k, tokens, draws=2000):
    g = torch.Generator().manual_seed(0)
    counts = []
    for _ in range(draws):
        ids = torch.rand(tokens, E, generator=g).topk(k, dim=1).indices
        counts.append(int(torch.unique(ids[ids < local]).numel()))
    t = torch.tensor(counts, dtype=torch.float64)
    return t.mean().item(), t.std().item()


def run():
    points, notes = [], []
    for mode, path in (("EP8", EP), ("TP", TP)):
        task = kb.Task(kb.schema_text(path, workloads=[{"n_tokens": n} for n in TOKENS]))
        for case in task.cases:
            tokens = int(float(case.split("=")[1]))
            call = task.api_call(case)
            ids = call["topk_ids"].long()
            E, k = 896, ids.shape[1]
            mask = call.get("expert_mask")
            local_ids = mask.nonzero().flatten() if mask is not None else torch.arange(E, device=ids.device)
            local = int(local_ids.numel())
            is_local = torch.zeros(E, dtype=torch.bool, device=ids.device)
            is_local[local_ids] = True
            u = torch.unique(ids)
            touched = int(is_local[u].sum().item())
            guess = local * (1 - (1 - k / E) ** tokens)
            # MC with the local experts as a contiguous block of size `local`: uniform routing is symmetric
            mc_mean, mc_std = _uniform_mc(E, local, k, tokens, draws=300 if tokens > 400 else 2000)
            place = {"op": "fused_moe", "mode": mode, "n_experts_local": local, "global_experts": E, "topk": k,
                     "n_tokens": tokens}
            orig = mode == "EP8" and tokens == 112
            points.append(kb.value(place, [touched], what="local experts the timing inputs' routes touch",
                                   claimed=88 if orig else None, unit="count", original=orig, line=51,
                                   uniform_estimate=guess, mc_mean=mc_mean, mc_std=mc_std,
                                   gap_pct=100 * (touched - guess) / guess,
                                   z=(touched - mc_mean) / mc_std if mc_std > 0 else 0.0))
            points.append(kb.value(place, [guess], what="uniform estimate E_local*(1-(1-k/E)^tokens)",
                                   claimed=97 if orig else None, unit="count", original=orig, line=51))
            notes.append(f"{mode} t={tokens}: touched {touched} vs estimate {guess:.1f} "
                         f"({100 * (touched - guess) / guess:+.1f}%), uniform MC {mc_mean:.1f}+-{mc_std:.1f}")
    task = kb.Task(kb.schema_text(EP, workloads=[{"n_tokens": 112}]))
    a = torch.randn(64 << 18, device="cuda"); c = torch.empty_like(a)
    t = kb.time_arms(task, {"copy": lambda: c.copy_(a), "copy again": lambda: c.copy_(a)}, rounds=16)
    points.append(kb.point({"op": "stream", "pattern": "copy 1r1w", "buffer_mib": 64, "probe": "control"},
                           t["copy"], t["copy again"], labels=("copy", "copy (same arm)"), control=True, line=51))
    return {"points": points, "finding": "; ".join(notes)}
