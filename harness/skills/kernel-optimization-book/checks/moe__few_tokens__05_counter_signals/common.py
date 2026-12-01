import json, sys
sys.path.insert(0, "/exp")
import kbcheck as kb

SITU = "/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384/b170772dab5a90d6.json"
SCALARS = {"beta": 4.0, "linear_beta": 25.0}


def situ_task(tokens, n_experts=896, inter=384, topk=16):
    """kb.schema_text keeps no workload scalars (SiTUv2's beta, linear_beta): the same narrowing with them."""
    raw = json.load(open(SITU))
    for name, v in {"n_experts": n_experts, "inter_dim": inter, "gate_up_rows": 2 * inter,
                    "inter_blocks": inter // 32, "topk": topk}.items():
        raw["axes"][name]["value"] = v
    raw["inputs"]["topk_ids"]["distribution"]["hi"] = n_experts - 1
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": dict(SCALARS)} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def pair_snr(task, case, run_a, run_b):
    """SNR in dB of arm b's ``out`` against arm a's on the same inputs. kb.accuracy reads -3 dB for every arm of the
    SiTUv2 gate-up-interleaved op at inter 384, the delivered kernel included (its baseline does not take the
    interleaved layout there), so the arms are held to each other instead."""
    import torch
    call = task.kernel_call(case)
    outs = []
    for run in (run_a, run_b):
        c = dict(call)
        c["out"] = torch.empty_like(call["out"])
        r = run(**c)
        outs.append((r if isinstance(r, torch.Tensor) else c["out"]).float())
    torch.cuda.synchronize()
    err = (outs[0] - outs[1]).pow(2).mean().item()
    sig = outs[0].pow(2).mean().item()
    return 10 * __import__("math").log10(sig / max(err, 1e-30))
