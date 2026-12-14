"""MiniMax-M3.1-Flash on vLLM 0.35, gfx950, TP4. For `scaffold --from-trace`: the shapes of the post-attention
all-reduce + residual add + Gemma RMSNorm + MXFP8 quant (`calls`, below).

The decoder layer (vllm/models/minimax_m3/amd/model.py, MiniMaxM3DecoderLayer.forward) hands o_proj's per-rank
partial (o_proj is built with reduce_results=False), the residual and post_attention_layernorm to
`allreduce_gemma_rms_norm_mxfp8` (vllm/model_executor/layers/fused_allreduce_gemma_rms_norm.py), asking the bf16
normed rows too on a MoE layer (`return_normed`: the router and the routed experts take them, the shared expert's
gate_up_proj the MXFP8 rows). The config's first `moe_layer_freq` zeros are dense layers (no return_normed). Every
tensor is the full hidden row: the all-reduce sums the ranks' partials, nothing is split over the ranks.
"""

from __future__ import annotations

from . import AdapterError

_CALLER = "vllm.model_executor.layers.fused_allreduce_gemma_rms_norm.allreduce_gemma_rms_norm_mxfp8"
_OPS = (_CALLER,)


def _layers(config: dict) -> tuple[int, int]:
    """(MoE layers, dense layers) of the main model."""
    layers = int(config["num_hidden_layers"])
    freq = config.get("moe_layer_freq")
    if isinstance(freq, list):
        moe = sum(1 for f in freq[:layers] if f)
    else:
        moe = layers
    return moe, layers - moe


def calls(*, op, caller, params, tensors, config, tp, rows, source) -> dict:
    if caller not in _OPS:
        raise AdapterError(f"minimax_m31 knows the calls of {', '.join(_OPS)}, not of {caller}")
    text = config.get("text_config", config)
    hidden = int(text["hidden_size"])
    eps = float(text.get("rms_norm_eps", 1e-6))
    dtype = str(text.get("torch_dtype") or config.get("torch_dtype") or "bfloat16")
    if hidden % 32:
        raise AdapterError(f"hidden size {hidden} is no multiple of 32: no MXFP8 rows")
    moe, dense = _layers(text)
    out = []
    for label, normed, per_step in (("MoE layer", True, moe), ("dense layer", False, dense)):
        if not per_step:
            continue
        for r in rows:
            row = {"shape": [r, hidden], "dtype": dtype}
            args = {
                "hidden_states": dict(row),
                "residual": dict(row),
                "norm.weight": {"shape": [hidden], "dtype": dtype},
                "norm.variance_epsilon": eps,
                "return_normed": normed,
            }
            result = [
                {"shape": [r, hidden], "dtype": "float8_e4m3fn"},
                {"shape": [r, hidden // 32], "dtype": "float8_e8m0", "stored_as": "uint8"},
                {"shape": [r, hidden], "dtype": dtype} if normed else None,
                {"shape": [r, hidden], "dtype": dtype},
            ]
            out.append({"rows": r, "label": label, "per_step": per_step, "args": args, "result": result})
    return {"format": "fk-calls/1", "function": caller, "calls": out}
