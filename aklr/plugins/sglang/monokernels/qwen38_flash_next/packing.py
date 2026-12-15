# SPDX-License-Identifier: Apache-2.0
"""Host-side packing of the Qwen3.8-Flash-Next launches' weights into the tensors their contracts take.

The MXFP4 experts and the FP8 attention / GDN projections are SGLang's own params (AITER layouts), read in
place; only the small bf16 matrices SGLang does not keep in the kernels' tile layout (hyper-connection mixers,
router, PLE, MTP input fusion) are packed here, once, at build. Each function returns the tensors by the name
the contract gives them in a layer, without the layer's prefix."""

import torch

from .contract import EXPERTS, HC_DOWN_ROWS, HIDDEN, INTERS, MOE_INTER, ROUTER_ROWS

GU_SGROUPS = HIDDEN // 32  # 80
DN_SGROUPS = 24  # w2's scale groups (20 or 24), padded to 8 by AITER's e8m0_shuffle


def pack_bf16(w: torch.Tensor) -> torch.Tensor:
    """BF16 ``[N, K]`` in the kernels' 16-row, 64-column MFMA tiles (the contract's ``Preshuffle((16, 32))``)."""
    rows, k = w.shape
    if rows % 16 or k % 64:
        raise ValueError(f"BF16 matrix dimensions must be divisible by (16, 64), got {(rows, k)}")
    w16 = w.view(torch.int16).reshape(rows // 16, 16, k // 64, 2, 4, 8)
    return w16.permute(0, 2, 3, 4, 1, 5).contiguous().view(torch.bfloat16).view(rows, k)


def check_moe_params(m):
    """Shape / dtype / layout asserts on the (sglang) MXFP4 MoE params the kernel reads: the intermediate size
    stored as one of ``INTERS``."""
    ip = m["w2"].shape[-1] * 2
    assert ip in INTERS, f"w2 {tuple(m['w2'].shape)}: an intermediate size of {ip}, not one of {INTERS}"
    assert m["w13"].dtype == torch.uint8 and tuple(m["w13"].shape) == (EXPERTS, 2 * ip, HIDDEN // 2), (
        f"w13 {m['w13'].dtype} {tuple(m['w13'].shape)} at an intermediate size of {ip}"
    )
    assert m["w2"].dtype == torch.uint8 and tuple(m["w2"].shape) == (EXPERTS, HIDDEN, ip // 2), (
        f"w2 {m['w2'].dtype}"
    )
    assert tuple(m["w13_scale"].shape) == (EXPERTS, 2 * ip, GU_SGROUPS), (
        f"w13_scale {tuple(m['w13_scale'].shape)}"
    )
    assert tuple(m["w2_scale"].shape) == (EXPERTS, HIDDEN, DN_SGROUPS), (
        f"w2_scale {tuple(m['w2_scale'].shape)}"
    )
    for k in ("w13", "w2", "w13_scale", "w2_scale"):
        assert m[k].is_contiguous() and m[k].element_size() == 1, k


def pack_hc_down(w_down, w_inj=None):
    """Mix down weights [320, HC_DIM] + one extra 16-row tile whose rows 0..3 are the
    combine-gate (inject) rows: the down GEMM of a K-slice also yields the gate
    partials."""
    extra = torch.zeros(
        HC_DOWN_ROWS - w_down.shape[0], w_down.shape[1], dtype=w_down.dtype, device=w_down.device
    )
    if w_inj is not None:
        extra[: w_inj.shape[0]] = w_inj
    return pack_bf16(torch.cat([w_down, extra], dim=0).contiguous())


def pack_router(lw):
    """Router rows: the 512 routed logits, the shared-expert gate, 15 zero rows."""
    gate, shared = lw["mlp.gate.weight"], lw["mlp.shared_expert_gate.weight"]
    pad = torch.zeros(ROUTER_ROWS - 513, HIDDEN, dtype=torch.bfloat16, device=gate.device)
    return pack_bf16(torch.cat([gate, shared, pad], dim=0).contiguous())


def pack_hc(lw, name, side):
    p = f"{name}."
    return {
        f"{side}_hc_norm": lw[p + "hc_norm.weight"].contiguous(),
        f"{side}_hc_down": pack_hc_down(
            lw[p + "input_mix_weight_down.weight"], lw[p + "block_inject_weight.weight"]
        ),
        f"{side}_hc_up": pack_bf16(lw[p + "input_mix_weight_up.weight"].contiguous()),
    }


def _common(lw, moe):
    return {
        **pack_hc(lw, "attn_hyper_connection", "attn"),
        **pack_hc(lw, "mlp_hyper_connection", "mlp"),
        "router": pack_router(lw),
        **moe,
    }


def pack_gdn_layer(lw, moe, proj):
    """A GDN layer's weights. moe / proj: SGLang's FusedMoE params / FP8 projection params
    {"ip", "out", "ba": (weight, scale)} of the layer (AITER layouts, read in place)."""
    a = "linear_attn."
    (ip, ip_s), (out, out_s), (ba, ba_s) = proj["ip"], proj["out"], proj["ba"]
    return {
        **_common(lw, moe),
        "in_proj": ip,
        "in_proj_scale": ip_s,
        # b/a rows stay row-major FP8 (the GDN core dots them with the per-token FP8 activation)
        "ba_proj": ba,
        "ba_proj_scale": ba_s,
        "conv_weight": lw[a + "conv1d.weight"].squeeze(1).contiguous(),
        "a_log": lw[a + "A_log"].float().contiguous(),
        "dt_bias": lw[a + "dt_bias"].float().contiguous(),
        "norm_weight": lw[a + "norm.weight"].float().contiguous(),
        "out_proj": out,
        "out_proj_scale": out_s,
    }


def pack_qsa_layer(lw, moe, proj, prefix="self_attn."):
    """A QSA layer's weights. proj: SGLang's FP8 params {"qp": qkv_proj, "qp2":
    indexer.index_qk_proj, "out": o_proj} as (weight, scale)."""
    a = prefix
    (qp, qp_s), (qp2, qp2_s), (out, out_s) = proj["qp"], proj["qp2"], proj["out"]
    return {
        **_common(lw, moe),
        "qkv_proj": qp,
        "qkv_proj_scale": qp_s,
        "index_qk_proj": qp2,
        "index_qk_proj_scale": qp2_s,
        "q_norm": lw[a + "q_norm.weight"].contiguous(),
        "k_norm": lw[a + "k_norm.weight"].contiguous(),
        "index_q_norm": lw[a + "indexer.q_layernorm.weight"].contiguous(),
        "index_k_norm": lw[a + "indexer.k_layernorm.weight"].contiguous(),
        "o_proj": out,
        "o_proj_scale": out_s,
    }


def pack_ple(lw):
    """PLE weights of layer 1: packed [key_proj; value_proj] + norms + dilated conv weight."""
    p = "ple."
    w = torch.cat([lw[p + "key_proj.weight"], lw[p + "value_proj.weight"]], dim=0).contiguous()
    return {
        "ple_weight": pack_bf16(w),
        "ple_norm_key": lw[p + "norm_key.weight"].contiguous(),
        "ple_norm_query": lw[p + "norm_query.weight"].contiguous(),
        "ple_norm_conv": lw[p + "norm_conv.weight"].contiguous(),
        "ple_conv_weight": lw[p + "conv1d.weight"].squeeze(1).contiguous(),
    }


def pack_final(norm, down, up):
    """The model-level (or the draft's) hyper-connection mixer: no combine, its gate tile zero."""
    return {
        "final_hc_norm": norm.contiguous(),
        "final_hc_down": pack_hc_down(down),
        "final_hc_up": pack_bf16(up.contiguous()),
    }


def pack_mtp(lw, moe, proj):
    """MTP draft head: QSA layer 0 (FP8 projections, MXFP4 routed + shared experts),
    input fusion, final mixer."""
    p = "layers.0."
    sub = {k[len(p) :]: v for k, v in lw.items() if k.startswith(p)}
    layer = pack_qsa_layer(sub, moe, proj, prefix="self_attn.")
    mixer = "hyper_connection_mixer."
    return {
        **{f"qsa_{k}": v for k, v in layer.items()},
        "mtp_norm_embedding": lw["pre_fc_norm_embedding.weight"].contiguous(),
        "mtp_norm_hidden": lw["pre_fc_norm_hidden.weight"].contiguous(),
        "mtp_fc_embedding": pack_bf16(lw["fc_embedding.weight"].contiguous()),
        "mtp_fc_hidden": pack_bf16(lw["fc_hidden.weight"].contiguous()),
        **pack_final(
            lw[mixer + "hc_norm.weight"],
            lw[mixer + "input_mix_weight_down.weight"],
            lw[mixer + "input_mix_weight_up.weight"],
        ),
    }


def unshuffle16(w):
    """aiter shuffle_weight(w, (16, 16)) inverse for 1-byte elements: [N, K] storage
    -> row-major [N, K] bytes."""
    w = w.view(torch.uint8)
    rows, kb = w.shape
    return w.reshape(rows // 16, kb // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(rows, kb)


def unshuffle_moe_expert(m, e):
    """Expert e of the AITER-layout MoE params back to the checkpoint layout, real
    rows / K only: -> (gate [640, 1280], up [640, 1280], down [2560, 320],
    gate_s [640, 80], up_s [640, 80], down_s [2560, 20])."""
    I, IP = MOE_INTER, m["w13"].shape[1] // 2

    def s_un(s):
        # e8m0_shuffle inverse: [a, d, f, c, e, b] -> [32 a + 16 b + c, 8 d + 4 e + f]
        rows, g = s.shape
        return s.reshape(rows // 32, g // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(rows, g)

    gu, gus = unshuffle16(m["w13"][e]), s_un(m["w13_scale"][e])
    dn, dns = unshuffle16(m["w2"][e]), s_un(m["w2_scale"][e])
    return gu[:I], gu[IP : IP + I], dn[:, : I // 2], gus[:I, :], gus[IP : IP + I, :], dns[:, : I // 32]


FP8_MAX = 448.0


def quantize_rows(weight: torch.Tensor, chunk: int = 16384):
    """e4m3 copy of a bf16 [N, K] weight with one fp32 scale per row (|row|max / 448): the FP8 draft head."""
    n, k = weight.shape
    q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    s = torch.empty((n,), dtype=torch.float32, device=weight.device)
    for i in range(0, n, chunk):
        w = weight[i : i + chunk].float()
        scale = w.abs().amax(dim=1).clamp_min(1e-12) / FP8_MAX
        q[i : i + chunk] = (w / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        s[i : i + chunk] = scale
    return q, s
