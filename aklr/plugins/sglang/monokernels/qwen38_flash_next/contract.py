# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next's monokernel launches on one gfx950 GPU (TP 1), one contract per kind:

- ``qwen38_verify_entry``: a target verify's first launch: the token embedding, the PLE's n-gram embedding and
  decoder layer 0 (Gated DeltaNet).
- ``qwen38_verify_ple_layers``: its second: layer 1's per-layer embedding (PLE) and layers 1, 2 (GDN) and 3 (QSA).
- ``qwen38_verify_layers``: each of the next ten: three GDN layers and a QSA layer.
- ``qwen38_verify_last_layers``: the last: three GDN layers, a QSA layer and the model-level hyper-connection
  mixer.
- ``qwen38_mtp_draft``: an MTP (NEXTN) draft step: the draft's input fusion, its QSA layer and its mixer.
- ``qwen38_draft_head``: the draft's lm_head on an FP8 copy of the vocabulary rows.

A verify of R requests x 4 tokens runs the 13 launches in order: each reads the residual streams (and their
sums of squares) the one before it wrote. Every decoder layer is SGLang's Qwen4-Exp layer: the attention side's
hyper-connection mix, the attention (GDN: in_proj, the causal convolution and the gated delta rule over the
request's draft tokens, the gated RMSNorm and out_proj; QSA: q / k / v / index projections, norms, partial
MRoPE, the KV and index-key writes, the indexer's top-2048 tokens and the sparse attention with its output
gate, o_proj), the MLP side's mix, and the MoE: top-10 of 512 MXFP4 experts renormalized plus the sigmoid-gated
MXFP4 shared expert. A verify writes no recurrent state: each draft token's GDN state and window, PLE window and
n-gram history go to row r of SGLang's verify scratch (request r), for SGLang to commit the accepted ones.

Model shapes are fixed: the kernels build them in (``HF_CONFIG``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    E8M0Scales,
    FiniteDistribution,
    IntRangeDistribution,
    LeadingFiniteDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    Preshuffle,
    SqnrBound,
    StridedRows,
    ToleranceBound,
    VerifyBatchDistribution,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.monokernels.qwen38_flash_next.baseline import (
    DraftHeadBaseline,
    MtpDraftBaseline,
    VerifyEntryBaseline,
    VerifyLastLayersBaseline,
    VerifyLayersBaseline,
    VerifyPleLayersBaseline,
)
from aklr.plugins.sglang.monokernels.qwen38_flash_next.reference import (
    DraftHeadReference,
    MtpDraftReference,
    VerifyEntryReference,
    VerifyLastLayersReference,
    VerifyLayersReference,
    VerifyPleLayersReference,
)

__all__ = [
    "CONTRACTS",
    "LAYER_KINDS",
    "QWEN38_DRAFT_HEAD",
    "QWEN38_MTP_DRAFT",
    "QWEN38_VERIFY_ENTRY",
    "QWEN38_VERIFY_LAST_LAYERS",
    "QWEN38_VERIFY_LAYERS",
    "QWEN38_VERIFY_PLE_LAYERS",
    "gdn_names",
    "qsa_names",
]

HIDDEN = 2560
HC_DIM = 4 * HIDDEN  # the four hyper-connection residual streams of a row
HC_LOWRANK = 320
HC_DOWN_ROWS = HC_LOWRANK + 16  # the mix-down rows, then a tile: the 4 block-inject rows and 12 zero rows
ROUTER_ROWS = 512 + 16  # the 512 routed logits, the shared expert's gate, 15 zero rows
EXPERTS = 513  # 512 routed experts, then the shared expert
MOE_INTER = 640  # the experts' intermediate size
# as SGLang stores it: padded to aiter's 768 (gate rows 0..639, up rows 768..1407, the rest zero), or as is
# (SGLANG_AITER_K3_OPT=1: gate rows 0..639, up rows 640..1279)
INTERS = (768, 640)
GDN_IN_ROWS = 2 * 2048 + 2 * 6144  # q, k (16 heads of 128), v, z (48 heads of 128)
GDN_BA_ROWS = 128  # b and a (48 heads each), then 32 zero rows
GDN_CONV = 2 * 2048 + 6144  # the convolution's channels: q, k, v
GDN_HEADS = 48
QKV_ROWS = 24 * 512 + 512 + 512  # 24 query heads with their output gates, then k, v (2 heads of 256)
INDEX_ROWS = 4 * 128 + 128  # the indexer's 4 query heads, then its key
PLE_ROWS = HC_DIM + HIDDEN  # the PLE's key_proj, then value_proj
PLE_WINDOW = 9
NGRAM_DIM = 160
NGRAM_META = 3 + 16 + 16  # layer multipliers, then per-head vocabulary sizes and offsets
ROPE_DIM = 64
STEPS = 4  # tokens a request verifies: NEXTN's 3 draft tokens and the one before them

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
_I32 = DTypeSpec(any_of=(DType.INT32,))
# SGLang's --mamba-ssm-dtype: bfloat16 (the serving recipes'), or float32
_SSM = DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT32))
_FINITE = FiniteDistribution()
# a Gemma RMSNorm's weight, applied as (1 + w): small offsets
_OFFSET = LecunNormalDistribution(fan_in=100)
# an RMSNorm's weight applied as is: about [0.5, 1.5]
_SCALE = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_PACKED = Preshuffle(tile=(16, 32))  # bf16 [N, K] in the kernels' MFMA tiles: 16 rows by 64 columns
_SHUFFLED = Preshuffle(
    tile=(16, 16)
)  # aiter's shuffle_weight(w, (16, 16)), as SGLang keeps FP8 / MXFP4 weights
_SCALES = E8M0Scales(block_size=32, pad_to=(256, 8), shuffled=True)


def _t(description, shape, dtype, distribution=_FINITE, *, weight=False, **kwargs):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        **kwargs,
    )


def _w(description, shape, dtype, distribution=_FINITE):
    return _t(description, shape, dtype, distribution, weight=True)


def _state(description, shape, dtype, bound, distribution=_FINITE):
    return _t(description, shape, dtype, distribution, mutable=True, error_bounds=bound)


def _fp8_scale(fan_in: str) -> LogUniformDistribution:
    """Per-row FP8 weight scales about 1 / sqrt(fan_in) (an FP8 code of about 1 at unit inputs)."""
    return LogUniformDistribution(
        log2_lo=f"-1 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _e8m0(fan_in: str) -> LogUniformDistribution:
    """MXFP4 block scales log-uniform over 2**-5 to 2**1 times 1 / sqrt(fan_in)."""
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


# ---------------------------------------------------------------- a decoder layer's tensors
def _mixer(p: str, side: str) -> dict:
    return {
        f"{p}{side}_hc_norm": _w(
            f"The {side} side's hyper-connection RMSNorm weight (1 + w).", ("hc_dim",), _BF16, _OFFSET
        ),
        f"{p}{side}_hc_down": _w(
            f"The {side} side's mix-down weight [hc_lowrank, hc_dim], then its 4 block-inject rows, then 12 zero rows, "
            "in the kernels' 16 x 64 tiles.",
            ("hc_down_rows", "hc_dim"),
            _BF16,
            LeadingFiniteDistribution(filled="hc_lowrank + 4", dim=0),
        ),
        f"{p}{side}_hc_up": _w(
            f"The {side} side's mix-up weight, in the kernels' 16 x 64 tiles.",
            ("hc_dim", "hc_lowrank"),
            _BF16,
            LecunNormalDistribution(fan_in="hc_lowrank"),
        ),
    }


def _moe(p: str) -> dict:
    return {
        f"{p}router": _w(
            "The router's rows (one a routed expert), the shared expert's gate row, then 15 zero rows, in the kernels' "
            "16 x 64 tiles.",
            ("router_rows", "model_dim"),
            _BF16,
            LeadingFiniteDistribution(filled="n_experts", dim=0),
        ),
        f"{p}w13": _w(
            "Each expert's gate rows, then its up rows, each half's last inter_pad rows zero padding, MXFP4, the "
            "shared expert the last; aiter's (16, 16) shuffle.",
            ("n_experts", "gate_up_rows", "model_dim"),
            _FP4,
        ),
        f"{p}w13_scale": _w(
            "Per 1 x 32 block of w13, aiter's shuffle.",
            ("n_experts", "gate_up_rows", "model_blocks"),
            _E8M0,
            _e8m0("model_dim"),
        ),
        f"{p}w2": _w(
            "Each expert's down projection, its last inter_pad columns zero padding, MXFP4; aiter's (16, 16) shuffle.",
            ("n_experts", "model_dim", "inter_dim"),
            _FP4,
        ),
        f"{p}w2_scale": _w(
            "Per 1 x 32 block of w2, aiter's shuffle.",
            ("n_experts", "model_dim", "inter_blocks"),
            _E8M0,
            _e8m0("inter_dim"),
        ),
    }


def _fp8_linear(p: str, name: str, what: str, rows: str, cols: str, filled: str | None = None) -> dict:
    values = _FINITE if filled is None else LeadingFiniteDistribution(filled=filled, dim=0)
    return {
        f"{p}{name}": _w(
            f"{what}: FP8 E4M3 [{rows}, {cols}], aiter's (16, 16) shuffle.", (rows, cols), _FP8, values
        ),
        f"{p}{name}_scale": _w(f"{what}: each output row's float32 scale.", (rows,), _F32, _fp8_scale(cols)),
    }


def _gdn(p: str) -> dict:
    """A Gated DeltaNet layer's tensors; ``p`` its prefix in the call."""
    return {
        **_mixer(p, "attn"),
        **_fp8_linear(
            p,
            "in_proj",
            "in_proj_qkvz: q, k (key heads x 128), v, z (value heads x 128)",
            "gdn_in_rows",
            "model_dim",
        ),
        **_fp8_linear(
            p,
            "ba_proj",
            "in_proj_ba: b then a (a row a value head), zero rows after them",
            "gdn_ba_rows",
            "model_dim",
            "2 * gdn_v_heads",
        ),
        f"{p}conv_weight": _w(
            "Each convolution channel's 4 causal taps, the oldest input's first.", ("gdn_conv_dim", 4), _BF16
        ),
        f"{p}a_log": _w("Each value head's log decay scale A_log.", ("gdn_v_heads",), _F32),
        f"{p}dt_bias": _w("Each value head's dt bias.", ("gdn_v_heads",), _F32),
        f"{p}norm_weight": _w(
            "The gated RMSNorm's weight (over a head's 128, applied as is).", (128,), _F32, _SCALE
        ),
        **_fp8_linear(p, "out_proj", "out_proj", "model_dim", "gdn_v_dim"),
        f"{p}conv_state": _t(
            "Each state slot's last three convolution inputs, oldest first: SGLang's conv state.",
            ("n_slots", "gdn_conv_dim", 3),
            _BF16,
        ),
        f"{p}ssm_state": _t(
            "Each state slot's recurrent state [head, value, key] at its last committed token.",
            ("n_slots", "gdn_v_heads", 128, 128),
            _SSM,
            LecunNormalDistribution(fan_in=128),
        ),
        f"{p}inter_ssm": _state(
            "The verify scratch: request r's recurrent state after each of its tokens, row r.",
            ("n_scratch", "n_steps", "gdn_v_heads", 128, 128),
            DTypeSpec(same_as_tensor=f"{p}ssm_state"),
            SqnrBound(min_sqnr_db=30.0),
        ),
        f"{p}inter_conv": _state(
            "The verify scratch's convolution windows, as SGLang dedups them: row r's columns j .. j + 2 hold request "
            "r's last three convolution inputs after its token j (columns 0, 1: the state's last two).",
            ("n_scratch", "gdn_conv_dim", "window_cols"),
            _BF16,
            SqnrBound(min_sqnr_db=30.0),
        ),
        **_mixer(p, "mlp"),
        **_moe(p),
    }


def _qsa(p: str) -> dict:
    """A QSA (sparse full attention) layer's tensors; ``p`` its prefix in the call."""
    return {
        **_mixer(p, "attn"),
        **_fp8_linear(
            p,
            "qkv_proj",
            "qkv_proj: each query head's 256 then its 256 output-gate rows, then k, v (2 heads of 256)",
            "qkv_rows",
            "model_dim",
        ),
        **_fp8_linear(
            p,
            "index_qk_proj",
            "indexer.index_qk_proj: the 4 index query heads of 128, then the index key",
            640,
            "model_dim",
        ),
        f"{p}q_norm": _w("q_norm's weight (1 + w).", (256,), _BF16, _OFFSET),
        f"{p}k_norm": _w("k_norm's weight (1 + w).", (256,), _BF16, _OFFSET),
        f"{p}index_q_norm": _w("The indexer's q_layernorm weight (1 + w).", (128,), _BF16, _OFFSET),
        f"{p}index_k_norm": _w("The indexer's k_layernorm weight (1 + w).", (128,), _BF16, _OFFSET),
        **_fp8_linear(p, "o_proj", "o_proj", "model_dim", "attn_cols"),
        f"{p}k_cache": _state(
            "The layer's key pool: 2 heads of 256 a slot.",
            ("n_kv_slots", 2, 256),
            _BF16,
            SqnrBound(min_sqnr_db=40.0),
        ),
        f"{p}v_cache": _state(
            "The layer's value pool.", ("n_kv_slots", 2, 256), _BF16, SqnrBound(min_sqnr_db=40.0)
        ),
        f"{p}index_ring": _state(
            "Each request slot's ring of the raw index keys of its last ring tokens: row req * ring + p % ring for "
            "position p.",
            ("n_ring_rows", 1, 128),
            _BF16,
            SqnrBound(min_sqnr_db=30.0),
        ),
        f"{p}index_comp": _state(
            "The compressed index keys, one a 4-token group at the KV slot of the group's first token // 4.",
            ("n_comp", 1, 128),
            _BF16,
            SqnrBound(min_sqnr_db=30.0),
        ),
        **_mixer(p, "mlp"),
        **_moe(p),
    }


# the model's shapes: one value a scenario (Qwen3.8-Flash-Next's in the schema files; shrunk in the unit tests)
_MODEL_AXES = {
    "model_dim": axis("Hidden size: a residual stream's width.", 64, 8192, multiple_of=64),
    "hc_dim": derived_axis("The 4 hyper-connection residual streams of a row.", "4 * model_dim"),
    "hc_lowrank": axis("The hyper-connection mix's low rank.", 64, 1024, multiple_of=64),
    "hc_down_rows": derived_axis(
        "A mix-down weight's rows: the low rank, then a 16-row inject tile.", "hc_lowrank + 16"
    ),
    "n_experts": axis("Expert slots: the routed experts, then the shared expert.", 3, 1025),
    "router_rows": derived_axis(
        "The router's rows: a routed expert's each, the shared gate, 15 zero rows.", "n_experts + 15"
    ),
    "inter_dim": axis(
        "An expert's intermediate size as stored, padded to aiter's alignment.", 64, 8192, multiple_of=64
    ),
    "gate_up_rows": derived_axis("w13 rows: the gate half, then the up half.", "2 * inter_dim"),
    "model_blocks": derived_axis("w13 scale columns.", "model_dim // 32"),
    "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
}
_GDN_AXES = {
    "gdn_v_heads": axis("Gated DeltaNet value heads of 128.", 1, 256),
    "gdn_conv_dim": axis(
        "Gated DeltaNet convolution channels: q, k (key heads of 128), v.", 384, 65536, multiple_of=128
    ),
    "gdn_in_rows": derived_axis(
        "in_proj_qkvz's rows: the convolution's channels, then z.", "gdn_conv_dim + 128 * gdn_v_heads"
    ),
    "gdn_v_dim": derived_axis("The GDN output's width: out_proj's input.", "128 * gdn_v_heads"),
    "gdn_ba_rows": axis("in_proj_ba's rows, padded to aiter's GEMM.", 16, 1024, multiple_of=16),
}
_QSA_AXES = {
    "attn_cols": axis(
        "QSA query heads of 256: the attention output's width, o_proj's input.", 256, 16384, multiple_of=256
    ),
    "qkv_rows": derived_axis("qkv_proj's rows: a query head's 512, then k and v.", "2 * attn_cols + 1024"),
}
_GDN_CONSTRAINTS = ("gdn_ba_rows >= 2 * gdn_v_heads",)
# the router's rows fill whole 16-row tiles
_MODEL_CONSTRAINTS = ("(n_experts + 15) % 16 == 0",)


def gdn_names(p: str) -> tuple[str, ...]:
    """The call's names of a GDN layer's tensors at prefix ``p``, in the kernels' order."""
    return tuple(_gdn(p))


def qsa_names(p: str) -> tuple[str, ...]:
    """The call's names of a QSA layer's tensors at prefix ``p``, in the kernels' order."""
    return tuple(_qsa(p))


# ---------------------------------------------------------------- a step's tensors
def _batch(field: str, steps: str = "n_steps", qsa: bool = True, gdn: bool = True) -> VerifyBatchDistribution:
    # a launch with no QSA layer reads no KV slot: its requests' contexts drawn 8K long in a 1M-slot pool
    return VerifyBatchDistribution(
        field=field,
        requests="n_requests",
        steps=steps,
        context="max_context" if qsa else 8192,
        kv_slots="n_kv_slots" if qsa else 1 << 20,
        slots="n_req_slots",
        cache_slots="n_slots" if gdn else 1,
        ring="ring" if qsa else 4,
    )


def _step(*, verify: bool, gdn: bool, qsa: bool = True) -> dict:
    """The step's tensors a launch reads: every launch its rows' positions and its requests' slots; a QSA
    layer's the KV slots and the RoPE tables; a GDN layer's the state slots."""
    steps = "n_steps" if verify else "n_tokens // n_requests"

    def _batch_(field):
        return _batch(field, steps, qsa, gdn)

    out = {
        "positions": _t(
            "Each row's RoPE position: three MRoPE axes (text: equal), rows of a wider buffer."
            if verify
            else "Each row's position.",
            (3, "n_tokens") if verify else ("n_tokens",),
            _I64,
            _batch_("positions"),
        ),
        "req_pool_indices": _t(
            "Each request's distinct request slot.", ("n_requests",), _I64, _batch_("req_pool_indices")
        ),
    }
    if qsa:
        out |= {
            "out_cache_loc": _t(
                "Each row's KV slot, where its key, value and index key go.",
                ("n_tokens",),
                _I64,
                _batch_("out_cache_loc"),
            ),
            "req_to_token": _t(
                "Each request slot's KV slot per position (SGLang's paged request pool: a 4-token group's slots are 4 "
                "consecutive slots from a multiple of 4).",
                ("n_req_slots", "max_context"),
                _I32,
                _batch_("req_to_token"),
            ),
            "cos_sin": _t(
                "The RoPE table: the cos of the 32 frequencies, then their sin, a row a position.",
                ("max_positions", ROPE_DIM),
                _BF16,
            ),
            "rope_pos_ring": _state(
                "Each request slot's ring of the RoPE positions (3 axes) of its last ring index keys: row "
                "req * ring + p % ring for position p. The step's last QSA layer stores its rows' (every QSA layer "
                "does where the ring is wider than the step's rows plus 2, with the same values).",
                ("n_ring_rows", 3),
                _I64,
                _EXACT,
                _batch_("rope_positions"),
            ),
        }
    if verify:
        out["seq_lens"] = _t(
            "Each request's context length before this step: its first row's sequence position.",
            ("n_requests",),
            _I64,
            _batch_("seq_lens"),
        )
    if gdn:
        out["mamba_map"] = _t(
            "Each request slot's state slot (SGLang's req_index_to_mamba_index_mapping).",
            ("n_req_slots",),
            DTypeSpec(any_of=(DType.INT32, DType.INT64)),
            _batch_("cache_slots"),
        )
    return out


def _streams_in() -> dict:
    return {
        "h_in": _t(
            "The residual streams entering the launch's first layer: 4 a row.", ("n_tokens", "hc_dim"), _BF16
        ),
    }


def _streams_out(bound: float) -> dict:
    return {
        "h_out": TensorSpec(
            description="The residual streams leaving the launch's last layer.",
            shape=("n_tokens", "hc_dim"),
            dtype=_BF16,
            error_bounds=SqnrBound(min_sqnr_db=bound),
        ),
    }


def _final_mixer() -> dict:
    return {
        "final_hc_norm": _w("The model-level mixer's RMSNorm weight (1 + w).", ("hc_dim",), _BF16, _OFFSET),
        "final_hc_down": _w(
            "The model-level mixer's mix-down weight, then 16 zero rows, in the kernels' 16 x 64 tiles.",
            ("hc_down_rows", "hc_dim"),
            _BF16,
            LeadingFiniteDistribution(filled="hc_lowrank", dim=0),
        ),
        "final_hc_up": _w(
            "The model-level mixer's mix-up weight, in the kernels' 16 x 64 tiles.",
            ("hc_dim", "hc_lowrank"),
            _BF16,
            LecunNormalDistribution(fan_in="hc_lowrank"),
        ),
    }


def _hidden_out(bound: float) -> dict:
    return {
        "hidden": TensorSpec(
            description="The model-level mixer's output: the rows the lm_head reads.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            error_bounds=SqnrBound(min_sqnr_db=bound),
        )
    }


_POOL_AXES = {
    "n_slots": axis("State slots (SGLang's mamba pool).", 1, 1 << 20, is_var=True, any_size=True),
    "n_scratch": axis(
        "Rows of SGLang's verify scratch: request r's is row r.", 1, 1 << 16, is_var=True, any_size=True
    ),
    "n_req_slots": axis("Request slots (rows of req_to_token).", 1, 1 << 20, is_var=True, any_size=True),
    "max_context": axis("Positions a request slot holds.", 64, 1 << 22, is_var=True, any_size=True),
    "n_kv_slots": axis("KV pool slots.", 64, 1 << 31, multiple_of=64, is_var=True, any_size=True),
    "n_comp": axis(
        "Compressed index-key slots: one per 4 KV slots.", 16, 1 << 29, is_var=True, any_size=True
    ),
    "n_ring_rows": axis(
        "Rows of the index-key and RoPE-position rings.", 4, 1 << 23, is_var=True, any_size=True
    ),
    "max_positions": axis("Rows of the RoPE table.", 64, 1 << 22, is_var=True, any_size=True),
}
_RING = {
    "ring": attr(
        "Index-key ring slots a request (SGLang's 4; 8 with two groups).", 4, 8, default=4, param_name="ring"
    )
}


def _rows(steps):
    return {
        "n_requests": axis("Requests in the step.", 1, 2, is_var=True),
        "n_steps": steps,
        "n_tokens": axis("Rows: request r's tokens r * n_steps on.", 1, 8, is_var=True),
    }


_VERIFY_ROWS = {
    **_rows(axis("Tokens a request verifies.", STEPS, STEPS)),
    "window_cols": derived_axis("Columns of a deduplicated verify window row.", "n_steps + 2"),
}
_ROW_CONSTRAINTS = (
    "n_requests <= n_req_slots",
    # every KV slot's 4-token group has its compressed key, every request slot drawn its ring
    "4 * n_comp >= n_kv_slots",
    "n_ring_rows % ring == 0 and n_ring_rows >= n_req_slots * ring",
)
_CONSTRAINTS = (
    *_ROW_CONSTRAINTS,
    "n_tokens == n_requests * n_steps",
    "n_requests <= n_scratch",
    *_GDN_CONSTRAINTS,
    *_MODEL_CONSTRAINTS,
)


def _layouts(names, strided_positions=True) -> LayoutVariantsSpec:
    """The kernels' one layout: FP8 / MXFP4 weights in aiter's (16, 16) shuffle and their shuffled scales, as
    SGLang keeps them, and the bf16 matrices the spec packs in the kernels' 16 x 64 tiles."""
    layouts = {}
    for n in names:
        if n.endswith(("_hc_down", "_hc_up", "router", "ple_weight", "mtp_fc_embedding", "mtp_fc_hidden")):
            layouts[n] = _PACKED
        elif n.endswith(
            ("w13", "w2", "in_proj", "ba_proj", "out_proj", "qkv_proj", "index_qk_proj", "o_proj")
        ):
            layouts[n] = _SHUFFLED
        elif n.endswith(("w13_scale", "w2_scale")):
            layouts[n] = _SCALES
        elif n == "positions" and strided_positions:
            layouts[n] = StridedRows()
    if not layouts:
        return LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})
    w13 = next(n for n in names if n.endswith("w13"))

    def facts(shuffled: bool):
        return (LayoutFact(location="tensor_attr", name=f"{w13}.is_shuffled", expected_value=shuffled),)

    # row-major: not served (no kernel reads it); the variant a call is in is told by aiter's flag on w13
    return LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=facts(False)),
            "aiter_tiles": LayoutVariant(layouts=layouts, detect_facts=facts(True)),
        }
    )


_GDN3 = {**_gdn("gdn0_"), **_gdn("gdn1_"), **_gdn("gdn2_")}
LAYER_KINDS = {
    "qwen38_verify_entry": ("gdn",),
    "qwen38_verify_ple_layers": ("gdn", "gdn", "qsa"),
    "qwen38_verify_layers": ("gdn", "gdn", "gdn", "qsa"),
    "qwen38_verify_last_layers": ("gdn", "gdn", "gdn", "qsa"),
    "qwen38_mtp_draft": ("qsa",),
}
_COMPARE = CompareSpec(determinism=DeterminismLevel.BOUNDED)


def _contract(name, description, axes, attrs, inputs, outputs, reference, baseline, constraints=_CONSTRAINTS):
    strided = len(inputs["positions"].shape) == 2
    return OpContract(
        contract_id=f"{name}@1.0",
        description=description,
        op_type="qwen38_flash_next",
        axes=axes,
        attrs=attrs,
        constraints=constraints,
        inputs=inputs,
        outputs=outputs,
        layout_variants=_layouts([*inputs, *outputs], strided),
        compare=_COMPARE,
        reference=reference,
        baseline=baseline,
    )


_ENTRY_INPUTS = {
    "input_ids": _t("Each row's token.", ("n_tokens",), _I64, IntRangeDistribution(lo=0, hi="vocab - 1")),
    "embed_weight": _w("The token embedding.", ("vocab", "model_dim"), _BF16),
    "ngram_table": _w(
        "The PLE's n-gram embedding rows, FP8 E4M3 (every head's table).", ("ngram_rows", NGRAM_DIM), _FP8
    ),
    "ngram_scale": _w(
        "The n-gram table's scale.", (1,), _BF16, LogUniformDistribution(log2_lo=-6, log2_hi=-4)
    ),
    "ngram_meta": _w(
        "The n-gram hash: 3 layer multipliers, then 16 heads' vocabulary sizes, then their offsets in the table.",
        (NGRAM_META,),
        _I64,
        IntRangeDistribution(lo=1, hi="ngram_rows // 2"),
    ),
    "ngram_context": _t(
        "Each state slot's last two tokens before its context's end (SGLang's n-gram context).",
        ("n_slots", 2),
        _I64,
        IntRangeDistribution(lo=0, hi="vocab - 1"),
    ),
    "ngram_inter_context": _state(
        "The verify scratch's n-gram history: request r's last two tokens after each of its tokens, row r.",
        ("n_scratch", "n_steps", 2),
        _I64,
        _EXACT,
        IntRangeDistribution(lo=0, hi="vocab - 1"),
    ),
    **_step(verify=True, gdn=True, qsa=False),
    **_gdn("gdn0_"),
}
QWEN38_VERIFY_ENTRY = _contract(
    "qwen38_verify_entry",
    "A Qwen3.8-Flash-Next target verify's first launch, as SGLang's Qwen4-Exp runs it in a NEXTN verify step of "
    "R requests x 4 tokens: each row's token embedding broadcast to the 4 residual streams, the PLE's n-gram "
    "embedding of the row's token and its two before (from the state slot's n-gram context and the request's "
    "earlier rows; the history restarts after the end-of-sequence token), written to ple_embedding for the next "
    "launch, and decoder layer 0 (Gated DeltaNet) on the streams: h_out and its sums of squares. Each row's "
    "n-gram history goes to row r of ngram_inter_context, each token's GDN state and convolution window to row r "
    "of the layer's verify scratch.",
    {
        **_VERIFY_ROWS,
        **_MODEL_AXES,
        **_GDN_AXES,
        **{k: _POOL_AXES[k] for k in ("n_slots", "n_scratch", "n_req_slots")},
        "vocab": axis("Vocabulary rows.", 1, 1 << 20, is_var=True, any_size=True),
        "ngram_rows": axis(
            "Rows of the n-gram table (16 heads' tables: about 320M rows).",
            64,
            1 << 31,
            is_var=True,
            any_size=True,
        ),
    },
    {"eos_token_id": attr("The end-of-sequence token.", 248044, param_name="eos_token_id")},
    _ENTRY_INPUTS,
    {
        **_streams_out(30.0),
        "ple_embedding": TensorSpec(
            description="Each row's PLE n-gram embedding: the PLE's input in the next launch.",
            shape=("n_tokens", "model_dim"),
            dtype=_BF16,
            error_bounds=SqnrBound(min_sqnr_db=40.0),
        ),
    },
    VerifyEntryReference(),
    VerifyEntryBaseline(),
    constraints=(
        "n_tokens == n_requests * n_steps",
        "n_requests <= n_req_slots",
        "n_requests <= n_scratch",
        *_GDN_CONSTRAINTS,
        *_MODEL_CONSTRAINTS,
    ),
)

_PLE_INPUTS = {
    "ple_embedding": _t(
        "Each row's PLE n-gram embedding (the launch before wrote it).", ("n_tokens", "model_dim"), _BF16
    ),
    "ple_weight": _w(
        "The PLE's key_proj [10240, 2560], then value_proj [2560, 2560], in the kernels' 16 x 64 tiles.",
        ("ple_rows", "model_dim"),
        _BF16,
        LecunNormalDistribution(fan_in="model_dim"),
    ),
    "ple_norm_key": _w("The PLE's norm_key weight.", ("hc_dim",), _BF16, _OFFSET),
    "ple_norm_query": _w("The PLE's norm_query weight.", ("hc_dim",), _BF16, _OFFSET),
    "ple_norm_conv": _w("The PLE's norm_conv weight.", ("hc_dim",), _BF16, _OFFSET),
    "ple_conv_weight": _w(
        "The PLE's dilated short convolution: each channel's 4 taps.", ("hc_dim", 4), _BF16
    ),
    "ple_state": _t(
        "Each state slot's PLE short-convolution window (SGLang's short-conv state).",
        ("n_slots", "hc_dim", PLE_WINDOW),
        _BF16,
    ),
    "ple_inter_state": _state(
        "The verify scratch's PLE windows: request r's after each of its tokens, row r.",
        ("n_scratch", "n_steps", "hc_dim", PLE_WINDOW),
        _BF16,
        SqnrBound(min_sqnr_db=40.0),
    ),
}
QWEN38_VERIFY_PLE_LAYERS = _contract(
    "qwen38_verify_ple_layers",
    "A Qwen3.8-Flash-Next target verify's second launch: decoder layer 1's per-layer embedding (the PLE: key and "
    "value projections of ple_embedding, their norms and the dilated short convolution over the state slot's "
    "window and the request's earlier rows, folded into the residual streams; each token's window to row r of "
    "ple_inter_state), then decoder layers 1 and 2 (Gated DeltaNet) and 3 (QSA), as SGLang's Qwen4-Exp runs "
    "them in a NEXTN verify step.",
    {
        **_VERIFY_ROWS,
        **_MODEL_AXES,
        **_GDN_AXES,
        **_QSA_AXES,
        **_POOL_AXES,
        "ple_rows": derived_axis(
            "The PLE weight's rows: key_proj's, then value_proj's.", "hc_dim + model_dim"
        ),
    },
    _RING,
    {
        **_streams_in(),
        **_PLE_INPUTS,
        **_step(verify=True, gdn=True),
        **_gdn("gdn0_"),
        **_gdn("gdn1_"),
        **_qsa("qsa_"),
    },
    _streams_out(25.0),
    VerifyPleLayersReference(),
    VerifyPleLayersBaseline(),
)

QWEN38_VERIFY_LAYERS = _contract(
    "qwen38_verify_layers",
    "Three Qwen3.8-Flash-Next decoder layers of Gated DeltaNet, then one of QSA, in a target verify: SGLang's "
    "Qwen4-Exp layers 4k .. 4k + 3 (k = 1 .. 10) in a NEXTN verify step.",
    {**_VERIFY_ROWS, **_MODEL_AXES, **_GDN_AXES, **_QSA_AXES, **_POOL_AXES},
    _RING,
    {**_streams_in(), **_step(verify=True, gdn=True), **_GDN3, **_qsa("qsa_")},
    _streams_out(20.0),
    VerifyLayersReference(),
    VerifyLayersBaseline(),
)

QWEN38_VERIFY_LAST_LAYERS = _contract(
    "qwen38_verify_last_layers",
    "A Qwen3.8-Flash-Next target verify's last launch: layers 44 .. 46 (Gated DeltaNet) and 47 (QSA), then the "
    "model-level hyper-connection mixer: hidden, the rows the lm_head reads. Its QSA layer, the step's last, also "
    "stores each row's RoPE position in the request slot's ring.",
    {**_VERIFY_ROWS, **_MODEL_AXES, **_GDN_AXES, **_QSA_AXES, **_POOL_AXES},
    _RING,
    {
        **_streams_in(),
        **_step(verify=True, gdn=True),
        **_GDN3,
        **_qsa("qsa_"),
        **_final_mixer(),
    },
    {**_streams_out(20.0), **_hidden_out(20.0)},
    VerifyLastLayersReference(),
    VerifyLastLayersBaseline(),
)

_DRAFT_ROWS = {
    "n_requests": axis("Requests in the step.", 1, 2, is_var=True),
    "n_tokens": axis("Rows: a draft extend's 4 a request, a draft decode's 1.", 1, 8, is_var=True),
}
QWEN38_MTP_DRAFT = _contract(
    "qwen38_mtp_draft",
    "A Qwen3.8-Flash-Next MTP (NEXTN) draft step, as SGLang's Qwen4-Exp MTP draft model runs it: a draft extend "
    "(each request's 4 accepted rows) or a draft decode (each request's 1 row). The input fusion: fc_embedding of "
    "the RMSNorm'd token embedding (broadcast to the 4 streams) plus fc_hidden of each stream of hidden_in, the "
    "row RMSNorm'd over its 4 streams as one; then the draft's decoder layer (QSA, storing each row's RoPE position in the request slot's "
    "ring), and its hyper-connection mixer: hidden, the rows the draft lm_head reads. A request's rows are "
    "consecutive positions from its first row's.",
    {
        **_DRAFT_ROWS,
        **_MODEL_AXES,
        **_QSA_AXES,
        **{k: v for k, v in _POOL_AXES.items() if k not in ("n_slots", "n_scratch")},
        "vocab": axis("Vocabulary rows.", 1, 1 << 20, is_var=True, any_size=True),
    },
    _RING,
    {
        "input_ids": _t("Each row's token.", ("n_tokens",), _I64, IntRangeDistribution(lo=0, hi="vocab - 1")),
        "embed_weight": _w("The token embedding (the target's).", ("vocab", "model_dim"), _BF16),
        "hidden_in": _t(
            "Each row's residual streams: the target's, or the draft step's before.",
            ("n_tokens", "hc_dim"),
            _BF16,
        ),
        "mtp_norm_embedding": _w("pre_fc_norm_embedding's weight (1 + w).", ("model_dim",), _BF16, _OFFSET),
        "mtp_norm_hidden": _w("pre_fc_norm_hidden's weight (1 + w).", ("hc_dim",), _BF16, _OFFSET),
        "mtp_fc_embedding": _w(
            "fc_embedding, in the kernels' 16 x 64 tiles.",
            ("model_dim", "model_dim"),
            _BF16,
            LecunNormalDistribution(fan_in="model_dim"),
        ),
        "mtp_fc_hidden": _w(
            "fc_hidden, in the kernels' 16 x 64 tiles.",
            ("model_dim", "model_dim"),
            _BF16,
            LecunNormalDistribution(fan_in="model_dim"),
        ),
        **_step(verify=False, gdn=False),
        **_qsa("qsa_"),
        **_final_mixer(),
    },
    {
        "h_out": TensorSpec(
            description="The residual streams leaving the draft's layer: the next draft step's hidden_in.",
            shape=("n_tokens", "hc_dim"),
            dtype=_BF16,
            error_bounds=SqnrBound(min_sqnr_db=25.0),
        ),
        **_hidden_out(25.0),
    },
    MtpDraftReference(),
    MtpDraftBaseline(),
    constraints=(
        *_ROW_CONSTRAINTS,
        *_MODEL_CONSTRAINTS,
        "n_tokens == n_requests or n_tokens == 4 * n_requests",
    ),
)

QWEN38_DRAFT_HEAD = OpContract(
    contract_id="qwen38_draft_head@1.0",
    description=(
        "The MTP draft's lm_head on an FP8 copy of the vocabulary: logits[m, v] = sum_k hidden[m, k] * "
        "weight[v, k] * scale[v], in float32, hidden in bf16 and each vocabulary row in FP8 E4M3 at its own "
        "scale (|row|max / 448 of the bf16 lm_head)."
    ),
    op_type="qwen38_flash_next",
    axes={
        "n_tokens": axis("Rows: the draft step's.", 1, 8, is_var=True),
        "model_dim": axis("Hidden size.", 256, 8192, multiple_of=256),
        "vocab": axis("Vocabulary rows.", 16, 1 << 20, multiple_of=16),
    },
    inputs={
        "hidden": _t("The draft mixer's output rows.", ("n_tokens", "model_dim"), _BF16),
        "weight": _w("The lm_head rows, FP8 E4M3.", ("vocab", "model_dim"), _FP8),
        "scale": _w("Each row's float32 scale.", ("vocab",), _F32, _fp8_scale("model_dim")),
    },
    outputs={
        "logits": TensorSpec(
            description="The draft's logits.",
            shape=("n_tokens", "vocab"),
            dtype=_F32,
            error_bounds=SqnrBound(min_sqnr_db=60.0),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=_COMPARE,
    reference=DraftHeadReference(),
    baseline=DraftHeadBaseline(),
)

CONTRACTS = (
    QWEN38_VERIFY_ENTRY,
    QWEN38_VERIFY_PLE_LAYERS,
    QWEN38_VERIFY_LAYERS,
    QWEN38_VERIFY_LAST_LAYERS,
    QWEN38_MTP_DRAFT,
    QWEN38_DRAFT_HEAD,
)
