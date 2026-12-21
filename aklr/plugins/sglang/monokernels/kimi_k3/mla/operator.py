# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 MLA layer's attention on one rank in a target-verify step, from the stream entering the layer
to o_proj's input: one operator for the model's MLA layers, whichever rows of the bank they read and however
long the requests' KV is.
"""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.monokernels.kimi_k3.mla.baseline import KimiK3MlaBaseline
from aklr.plugins.sglang.monokernels.kimi_k3.mla.initializer import KimiK3MlaInitializer
from aklr.plugins.sglang.monokernels.kimi_k3.mla.reference import KimiK3MlaReference

BF16 = (torch.bfloat16,)
UINT8 = (torch.uint8,)
INT32 = (torch.int32,)
INT64 = (torch.int64,)

rows = Axis(name="rows", description="tokens of the step, a row each: a request's together, in order")
d_model = Axis(name="d_model", description="values of the stream's row: 7168")
bank_rows = Axis(name="bank_rows", description="rows of the bank a token has, one a block of 12 layers: 8")
one = Axis(name="one", description="1, as sglang shapes the tensor")
d_latent = Axis(
    name="d_latent", description="outputs of fused_qkv_a_proj_with_mqa: q_rank + d_kv, 2112 of 1536 + 576"
)
q_rank = Axis(name="q_rank", description="values of a token's query latent: 1536")
kv_rank = Axis(name="kv_rank", description="values of the part of a KV entry a value is made of: 512")
d_q = Axis(name="d_q", description="values of this rank's heads' queries: heads * (d_nope + 64), 2304")
heads = Axis(name="heads", description="heads on this rank: 12 of 96")
d_nope = Axis(name="d_nope", description="values of a head's query that w_kc absorbs: 128 of its 192")
d_v = Axis(name="d_v", description="values of a head's output: 128")
d_proj = Axis(name="d_proj", description="values of this rank's heads' outputs: heads * d_v, 1536 of 12288")
slots = Axis(name="slots", description="entries of the layer's KV cache, a token each, and the padding one")
d_kv = Axis(name="d_kv", description="bytes of a KV entry: kv_rank and the 64 left unrotated, 576 in fp8")
bounds = Axis(name="bounds", description="requests of the step, and 1")
kv = Axis(name="kv", description="entries kv_indices has room for: the requests' at the least")


def _every(what: str) -> str:
    return f"{what}; the same on every rank"


def _own(what: str) -> str:
    return f"{what}; this rank's shard"


def _norm(axis: Axis, of: str) -> Tensor:
    return Tensor(shape=(axis,), dtypes=BF16, description=_every(f"{of}'s weight"))


# the inputs in the order of the function, the tensors sglang's own, as it holds them
INPUTS: dict[str, Tensor | Scalar] = {
    "prefix": Tensor(
        shape=(rows, d_model),
        dtypes=BF16,
        description=_every("the stream entering the layer: the layer before's output, whole"),
    ),
    "bank": Tensor(
        shape=(rows, bank_rows, d_model),
        dtypes=BF16,
        description=_every(
            "each token's bank: the embedding, then the stream at the start of each block of layers,"
            " n_blocks rows so far; the rows past are unset; not written, an MLA layer starts no block"
        ),
    ),
    "n_blocks": Scalar(type=int, values=tuple(range(1, 9)), description="rows of the bank that are set"),
    "res_proj_weight": Tensor(
        shape=(one, d_model),
        dtypes=BF16,
        description=_every("the projection that scores a row of the attention-side read"),
    ),
    "res_norm_weight": _norm(d_model, "the RMSNorm before that projection"),
    "in_norm_weight": _norm(d_model, "input_layernorm"),
    "qkv_a_weight": Tensor(
        shape=(d_latent, d_model),
        dtypes=BF16,
        description=_every(
            "fused_qkv_a_proj_with_mqa: the rows of the query latent (q_rank), then of the KV entry (d_kv)"
        ),
    ),
    "q_a_norm_weight": _norm(q_rank, "q_a_layernorm"),
    "kv_a_norm_weight": _norm(kv_rank, "kv_a_layernorm"),
    "q_b_weight": Tensor(
        shape=(d_q, q_rank),
        dtypes=BF16,
        description=_own("q_b_proj: a head's d_nope rows that w_kc absorbs, then its d_kv - kv_rank others"),
    ),
    "w_kc": Tensor(
        shape=(heads, d_nope, kv_rank),
        dtypes=BF16,
        description=_own(
            "kv_b_proj's rows of K, [head, value of the query, latent], as sglang holds it after the"
            " weights' loading: a view, the latent's stride the longer"
        ),
    ),
    "w_vc": Tensor(
        shape=(heads, kv_rank, d_v),
        dtypes=BF16,
        description=_own(
            "kv_b_proj's rows of V, [head, latent, value of the output], as sglang holds it after the"
            " weights' loading: a view, the latent's stride 1"
        ),
    ),
    "g_weight": Tensor(shape=(d_proj, d_model), dtypes=BF16, description=_own("g_proj, the output gate's")),
    "kv_cache": Tensor(
        shape=(slots, one, d_kv),
        dtypes=UINT8,
        mutable=True,
        description=_every(
            "the layer's KV cache, each byte an fp8 (E4M3) value, no scale: the entries at out_cache_loc"
            " are written; entry 0, sglang's padding entry, holds anything and may be zeroed; the rest is"
            " left"
        ),
    ),
    "out_cache_loc": Tensor(
        shape=(rows,),
        dtypes=INT64,
        description="each token's entry of kv_cache, where its own is written: the last of its request's",
    ),
    "kv_indptr": Tensor(
        shape=(bounds,),
        dtypes=INT32,
        description="where each request's entries start in kv_indices, and where the last's end: from 0 up",
    ),
    "kv_indices": Tensor(
        shape=(kv,),
        dtypes=INT32,
        description=(
            "each request's entries of kv_cache, in its tokens' order, the requests one after another up to"
            " kv_indptr's last: a request's last are its tokens of the step, the same as out_cache_loc has;"
            " past kv_indptr's last it holds anything, as sglang's buffer does in a CUDA graph's replay"
        ),
    ),
}

# the inputs sglang sizes by its server: the KV cache, and the buffer the requests' entries are listed in
SIZED_BY_SERVER = ("kv_cache", "kv_indices")


def _key_but_size(tensor: torch.Tensor) -> tuple[Any, ...]:
    """What of a tensor sized by the server goes into a fingerprint: not its first axis's size."""
    return (tensor.dtype, tensor.device, tensor.dim(), tensor.shape[1:], tensor.is_contiguous())


def _packed(name: str, tensor: torch.Tensor) -> bool:
    """Whether the tensor is contiguous where it is read by its address: the bank's row of a token, w_kc
    and w_vc in the memory sglang holds them in, any other tensor whole.
    """
    if name == "bank":
        return tensor[:1, :1].is_contiguous()
    return (tensor.transpose(1, 2) if name in ("w_kc", "w_vc") else tensor).is_contiguous()


CORE = Tensor(
    shape=(rows, d_proj),
    dtypes=BF16,
    mutable=True,
    description=_own("the attention's output before o_proj, this rank's heads'"),
)

DESCRIPTION = (
    "The attention of one of Kimi-K3's MLA (full attention) layers on one rank of a TP group without DCP, in"
    " a target-verify step over an fp8 KV cache, from the stream prefix entering the layer to o_proj's input"
    " core. The rows are the requests' tokens, each request the same count of them, in order. The"
    " attention-side attention-residual read: of bank's first n_blocks rows and prefix, a row r scored (r ."
    " (res_norm_weight * res_proj_weight)) * rsqrt(mean(r^2) + eps), the rows mixed by the softmax of their"
    " scores, and x = RMSNorm(mix) * in_norm_weight in bf16. x @ qkv_a_weight^T in bf16 gives, side by side,"
    " the query latent (q_rank), k_nope (kv_rank) and k_rope (d_kv - kv_rank). q = (RMSNorm(query latent) *"
    " q_a_norm_weight) @ q_b_weight^T in bf16, a head's d_nope + (d_kv - kv_rank) values together: its"
    " first d_nope, q_nope, are absorbed, q_nope @ w_kc [d_nope, kv_rank] of the head, in bf16, and with"
    " the others behind them are the head's query, d_kv values. A token's KV entry is RMSNorm(k_nope) *"
    " kv_a_norm_weight, then k_rope as it is, both in bf16, cast to fp8 and written to kv_cache at the"
    " token's out_cache_loc. Then each token attends to its request's entries, kv_indices from the"
    " request's kv_indptr to the next, but for those of the request's tokens after it: the score of an entry"
    " is its query . the entry's d_kv values * (d_nope + d_kv - kv_rank)^-0.5, and o is the softmax of the"
    " scores over the entries' first kv_rank values, in bf16, for each head. core = (o @ w_vc [kv_rank, d_v]"
    " of the head, in bf16, the heads side by side) * sigmoid(x @ g_weight^T in bf16), in bf16. Every"
    " RMSNorm's eps is 1e-5. No position is rotated in: the model's MLA has none. The bank is not written."
)


class KimiK3Mla(Operator):
    """A Kimi-K3 MLA layer's attention on one rank in a target-verify step, up to o_proj's input."""

    name = "sglang.kimi_k3_mla@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(description=DESCRIPTION, inputs=INPUTS, outputs={"core": CORE})
    reference = KimiK3MlaReference
    baseline = KimiK3MlaBaseline
    initializer = KimiK3MlaInitializer

    @classmethod
    def fingerprint(cls, call: dict[str, Any]) -> tuple[Any, ...]:
        """As Operator's, the KV cache and kv_indices (SIZED_BY_SERVER) by what is not their size."""
        keys = {
            name: _key_but_size(call[name])
            for name in SIZED_BY_SERVER
            if isinstance(call.get(name), torch.Tensor)
        }
        return super().fingerprint(call | keys)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the rows are the requests' tokens, the same count each, the projections are
        of the heads' and the latents' sizes, the bank has the rows the layer reads, and each tensor is
        contiguous where it is read by its address (_packed).
        """
        if not super().supports(call):
            return False
        n = cls.axis_sizes(call)
        d_rope = n["d_kv"] - n["kv_rank"]
        return (
            n["one"] == 1
            and n["bounds"] > 1
            and n["rows"] % (n["bounds"] - 1) == 0
            and n["d_latent"] == n["q_rank"] + n["d_kv"]
            and n["d_q"] == n["heads"] * (n["d_nope"] + d_rope)
            and n["d_proj"] == n["heads"] * n["d_v"]
            and call["n_blocks"] <= n["bank_rows"]
            and all(_packed(name, call[name]) for name, arg in INPUTS.items() if isinstance(arg, Tensor))
        )
