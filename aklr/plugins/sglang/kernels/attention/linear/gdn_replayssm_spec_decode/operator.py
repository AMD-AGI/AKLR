# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.kernels import sgl_kernel
from aklr.plugins.sglang.kernels.attention.linear.gdn_replayssm_spec_decode.baseline import (
    CommitGdnReplayssmCircularBaseline,
)
from aklr.plugins.sglang.kernels.attention.linear.gdn_replayssm_spec_decode.initializer import (
    CommitGdnReplayssmCircularInitializer,
)
from aklr.plugins.sglang.kernels.attention.linear.gdn_replayssm_spec_decode.reference import (
    CommitGdnReplayssmCircularReference,
)

BF16 = (torch.bfloat16,)
INDEX = (torch.int32, torch.int64)
INT32 = (torch.int32,)

layers = Axis(name="layers", description="GDN layers")
slots = Axis(
    name="slots", description="checkpoint slots: the requests' own and those their states are tracked in"
)
rows = Axis(name="rows", description="rows of the rings, as many as the server's pool has")
cursors = Axis(name="cursors", description="rows of the rings' cursors, which the server may size otherwise")
sequences = Axis(name="sequences", description="requests committed, padding among them")
v_heads = Axis(name="v_heads", description="value heads on this rank")
k_heads = Axis(name="k_heads", description="key heads on this rank: a divisor of v_heads")
ring_len = Axis(name="ring_len", description="records a ring holds, a power of two")
value_dim = Axis(name="value_dim", description="width of a value head")
key_dim = Axis(name="key_dim", description="width of a key head")

D_RING = (layers, rows, v_heads, ring_len, value_dim)
K_RING = (layers, rows, k_heads, ring_len, key_dim)


@sgl_kernel(
    target="sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode.commit_gdn_replayssm_circular",
    version="==1.0.0",
)
class CommitGdnReplayssmCircular(Operator):
    """sglang's commit of a verify step's GDN records, commit_gdn_replayssm_circular."""

    name = "sglang.commit_gdn_replayssm_circular@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "After a verify step of speculative decoding, the fold of every GDN layer's ring of records into"
            " its checkpoints, then the reset of the cursors of the rings folded. Request i, of state slot"
            " s = state_batch_indices[i] and ring row r = replay_indices[i], has n = write_pos[r] records,"
            " record t at ring position (cache_base[r] + t) mod ring_len: a log decay g, an update d and a"
            " key k, d and k each the sum of its cache and its residual cache, key head h // (v_heads /"
            " k_heads) for value head h. S_j is the [value, key] state after j records from the checkpoint"
            " S_0 of slot s: S_j = exp(g) S_(j-1) + d k^T. Where is_flush[r], slot s becomes S_min(n,"
            " ring_len), cache_base[r] becomes (cache_base[r] + n) mod ring_len, and write_pos[r] and"
            " is_flush[r] become 0. Where mamba_steps_to_track[i] and mamba_track_indices[i] are not"
            " negative, slot mamba_track_indices[i] becomes S_j, j = n - accept_lens[i] +"
            " mamba_steps_to_track[i] + 1 held to [0, min(n, ring_len)]. A request of state slot -1 is"
            " padding and changes nothing. Taken with the track tensors given, on tensors laid out as"
            " sglang's pools have them without unified memory; the function's way without the residual"
            " caches is not taken"
        ),
        inputs={
            "checkpoint_state": Tensor(
                shape=(layers, slots, v_heads, value_dim, key_dim),
                dtypes=BF16,
                description="the checkpoints, the value axis before the key's",
                mutable=True,
            ),
            "d_cache": Tensor(shape=D_RING, dtypes=BF16, description="the rings' updates"),
            "k_cache": Tensor(shape=K_RING, dtypes=BF16, description="the rings' keys"),
            "g_cache": Tensor(
                shape=(layers, rows, v_heads, ring_len),
                dtypes=(torch.float32,),
                description="the rings' log decays",
            ),
            "d_residual_cache": Tensor(
                shape=D_RING, dtypes=BF16, description="what d_cache's rounding left of the updates"
            ),
            "k_residual_cache": Tensor(
                shape=K_RING, dtypes=BF16, description="what k_cache's rounding left of the keys"
            ),
            "state_batch_indices": Tensor(
                shape=(sequences,), dtypes=INDEX, description="each request's checkpoint slot; -1 for padding"
            ),
            "replay_indices": Tensor(
                shape=(sequences,),
                dtypes=INDEX,
                description="each request's row of the rings and of the cursors",
            ),
            "write_pos": Tensor(
                shape=(cursors,),
                dtypes=INT32,
                description="records in each ring, the step's accepted tokens among them",
                mutable=True,
            ),
            "cache_base": Tensor(
                shape=(cursors,), dtypes=INT32, description="where each ring's first record is", mutable=True
            ),
            "is_flush": Tensor(
                shape=(cursors,), dtypes=(torch.int8,), description="whether each ring folds", mutable=True
            ),
            "accept_lens": Tensor(
                shape=(sequences,), dtypes=INT32, description="tokens the step accepted of each request"
            ),
            "mamba_track_indices": Tensor(
                shape=(sequences,),
                dtypes=(torch.int64,),
                description="the slot each request's state is tracked in: taken only given",
                optional=True,
            ),
            "mamba_steps_to_track": Tensor(
                shape=(sequences,),
                dtypes=INDEX,
                description="the accepted token whose state is tracked, or -1: taken only given",
                optional=True,
            ),
            "null_block_id": Scalar(
                type=int, values=(-1,), description="the state slot of padding", optional=True, default=-1
            ),
        },
        outputs={},
    )

    reference = CommitGdnReplayssmCircularReference
    baseline = CommitGdnReplayssmCircularBaseline
    initializer = CommitGdnReplayssmCircularInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the track tensors given and null_block_id not None, the
        heads and the ring's length as the axes say, and each tensor's layout: the rings contiguous, a
        checkpoint slot's [value, key] contiguous, the indices and cursors one after another.
        """
        track = ("mamba_track_indices", "mamba_steps_to_track")
        given = all(call[name] is not None for name in (*track, "null_block_id"))
        if not super().supports(call) or not given:
            return False
        sizes = cls.axis_sizes(call)
        rings = ("d_cache", "k_cache", "g_cache", "d_residual_cache", "k_residual_cache")
        cursors = ("write_pos", "cache_base", "is_flush")
        by_request = ("state_batch_indices", "replay_indices", "accept_lens", *track)
        checkpoint = call["checkpoint_state"]
        return (
            sizes["v_heads"] % sizes["k_heads"] == 0
            and sizes["ring_len"] & (sizes["ring_len"] - 1) == 0
            and all(call[name].is_contiguous() for name in rings)
            and checkpoint.stride()[2:] == (sizes["value_dim"] * sizes["key_dim"], sizes["key_dim"], 1)
            and all(call[name].stride(0) == 1 for name in (*cursors, *by_request))
        )
