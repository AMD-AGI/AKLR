# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's sliding-window metadata of its KV cache groups, and their token-to-request map, in one launch
(vLLM's ``swa_decode_meta``).

Before each FULL replay of the DSpark draft, vLLM builds the attention metadata of the draft's KV cache groups (three
for DeepSeek-V4.1-Flash, a group a layer) one after the other: ``DeepseekV41ROCMAiterSparseSWAMetadataBuilder.build``
takes ``swa_decode_meta.build`` for a decode batch of up to 32 rows on gfx942/gfx950 with ``--monokernel``, which
launches ``_decode_swa_meta_kernel`` once a group, and the first group's map from tokens to requests is one more
launch (``compute_token_to_req_indices``, which the later groups' metadata reuses). The route holds those launches
back while the groups' builds run (the metadata objects hold views of the builders' persistent buffers, filled in by
the launches) and makes them one at the end of the last group's build (``kernels.swa_meta``).

The routes: ``swa_decode_meta.build`` of a draft group marks its build, and the build's ``compute_token_to_req_indices``
and ``launch`` calls are held while it is marked; after the last group's build the held calls launch at once. What is
held runs as vLLM runs it, in vLLM's order, as soon as something else would come between: a group's build that leaves
the batch to the rest of vLLM's build (that one reads the map), a call out of the groups' order, a build that raises.
Every other build (the target's, a causal one, one inside a CUDA graph capture) is vLLM's. So is a shape (the groups,
the rows, the window's width) whose first launch did not leave every byte as vLLM's launches do
(``checks.same_writes``, on that step's own inputs).

``AKLR_DISABLE=deepseek_v41_draft_swa_meta@1.0`` turns the routes off."""

from __future__ import annotations

import weakref

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.draft_prep.checks import same_writes, verdict
from aklr.plugins.vllm.models.deepseek_v41.draft_prep.speculators import draft_speculators

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the routes by
ROUTE_ID = "deepseek_v41_draft_swa_meta@1.0"
_VERSIONS = ("0.35.0",)
_GROUP = "deepseek_v41.draft_swa_meta"
_META = "vllm.models.deepseek_v41.amd.ops.swa_decode_meta"
# by metadata builder: (its group among a DeepSeek-V4.1 DSpark speculator's draft groups, of how many), or None
_GROUPS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# the calls held back, in order: ("map", compute_token_to_req_indices' arguments), ("launch", launch's)
_HELD: list[tuple[str, tuple]] = []
# the draft group whose build runs, while its calls are held
_BUILDING: list[int | None] = [None]


def _draft_group(builder) -> tuple[int, int] | None:
    if builder not in _GROUPS:
        from vllm.v1.worker.utils import groups_with_metadata_builders

        for spec in draft_speculators():
            builders = [
                group.get_metadata_builder()
                for gid in spec.draft_kv_cache_group_ids
                for group in groups_with_metadata_builders(spec.attn_groups[gid])
            ]
            for i, each in enumerate(builders):
                _GROUPS[each] = (i, len(builders))
        _GROUPS.setdefault(builder, None)
    return _GROUPS[builder]


def _held_launches() -> int:
    return sum(kind == "launch" for kind, _ in _HELD)


def _release() -> None:
    """Run the held calls as vLLM does, in their order."""
    held = list(_HELD)
    _HELD.clear()
    for kind, args in held:
        original(_token_to_req if kind == "map" else _launch)(*args)


def _one_step(token: tuple, launches: list[tuple]) -> bool:
    """Whether ``launches`` are the DSpark draft block's of one batch, each reading ``token``'s map, with vLLM's
    dtypes."""
    query_start_loc, out, _, num_map_tokens = token
    first = launches[0]
    if query_start_loc.dtype != torch.int32 or out.dtype != torch.int32:
        return False
    for launch in launches:
        slot_mapping, is_valid, indices, lens, ragged, indptr, qsl, seq_lens, token_to_req, block_table = (
            launch[:10]
        )
        if (
            not launch[14]
            or qsl is not query_start_loc
            or seq_lens is not first[7]
            or launch[11:13] != first[11:13]
            or indices.shape[-1] != first[2].shape[-1]
            or token_to_req.data_ptr() != out.data_ptr()
            or launch[11] > num_map_tokens
            or slot_mapping.dtype != torch.int64
            or is_valid.dtype != torch.bool
            or any(t.dtype != torch.int32 for t in (indices, lens, ragged, indptr, seq_lens, block_table))
        ):
            return False
    return True


def _launch_held() -> None:
    """The held calls, in one launch where every byte of the shape's first was vLLM's, else as vLLM runs them."""
    from aklr.plugins.vllm.models.deepseek_v41.draft_prep import kernels

    held = list(_HELD)
    _HELD.clear()
    token, launches = held[0][1], [args for _, args in held[1:]]
    if not _one_step(token, launches):
        _HELD.extend(held)
        _release()
        return
    outputs = [token[1]] + [t for launch in launches for t in launch[1:6]]

    def vllms() -> None:
        _HELD.extend(held)
        _release()

    def ours() -> None:
        kernels.swa_meta(token, launches)

    key = ("deepseek_v41_draft_swa_meta", len(launches), launches[0][11], launches[0][2].shape[-1])
    if verdict(key, lambda: same_writes(outputs, vllms, ours), "DSpark draft SWA metadata in one launch"):
        ours()
    else:
        vllms()


@vllm_route(
    "vllm.models.deepseek_v41.amd.rocm.DeepseekV41ROCMAiterSparseSWAMetadataBuilder.build",
    f"{_META}.build",
    versions=_VERSIONS,
    group=_GROUP,
)
def _build(builder, common_prefix_len, cam, fast_build, replay_start, metadata_cls):
    if ROUTE_ID in env.disabled_contracts():
        _release()
        return FallbackReason.DISABLED
    found = None if cam.causal or torch.cuda.is_current_stream_capturing() else _draft_group(builder)
    # group k's build follows the first group's map and the launches of groups 0 .. k - 1
    if found is None or found[1] < 2 or len(_HELD) != (found[0] and found[0] + 1):
        # not the next group's build: what was held runs first, then this build is the first group's or vLLM's
        _release()
        if found is None or found[1] < 2 or found[0] != 0:
            return FallbackReason.OUT_OF_CONTRACT
    group, groups = found
    _BUILDING[0] = group
    try:
        out = original(_build)(builder, common_prefix_len, cam, fast_build, replay_start, metadata_cls)
    except BaseException:
        _release()
        raise
    finally:
        _BUILDING[0] = None
    if out is None or _held_launches() != group + 1:
        # the batch takes the rest of vLLM's build (which reads the map), or the build launched otherwise
        _release()
    elif group == groups - 1:
        _launch_held()
    return out


@vllm_route(
    "vllm.v1.attention.backend.CommonAttentionMetadata.token_to_req_indices",
    "vllm.v1.attention.ops.metadata.compute_token_to_req_indices",
    versions=_VERSIONS,
    group=_GROUP,
)
def _token_to_req(query_start_loc, out, num_mapped_tokens, num_tokens):
    if _BUILDING[0] != 0 or _HELD:
        _release()
        return FallbackReason.OUT_OF_CONTRACT
    _HELD.append(("map", (query_start_loc, out, num_mapped_tokens, num_tokens)))
    return out[:num_tokens]


@vllm_route(f"{_META}.build", f"{_META}.launch", versions=_VERSIONS, group=_GROUP)
def _launch(
    slot_mapping,
    is_valid,
    indices,
    lens,
    ragged,
    indptr,
    query_start_loc,
    seq_lens,
    token_to_req,
    block_table,
    replay_start,
    num_tokens,
    window_size,
    block_size,
    noncausal=False,
):
    group = _BUILDING[0]
    if group is None or not noncausal or not _HELD or _HELD[0][0] != "map" or _held_launches() != group:
        _release()
        return FallbackReason.OUT_OF_CONTRACT
    _HELD.append(
        (
            "launch",
            (
                slot_mapping,
                is_valid,
                indices,
                lens,
                ragged,
                indptr,
                query_start_loc,
                seq_lens,
                token_to_req,
                block_table,
                replay_start,
                num_tokens,
                window_size,
                block_size,
                noncausal,
            ),
        )
    )
    return None
