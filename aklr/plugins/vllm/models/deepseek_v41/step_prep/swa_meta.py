# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sliding-window metadata of a model's KV cache groups, and their token-to-request map, in one launch (vLLM's
``swa_decode_meta``): the DSpark draft's three groups before its replay, the target's four before its own.

Before each FULL replay vLLM builds the attention metadata of the model's KV cache groups one after the other. A SWA
group's ``DeepseekV41ROCMAiterSparseSWAMetadataBuilder.build`` takes ``swa_decode_meta.build`` for a decode batch of
up to 32 rows (its ``MAX_ROWS``) on gfx942/gfx950 with ``--monokernel``, which launches ``_decode_swa_meta_kernel``
once a group (causal for the target, the draft block for the draft), and the first group's map from tokens to
requests is one more launch (``compute_token_to_req_indices``, which the later groups' metadata reuses, the target's
other builders' too). A batch of more rows takes the rest of the build, eight launches a group. The routes hold the
launches back while the groups' builds run (the metadata objects hold views of the builders' persistent buffers,
filled in by the launches) and make them one at the end of the last group's build (``kernels.swa_meta``). A decode
batch of 33 to ``ROWS`` rows takes ``swa_decode_meta.build`` too, its ``MAX_ROWS`` raised for the call: what vLLM
writes for it is what the rest of the build writes (``kernels.unfused_swa_meta``), which the one launch is compared
with, and which runs wherever the launch does not.

The routes: ``swa_decode_meta.build`` of a group marks its build, and the build's ``compute_token_to_req_indices``
and ``launch`` calls are held while it is marked; after the last group's build the held calls launch at once. What is
held runs as vLLM runs it, in vLLM's order, as soon as something else would come between: a group's build that leaves
the batch to the rest of vLLM's build (that one reads the map), a call out of the groups' order, a build that raises.
Every other build is vLLM's: the target's where another builder's build comes between its SWA groups' (it could read
the map), a draft group's causal one, one inside a CUDA graph capture. So is a shape (causal or not, the groups, the
rows, the window's width) whose first launch did not leave every byte as vLLM's calls do (``checks.same_writes``, on
that step's own inputs). Over vLLM's rows the ragged entries past the last row's end are not compared: the rest of
the build copies them from a tensor it never fills, ``swa_decode_meta``'s launch leaves them as they are (as at up to
32 rows), and the attention kernels read the ragged rows up to their ends.

``AKLR_DISABLE`` turns the routes off with ``ROUTE_ID`` for the draft, with ``TARGET_ROUTE_ID`` for the target, and
with ``ROWS_ROUTE_ID`` for batches over vLLM's rows."""

from __future__ import annotations

import importlib
import weakref
from collections.abc import Callable
from typing import NamedTuple

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.step_prep.checks import same_writes, verdict
from aklr.plugins.vllm.models.deepseek_v41.step_prep.speculators import draft_speculators

__all__ = ["ROUTE_ID", "ROWS", "ROWS_ROUTE_ID", "TARGET_ROUTE_ID"]

# what AKLR_DISABLE names the routes by: the draft's groups, the target's, batches over vLLM's rows
ROUTE_ID = "deepseek_v41_draft_swa_meta@1.0"
TARGET_ROUTE_ID = "deepseek_v41_target_swa_meta@1.0"
ROWS_ROUTE_ID = "deepseek_v41_swa_meta_rows@1.0"
# the most rows of a batch that takes swa_decode_meta.build with its MAX_ROWS raised
ROWS = 512
_VERSIONS = ("0.35.0",)
_GROUP = "deepseek_v41.swa_meta"
_META = "vllm.models.deepseek_v41.amd.ops.swa_decode_meta"


class _Group(NamedTuple):
    """A SWA metadata builder's group: its place among a model's SWA groups, of how many, and whether the model is
    the target (causal) or the DSpark draft (the draft block)."""

    index: int
    count: int
    causal: bool


class _Building(NamedTuple):
    """The group whose build runs, and swa_decode_meta's MAX_ROWS (vLLM's) outside the build."""

    index: int
    causal: bool
    rows: int


# by metadata builder: its _Group, or None
_GROUPS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# the calls held back, in order: ("map", compute_token_to_req_indices' arguments), ("launch", launch's, whether the
# batch is over vLLM's rows)
_HELD: list[tuple] = []
# the group whose build runs, while its calls are held
_BUILDING: list[_Building | None] = [None]


def _group(builder) -> _Group | None:
    if builder not in _GROUPS:
        from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterSparseSWAMetadataBuilder
        from vllm.v1.worker.utils import groups_with_metadata_builders

        for spec in draft_speculators():
            draft = [
                group.get_metadata_builder()
                for gid in spec.draft_kv_cache_group_ids
                for group in groups_with_metadata_builders(spec.attn_groups[gid])
            ]
            for i, each in enumerate(draft):
                _GROUPS[each] = _Group(i, len(draft), False)
            # the target's builders in build_attn_metadata's order: its SWA groups are taken where nothing else is
            # built between them
            target = [
                group.get_metadata_builder()
                for groups in spec.target_attn_groups
                for group in groups_with_metadata_builders(groups)
            ]
            places = [
                i
                for i, each in enumerate(target)
                if isinstance(each, DeepseekV41ROCMAiterSparseSWAMetadataBuilder)
            ]
            if places and places[-1] - places[0] == len(places) - 1:
                for i, place in enumerate(places):
                    _GROUPS[target[place]] = _Group(i, len(places), True)
        _GROUPS.setdefault(builder, None)
    return _GROUPS[builder]


def _held_launches() -> int:
    return sum(entry[0] == "launch" for entry in _HELD)


def _unfused(launch: tuple) -> None:
    from aklr.plugins.vllm.models.deepseek_v41.step_prep import kernels

    kernels.unfused_swa_meta(launch)


def _release() -> None:
    """Run the held calls as vLLM does, in their order: a launch over vLLM's rows as the rest of its build writes."""
    held = list(_HELD)
    _HELD.clear()
    for entry in held:
        if entry[0] == "map":
            original(_token_to_req)(*entry[1])
        elif entry[2]:
            _unfused(entry[1])
        else:
            original(_launch)(*entry[1])


def _one_step(token: tuple, launches: list[tuple]) -> bool:
    """Whether ``launches`` are a model's groups' of one batch, all causal or all the draft block's, each reading
    ``token``'s map, with vLLM's dtypes."""
    query_start_loc, out, _, num_map_tokens = token
    first = launches[0]
    if query_start_loc.dtype != torch.int32 or out.dtype != torch.int32:
        return False
    for launch in launches:
        (
            slot_mapping,
            is_valid,
            indices,
            lens,
            ragged,
            indptr,
            qsl,
            seq_lens,
            token_to_req,
            block_table,
            replay,
        ) = launch[:11]
        if (
            launch[14] != first[14]
            or qsl is not query_start_loc
            or seq_lens is not first[7]
            or launch[11:13] != first[11:13]
            or indices.shape[-1] != first[2].shape[-1]
            or token_to_req.data_ptr() != out.data_ptr()
            or launch[11] > num_map_tokens
            or slot_mapping.dtype != torch.int64
            or is_valid.dtype != torch.bool
            or any(
                t.dtype != torch.int32 for t in (indices, lens, ragged, indptr, seq_lens, block_table, replay)
            )
        ):
            return False
    return True


def _up_to_the_ends(num_tokens: int) -> Callable[[list[torch.Tensor]], list[torch.Tensor]]:
    """What of a run's outputs (the map's bytes, then each group's is_valid, indices, lens, ragged, indptr) a batch
    over vLLM's rows compares: all, but a group's ragged entries only up to its last row's end."""

    def compared(outputs: list[torch.Tensor]) -> list[torch.Tensor]:
        kept = list(outputs)
        for ragged in range(4, len(outputs), 5):
            rows = kept[ragged].view(torch.int32)
            end = int(kept[ragged + 1].view(torch.int32)[num_tokens])
            kept[ragged] = rows[: min(max(end, 0), rows.numel())]
        return kept

    return compared


def _launch_held() -> None:
    """The held calls, in one launch where every byte of the shape's first was vLLM's, else as vLLM runs them."""
    from aklr.plugins.vllm.models.deepseek_v41.step_prep import kernels

    held = list(_HELD)
    _HELD.clear()
    token, launches, over = held[0][1], [entry[1] for entry in held[1:]], held[-1][2]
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

    first = launches[0]
    key = ("deepseek_v41_swa_meta", first[14], len(launches), first[11], first[2].shape[-1])
    compared = _up_to_the_ends(first[11]) if over else None
    if verdict(
        key, lambda: same_writes(outputs, vllms, ours, compared), "DeepSeek-V4.1 SWA metadata in one launch"
    ):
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
    found = None if torch.cuda.is_current_stream_capturing() else _group(builder)
    disabled = env.disabled_contracts()
    if found is not None and (TARGET_ROUTE_ID if found.causal else ROUTE_ID) in disabled:
        _release()
        return FallbackReason.DISABLED
    if found is not None and (not isinstance(cam.causal, bool) or cam.causal != found.causal):
        found = None
    # group k's build follows the first group's map and the launches of groups 0 .. k - 1
    if found is None or found.count < 2 or len(_HELD) != (found.index and found.index + 1):
        # not the next group's build: what was held runs first, then this build is the first group's or vLLM's
        _release()
        if found is None or found.count < 2 or found.index != 0:
            return FallbackReason.OUT_OF_CONTRACT
    meta = importlib.import_module(_META)
    rows = meta.MAX_ROWS
    _BUILDING[0] = _Building(found.index, found.causal, rows)
    if ROWS_ROUTE_ID not in disabled:
        meta.MAX_ROWS = max(rows, ROWS)
    try:
        out = original(_build)(builder, common_prefix_len, cam, fast_build, replay_start, metadata_cls)
    except BaseException:
        _release()
        raise
    finally:
        meta.MAX_ROWS = rows
        _BUILDING[0] = None
    if out is None or _held_launches() != found.index + 1:
        # the batch takes the rest of vLLM's build (which reads the map), or the build launched otherwise
        _release()
    elif found.index == found.count - 1:
        _launch_held()
    return out


@vllm_route(
    "vllm.v1.attention.backend.CommonAttentionMetadata.token_to_req_indices",
    "vllm.v1.attention.ops.metadata.compute_token_to_req_indices",
    versions=_VERSIONS,
    group=_GROUP,
)
def _token_to_req(query_start_loc, out, num_mapped_tokens, num_tokens):
    building = _BUILDING[0]
    if building is None or building.index != 0 or _HELD:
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
    launch = (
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
    )
    building = _BUILDING[0]
    # swa_decode_meta.build takes a batch over vLLM's rows only while a group's build runs with its MAX_ROWS raised
    over = building is not None and num_tokens > building.rows
    if (
        building is None
        or noncausal == building.causal
        or not _HELD
        or _HELD[0][0] != "map"
        or _held_launches() != building.index
    ):
        _release()
        if over:
            _unfused(launch)
            return None
        return FallbackReason.OUT_OF_CONTRACT
    _HELD.append(("launch", launch, over))
    return None
