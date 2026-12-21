# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route: DeepSeek-V4-Pro's fp8 wo_a on gfx950 on aiter's FlyDSL MXFP8 batched GEMM, its weight shuffled in place.

sglang 1.0.0 runs a 128 x 128 block-fp8 wo_a (``MQALayer._project_wo_a``) as aiter's ``inverse_rope_group_quant`` (or
the paged decode's own quantization, ``wo_a_quant_freqs``) and then aiter's ``batched_gemm_a8w8_mxscale`` on the
row-major weight [G * R, D]. Ported from sglang PR #60069 (``kernels/ops/gemm/dsv4_o_proj_gfx950.py``):

- After sglang's ``post_load_weights`` (which turns the wo_a scales into e8m0 bytes), every eligible layer's weight
  is rewritten in place into aiter's ``shuffle_weight(w, (16, 16))`` layout, 1024 rows at a time (4 MiB of
  scratch, no persistent copy). Every 16-row slice of the result is the shuffle of the same 16 rows, so a group
  slice of it is a shuffled weight too. Each later post_load_weights (a reload) shuffles the row-major weight it leaves again.
- Each call of a shuffled layer then runs the same quantization and aiter's FlyDSL ``run_bmm_a8w8_mxfp8_gfx950``
  with a tile per (G, rows), as the PR measured them. The result equals sglang's up to the fp32 summation order of
  the split-K tiles.

Eligible: a 128 x 128 block fp8 wo_a with e8m0 scales, o_lora_rank 1024 and a 4096-wide group, a group count with a
tile row (16: DP attention; 2: TP8), sglang's fused inverse-RoPE quant bound, no mega attention, a weight not
already shuffled by sglang. Every call of a shuffled layer is the route's: sglang's own GEMM would read the shuffled
weight as row-major. A tile split over K needs the split counters of the stream it runs on; inside a graph capture
on a stream that has not run one eagerly, the capture takes the group count's split-free tile.

``AKLR_DISABLE=deepseek_v4_wo_a_fp8_preshuffled@1.0`` (or ``AKLR_DISABLE=1``) leaves the weights row-major and
every call to sglang (the id names the route for that alone; it has no contract)."""

from __future__ import annotations

import bisect
import logging

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang.hook import sglang_route

__all__ = ["ROUTE_ID", "WO_A_TILES", "shuffle_rows_"]

_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the route by
ROUTE_ID = "deepseek_v4_wo_a_fp8_preshuffled@1.0"
_RANK, _GROUP_DIM = 1024, 4096
_BMM = "flydsl_bmm_mxfp8_mfma_"
_INF = 1 << 30
# G -> ((max rows, FlyDSL tile), ...), measured with the shuffled weight on MI355X (sglang PR #60069)
WO_A_TILES = {
    16: (
        (16, _BMM + "t16x64x128_w1x2_nb4_sk1_xcd"),
        (32, _BMM + "t32x64x128_w1x2_nb4_sk1_xcd"),
        (48, _BMM + "t48x64x128_w1x2_nb6_sk1_xcd"),
        (64, _BMM + "t64x64x128_w2x2_nb6_sk1_xcd"),
        (96, _BMM + "t96x64x128_w2x2_nb6_sk1_xcd"),
        (128, _BMM + "t128x64x128_w2x2_nb4_sk1_nt_xcd"),
        (192, _BMM + "t96x128x128_w2x2_nb4_sk1_xcd"),
        (256, _BMM + "t128x128x128_w4x2_nb4_sk1_xcd"),
        (384, _BMM + "t192x128x128_w4x2_nb3_sk1_xcd"),
        (512, _BMM + "t256x128x128_w4x2_nb3_sk1_xcd"),
        (576, _BMM + "t192x128x128_w4x2_nb3_sk1_xcd"),
        (1700, _BMM + "t256x256x128_w4x2_nb2_sk1_xcd"),
        (2047, _BMM + "t256x128x128_w4x2_nb3_sk1_xcd"),
        (2304, _BMM + "t256x256x128_w4x2_nb2_sk1_xcd"),
        (3400, _BMM + "t256x256x128_w2x4_nb2_sk1_xcd"),
        (_INF, _BMM + "t256x256x128_w4x2_nb2_sk1_xcd"),
    ),
    2: (
        (16, _BMM + "t16x32x512_w1x2_nb3_sk1_nt"),
        (32, _BMM + "t32x32x256_w2x2_nb5_sk4_nt"),
        (64, _BMM + "t32x32x512_w2x2_nb3_sk2_xcd"),
        (_INF, _BMM + "t64x32x128_w4x1_nb5_sk1"),
    ),
}
# a split-free tile per G, for a capture on a stream whose split counters do not exist yet
_CAPTURE_SAFE = {16: WO_A_TILES[16][0][1], 2: WO_A_TILES[2][-1][1]}

# tiles compiled eagerly on a device, and the (device, stream)s whose FlyDSL split-K counters exist
_ready: set = set()
_split_ready: set = set()


def _on() -> bool:
    return not env.all_disabled() and ROUTE_ID not in env.disabled_contracts()


def _splits(name: str) -> int:
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import parse_bmm_kernel_name

    return parse_bmm_kernel_name(name)["splits"]


def _stream_key(device: torch.device) -> tuple:
    return (device.index, torch.cuda.current_stream(device).cuda_stream)


def _tile(groups: int, rows: int, device: torch.device) -> str:
    table = WO_A_TILES[groups]
    name = table[min(bisect.bisect_left([r for r, _ in table], rows), len(table) - 1)][1]
    if torch.cuda.is_current_stream_capturing() and not (
        (device.index, name) in _ready and (_splits(name) == 1 or _stream_key(device) in _split_ready)
    ):
        name = _CAPTURE_SAFE[groups]
    return name


def _mark_ran(device: torch.device, name: str) -> None:
    if not torch.cuda.is_current_stream_capturing():
        _ready.add((device.index, name))
        if _splits(name) > 1:
            _split_ready.add(_stream_key(device))


def bmm(o_fp8, o_scale, weight, weight_scale) -> torch.Tensor:
    """o_fp8 [T, G, D] fp8, o_scale [T, G, D / 128] e8m0, weight [G, R, D] shuffled fp8, weight_scale
    [G, R / 128, D / 128] e8m0 -> bf16 [T, G, R]."""
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import run_bmm_a8w8_mxfp8_gfx950

    rows, groups = o_fp8.shape[0], weight.shape[0]
    out = torch.empty((rows, groups, weight.shape[1]), dtype=torch.bfloat16, device=o_fp8.device)
    name = _tile(groups, rows, o_fp8.device)
    run_bmm_a8w8_mxfp8_gfx950(
        o_fp8,
        weight,
        o_scale.view(torch.float8_e8m0fnu),
        weight_scale.view(torch.float8_e8m0fnu),
        out,
        kernel_name=name,
    )
    _mark_ran(o_fp8.device, name)
    return out


def shuffle_rows_(weight: torch.Tensor, chunk_rows: int = 1024) -> None:
    """In place: a row-major fp8 [rows, D] weight -> aiter's shuffle_weight(w, (16, 16)) layout."""
    rows, d = weight.shape
    assert rows % 16 == 0 and d % 32 == 0 and weight.is_contiguous()
    flat = weight.view(torch.uint8)
    for r0 in range(0, rows, chunk_rows):
        part = flat[r0 : r0 + chunk_rows]
        n = part.shape[0]
        part.copy_(part.view(n // 16, 16, d // 32, 2, 16).permute(0, 2, 3, 1, 4).contiguous().view(n, d))


def _eligible(attn) -> bool:
    from sglang.srt.models import deepseek_v4

    w = attn.wo_a.weight
    scale = getattr(attn.wo_a, "weight_scale_inv", None)
    groups = attn.n_local_groups
    return (
        deepseek_v4._wo_a_fp8_mxscale_fused_invrope is not None
        and deepseek_v4._wo_a_fp8_mxscale_prequant is not None
        and getattr(attn, "wo_a_fp8", False)
        and getattr(attn, "wo_a_fp8_block128", False)
        and not getattr(attn, "use_mega_attention", False)
        and not getattr(attn.wo_a, "aiter_bpreshuffled", False)
        and not getattr(attn, "is_dsv41", False)
        and groups in WO_A_TILES
        and attn.o_lora_rank == _RANK
        and w.dtype == torch.float8_e4m3fn
        and tuple(w.shape) == (groups * _RANK, _GROUP_DIM)
        and w.is_contiguous()
        and scale is not None
        and scale.dtype == torch.uint8
        and tuple(scale.shape) == (groups, _RANK // 128, _GROUP_DIM // 128)
    )


def _warm(device: torch.device, groups) -> int:
    from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import run_bmm_a8w8_mxfp8_gfx950

    launches = 0
    for g in sorted(groups):
        w = torch.zeros((g, _RANK, _GROUP_DIM), dtype=torch.float8_e4m3fn, device=device)
        ws = torch.full((g, _RANK // 128, _GROUP_DIM // 128), 127, dtype=torch.uint8, device=device)
        for _, name in WO_A_TILES[g]:
            for rows in (1, 2):
                x = torch.zeros((rows, g, _GROUP_DIM), dtype=torch.float8_e4m3fn, device=device)
                xs = torch.full((rows, g, _GROUP_DIM // 128), 127, dtype=torch.uint8, device=device)
                out = torch.empty((rows, g, _RANK), dtype=torch.bfloat16, device=device)
                run_bmm_a8w8_mxfp8_gfx950(
                    x, w, xs.view(torch.float8_e8m0fnu), ws.view(torch.float8_e8m0fnu), out, kernel_name=name
                )
                _mark_ran(device, name)
                launches += 1
    return launches


def _layers(model):
    from sglang.srt.models.deepseek_v4 import MQALayer

    return [m for m in model.modules() if isinstance(m, MQALayer)]


@sglang_route(
    "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.post_load_weights", versions=("1.0.0",), around=True
)
def _post_load_weights(orig, self, *args, **kwargs):
    """sglang's post_load_weights, then each eligible wo_a shuffled in place (again where a reload wrote it back
    row-major) and the tiles of its group count compiled, before any graph capture."""
    result = orig(self, *args, **kwargs)
    if not _on() or torch.compiler.is_compiling():
        return result
    try:
        from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import run_bmm_a8w8_mxfp8_gfx950  # noqa: F401
    except ImportError as error:
        _LOGGER.info("DeepSeek-V4 wo_a FlyDSL BMM not available, wo_a stays sglang's: %s", error)
        return result
    shuffled, groups, device = 0, set(), None
    for attn in _layers(self):
        if not _eligible(attn):
            continue
        # post_load_weights runs after each load and leaves wo_a row-major (its e8m0 conversion writes it)
        w = attn.wo_a.weight
        shuffle_rows_(w.data)
        attn._aklr_wo_a_shuffled = True
        shuffled += 1
        groups.add(attn.n_local_groups)
        device = w.device
    if shuffled:
        launches = _warm(device, groups)
        torch.cuda.synchronize(device)
        _LOGGER.info(
            "DeepSeek-V4 wo_a: %d layers shuffled for aiter's FlyDSL BMM (groups %s), %d warm-up launches",
            shuffled,
            sorted(groups),
            launches,
        )
    return result


@sglang_route("sglang.srt.models.deepseek_v4.MQALayer._project_wo_a", versions=("1.0.0",))
def _project_wo_a(self, o, *, positions, forward_batch, inv_rope, wo_a_quant_freqs):
    """_project_wo_a of a layer whose wo_a is shuffled: sglang's quantization (the paged decode's, or aiter's fused
    inverse RoPE and group quant), then the FlyDSL BMM. A layer left row-major stays sglang's."""
    if not getattr(self, "_aklr_wo_a_shuffled", False):
        return FallbackReason.OUT_OF_CONTRACT
    from sglang.srt.models import deepseek_v4
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_wo_a_fp8 as wo_a_fp8

    groups = self.n_local_groups
    weight = self.wo_a.weight.view(groups, self.o_lora_rank, -1)
    weight_scale = self.wo_a.weight_scale_inv.data
    if wo_a_quant_freqs is not None:
        o_fp8, o_scale = o
        rows = o_fp8.shape[0]
        return bmm(o_fp8.view(rows, groups, -1), o_scale.view(rows, groups, -1), weight, weight_scale)
    cos, sin = deepseek_v4._freqs_cis_to_cos_sin(self.freqs_cis, o.dtype, o.device)
    o_fp8, o_scale = wo_a_fp8._inverse_rope_group_quant(
        o, positions, cos, sin, num_groups=groups, quant_group_size=128
    )
    return bmm(o_fp8, o_scale, weight, weight_scale)
