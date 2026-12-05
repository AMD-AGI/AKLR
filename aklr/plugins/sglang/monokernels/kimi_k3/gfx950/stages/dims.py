# SPDX-License-Identifier: Apache-2.0
"""Shapes the Kimi-K3 mono launches share.

The AttnRes seam, o_proj and the KDA front all read these, so they live
apart from any one launch.
"""

import math

from aklr.plugins.sglang.monokernels.kimi_k3 import K2_ROWS, MAX_ROWS

HIDDEN = 7168
NA = 56  # attn CTAs
COLS = HIDDEN // NA  # 128 columns a slice
QC = COLS // 4  # threads a (token, source) row: 4 columns each
GSL = 7  # slices a gate / mix-norm thread sums (NA = 8 x 7)
HD = 128
NH = 12  # local heads at TP8
PROJ = NH * HD  # 1536
ROWS = 16
LOG2E = 1.0 / math.log(2.0)
LDS_PAD = 8  # bf16 a padded x row


# The rank's scratch every Kimi-K3 launch shares (``runner.Runner.scratch``, zeroed once, never again) holds each
# launch's mailbox pairs, which a consumer takes once their tag word holds the launch's tag, and the launches' plain
# rows. Every plain region is at one place in every build of every launch, below PLAIN_END, and every build's pairs
# are at or past it (each layout function asserts both, ``check_plain``): no plain word of a launch lies where another
# build polls a tag. A launch reads its plain rows only after its own launch's ready pairs, so only rows it wrote.
# (name, bytes a row, rows at most)
PLAIN_ROWS = (
    ("x", HIDDEN * 2, MAX_ROWS),  # K1's x rows (attention/kda.py)
    ("mla_x", HIDDEN * 2, MAX_ROWS),  # the MLA front's x rows, read by SGLang's attention after the launch
    ("mla_lat", 2112 * 2, MAX_ROWS),  # the MLA front's fused_qkv_a rows (attention/mla_pre.py, LATW)
    ("xrow", HIDDEN * 2, K2_ROWS),  # K2's x rows (layer.py)
    ("ln", 3584 * 2, K2_ROWS),  # the latent RMSNorm's rows (stages/moe.py, LAT)
    ("shp", 896 * 2, K2_ROWS),  # the shared up-projection's rows (stages/moe.py, UP_N)
)


def _plain_at():
    out, off = {}, 0
    for name, row, rows in PLAIN_ROWS:
        out[name] = off
        off += -(-row * rows // 256) * 256
    return out, off


PLAIN_AT, PLAIN_END = _plain_at()


def plain(name, rows, row_bytes):
    """Plain region ``name`` of a build of ``rows`` rows of ``row_bytes``: (its fixed byte offset, bytes)."""
    _, row, most = next(p for p in PLAIN_ROWS if p[0] == name)
    assert row_bytes == row and rows <= most, (name, rows, row_bytes)
    return PLAIN_AT[name], rows * row


def check_plain(lay, names):
    """``lay``'s plain regions ``names`` below PLAIN_END, every other region (pairs) at or past it."""
    assert all(lay[n][0] + lay[n][1] <= PLAIN_END for n in names), lay
    assert all(o >= PLAIN_END for n, (o, _) in lay.items() if n not in names), lay
