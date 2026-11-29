# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""K2i's logits on SGLang's two byte layouts of the FP4 index plane."""

import pytest

PAGES = 64  # the pool's 64-row pages
ROWS = 6  # one DSpark request's verify rows


def plane_of_8_slot_pages(payload64, scale64):
    """The keys of a 64-row-page plane (payload [pages, 1, 4 chunks, 64, 16 B], scales [pages, 1, 4, 64] with
    the slot axis as (slot % 16) * 4 + slot // 16) as SGLang stores them under SGLANG_HIP_DSV41_INDEX_K_PAGE8
    (``dsv4_fp4_index_k_cache_hip``): aiter's row-group 8-slot pages, payload [slot % 4][chunk][slot // 4][16 B]
    and scales [chunk][slot] a page, in buffers of the same shapes."""
    import torch

    slot = torch.arange(PAGES * 64)
    page, j = slot // 64, slot % 64
    page8, t = slot // 8, slot % 8
    payload8 = torch.zeros(PAGES * 8, 512, dtype=torch.uint8)
    scale8 = torch.zeros(PAGES * 8, 32, dtype=torch.uint8)
    for chunk in range(4):
        at = ((t % 4) * 4 + chunk) * 32 + (t // 4) * 16
        columns = at[:, None] + torch.arange(16)
        payload8[page8[:, None], columns] = payload64[page, 0, chunk, j]
        scale8[page8, chunk * 8 + t] = scale64[page, 0, chunk, (j % 16) * 4 + j // 16]
    return payload8.view(payload64.shape), scale8.view(scale64.shape)


@pytest.mark.gfx950
def test_k2i_scores_a_plane_of_8_slot_pages_as_the_64_row_pages_of_the_same_keys():
    """Bit for bit: the two layouts hold the same keys, and the kernel's arithmetic is one."""
    import torch

    from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.indexer import index_plan as ip
    from aklr.plugins.sglang.monokernels.deepseek_v41.gfx950.indexer.runner import K2iRunner

    device = torch.device("cuda")
    g = torch.Generator().manual_seed(0)
    payload64 = torch.randint(0, 256, (PAGES, 1, 4, 64, 16), dtype=torch.uint8, generator=g)
    # E8M0 codes around 2 ** 0
    scale64 = torch.randint(122, 131, (PAGES, 1, 4, 64), dtype=torch.uint8, generator=g)
    payload8, scale8 = plane_of_8_slot_pages(payload64, scale64)
    query = (
        torch.randint(0, 256, (ROWS, ip.HEADS, ip.DIM // 2), dtype=torch.uint8, generator=g).to(device),
        torch.randint(122, 131, (ROWS, 1, 4, 16, 4), dtype=torch.uint8, generator=g).to(device),
        torch.randn(ROWS, ip.HEADS, generator=g).to(device, torch.bfloat16),
    )
    # the request's pages in an order of their own, and each row a few columns further than the last
    table = torch.randperm(PAGES, generator=g)[:40].to(torch.int32)
    page_table = table.repeat(ROWS, 1).contiguous().to(device)
    bounds = (2400 + torch.arange(ROWS, dtype=torch.int32)).to(device)
    runner = K2iRunner(device, bound_max=4096)
    runner.walk_plan(ratio=1, bounds=bounds, rows=ROWS, per_req=ROWS)

    def logits(payload, scale, page8):
        plane = (payload.to(device), scale.to(device), page8)
        out = runner.score(
            rows=ROWS, per_req=ROWS, ratio=1, query=query, plane=plane, page_table=page_table, bounds=bounds
        )
        torch.cuda.synchronize()
        return out.clone()

    paged64 = logits(payload64, scale64, False)
    paged8 = logits(payload8, scale8, True)
    for row in range(ROWS):
        seen = int(bounds[row])
        assert torch.isfinite(paged64[row, :seen]).all()
        assert paged64[row, :seen].abs().max() > 0
        assert torch.equal(paged8[row, :seen], paged64[row, :seen]), row
