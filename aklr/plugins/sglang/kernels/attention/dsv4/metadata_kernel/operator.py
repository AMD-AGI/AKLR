# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.kernels import sgl_kernel
from aklr.plugins.sglang.kernels.attention.dsv4.metadata_kernel.baseline import (
    InitCompressionMetadataBaseline,
)
from aklr.plugins.sglang.kernels.attention.dsv4.metadata_kernel.initializer import (
    InitCompressionMetadataInitializer,
)
from aklr.plugins.sglang.kernels.attention.dsv4.metadata_kernel.reference import (
    InitCompressionMetadataReference,
)

INDEX = (torch.int32, torch.int64)
INT32 = (torch.int32,)
INT64 = (torch.int64,)

rows = Axis(name="rows", description="rows of a step's attention metadata, a query token each")
writes = Axis(name="writes", description="the first rows: those that write a KV slot")
pages = Axis(name="pages", description="KV pages a row may hold: the page table's columns")
c128_slots = Axis(name="c128_slots", description="ratio-128 entries a row may hold: page_size // 128 a page")


def per_row(ratio: int) -> dict[str, Tensor]:
    """The outputs of one compressed cache, ratio tokens an entry."""
    return {
        f"c{ratio}_out_loc": Tensor(
            shape=(writes,),
            dtypes=INT64,
            description=f"the slot a row writes there: raw_out_loc // {ratio}, 0 where it writes none",
            mutable=True,
        ),
        f"c{ratio}_positions": Tensor(
            shape=(rows,),
            dtypes=INT32,
            description=f"positions down to a multiple of {ratio}",
            mutable=True,
        ),
        f"c{ratio}_seq_lens_raw": Tensor(
            shape=(rows,), dtypes=INT32, description=f"seq_lens // {ratio}", mutable=True
        ),
        f"c{ratio}_seq_lens_clamp1": Tensor(
            shape=(rows,), dtypes=INT32, description=f"seq_lens // {ratio}, at least 1", mutable=True
        ),
    }


@sgl_kernel(
    target="sglang.kernels.ops.attention.dsv4.metadata_kernel.init_compression_metadata",
    version="==1.0.0",
)
class InitCompressionMetadata(Operator):
    """sglang's metadata of DeepSeek-V4's compressed KV caches, init_compression_metadata."""

    name = "sglang.init_compression_metadata@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "What a step of DeepSeek-V4's attention reads and writes of its two compressed KV caches, an"
            " entry per 4 tokens and an entry per 128, by row: sglang's init_compression_metadata with the"
            " ratio-128 page indices. For ratio r, a row whose seq_lens is a multiple of r writes an entry,"
            " at raw_out_loc // r; its position is cleared below r; its length is seq_lens // r."
            " c128_page_indices[i, j] = page_table[i, j // p] * p + j % p for j < seq_lens[i] // 128, else"
            " -1, p = page_size // 128. Of the function's other way, without the page indices, none is taken"
        ),
        inputs={
            "seq_lens": Tensor(shape=(rows,), dtypes=INDEX, description="each row's sequence length"),
            "positions": Tensor(shape=(rows,), dtypes=INDEX, description="each row's position"),
            "raw_out_loc": Tensor(shape=(writes,), dtypes=INDEX, description="the KV slot each row writes"),
            "page_table": Tensor(
                shape=(rows, pages),
                dtypes=INT32,
                description="each row's KV pages, in order: taken only given",
                optional=True,
            ),
            "page_size": Scalar(
                type=int, description="tokens a KV page holds, a multiple of 128", optional=True, default=0
            ),
            "compute_page_indices": Scalar(
                type=bool,
                values=(True,),
                description="c128_page_indices asked for",
                optional=True,
                default=True,
            ),
        },
        outputs={
            **per_row(4),
            **per_row(128),
            "c128_page_indices": Tensor(
                shape=(rows, c128_slots),
                dtypes=INT32,
                description="the slot of each ratio-128 entry a row holds, then -1",
                mutable=True,
            ),
        },
    )

    reference = InitCompressionMetadataReference
    baseline = InitCompressionMetadataBaseline
    initializer = InitCompressionMetadataInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: the page table given, neither scalar passed as None,
        page_size a multiple of 128, and no more rows that write than rows.
        """
        given = all(call[name] is not None for name in ("page_table", "page_size", "compute_page_indices"))
        if not super().supports(call) or not given:
            return False
        sizes, page_size = cls.axis_sizes(call), call["page_size"]
        return page_size >= 128 and page_size % 128 == 0 and sizes["writes"] <= sizes["rows"]

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """c128_slots, an axis of no input: page_size // 128 for each of pages."""
        sizes = cls.axis_sizes(call)
        sizes["c128_slots"] = call["page_size"] // 128 * sizes["pages"]
        return {
            name: torch.empty([sizes[axis.name] for axis in out.shape], dtype=out.dtypes[0], device="meta")
            for name, out in cls.definition.outputs.items()
        }
