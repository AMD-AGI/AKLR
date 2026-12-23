# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference, ToleranceCriterion

# tests/kernels/test_concat_mla_q.py: test_concat_mla_q_fp8_nope_and_rope compares decode_q after
# conversion to float32 with atol=0 and rtol=0
EXACT = ToleranceCriterion(atol=0, rtol=0)


def fp8_dtype(device: torch.device) -> torch.dtype:
    """vLLM's fp8 dtype on the device: e4m3fnuz on a gfx94x GPU, as ROCm's is_fp8_fnuz, else e4m3fn."""
    if device.type == "cuda" and "gfx94" in torch.cuda.get_device_properties(device).gcnArchName:
        return torch.float8_e4m3fnuz
    return torch.float8_e4m3fn


class DecodeConcatQuantFP8Reference(Reference):
    """The joined query times the float32 reciprocal of the scale, clamped and rounded to fp8 once, as
    test_concat_mla_q_fp8_nope_and_rope computes it.
    """

    criteria = {"decode_q": {torch.float8_e4m3fn: EXACT, torch.float8_e4m3fnuz: EXACT}}

    def run(
        self,
        decode_ql_nope: torch.Tensor,
        decode_q_pe: torch.Tensor,
        scale: torch.Tensor,
        static: bool,
        group_rows: int,
        group_cols: int,
        use_aiter: bool,
        num_token_padding: int | None = None,
        scale_ub: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = fp8_dtype(decode_ql_nope.device)
        # vLLM's get_fp8_min_max: 224, not 240, for e4m3fnuz
        fp8_max = 224.0 if dtype == torch.float8_e4m3fnuz else torch.finfo(dtype).max
        query = torch.cat((decode_ql_nope.float(), decode_q_pe.float()), dim=-1)
        return (query * scale.float().reciprocal()).clamp(-fp8_max, fp8_max).to(dtype)
