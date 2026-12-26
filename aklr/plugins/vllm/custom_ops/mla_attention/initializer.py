# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

# the top of the scaled query: below e4m3fnuz's 224 and e4m3fn's 448, so no value saturates
SCALED_ABSMAX = 200.0


class DecodeConcatQuantFP8Initializer(Initializer):
    """decode_ql_nope and decode_q_pe as N(0, 1), scale as the joined query's absmax / SCALED_ABSMAX, as a
    calibration on it would give, no scale_ub, and the scalars the workload writes, for a workload fixed in
    full.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError(f"{workload.operator}: {type(self).__name__} makes fixed workloads only")
        dtypes = {}
        for name in ("decode_ql_nope", "decode_q_pe"):
            value = workload.inputs[name]
            if not isinstance(value, TensorValue) or value.dtype is None:
                raise ValueError(f"{workload.operator}: {name} must be written as a tensor of a dtype")
            dtypes[name] = value.dtype
        if workload.inputs["scale_ub"] != TensorValue(dtype=None):
            raise ValueError(f"{workload.operator}: scale_ub must be written as not passed, as for static")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        ql_nope = torch.randn(sizes["tokens"], sizes["heads"], sizes["nope"], generator=generator)
        q_pe = torch.randn(sizes["tokens"], sizes["heads"], sizes["rope"], generator=generator)
        absmax = torch.cat((ql_nope, q_pe), dim=-1).abs().amax()
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        return [
            {
                "decode_ql_nope": ql_nope.to(dtypes["decode_ql_nope"]),
                "decode_q_pe": q_pe.to(dtypes["decode_q_pe"]),
                "scale": absmax / SCALED_ABSMAX,
                "scale_ub": None,
            }
            | scalars
        ]
