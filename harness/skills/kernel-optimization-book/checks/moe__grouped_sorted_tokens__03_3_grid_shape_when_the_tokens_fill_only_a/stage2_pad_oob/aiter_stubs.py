"""Stand-ins for the aiter names the copied FlyDSL MoE modules read (aiter.utility.dtypes, aiter.logger,
aiter.jit.utils.chip_info.get_cu_num)."""

import functools
import logging

import torch

logger = logging.getLogger(__name__)


class _Dtypes:
    fp8 = torch.float8_e4m3fn
    fp4x2 = torch.float4_e2m1fn_x2
    fp8_e8m0 = torch.float8_e8m0fnu
    bf16 = torch.bfloat16
    fp16 = torch.float16


dtypes = _Dtypes
fp8_e8m0 = torch.float8_e8m0fnu


@functools.cache
def get_cu_num():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
