"""Stand-ins for the few aiter-package names the copied FlyDSL MoE modules read (aiter at dbd8bf5bd)."""

import enum
import functools
import logging

import torch

logger = logging.getLogger(__name__)


class _Dtypes:
    fp8 = torch.float8_e4m3fn  # aiter's ``dtypes.fp8`` on gfx950
    fp4x2 = torch.float4_e2m1fn_x2
    fp8_e8m0 = torch.float8_e8m0fnu
    bf16 = torch.bfloat16
    fp16 = torch.float16
    fp32 = torch.float32
    i32 = torch.int32
    u8 = torch.uint8


dtypes = _Dtypes
fp8_e8m0 = torch.float8_e8m0fnu


class ActivationType(enum.IntEnum):
    No = -1
    Silu = 0
    Gelu = 1
    Swiglu = 2
    Situv2 = 3
    GeluTanh = 4


@functools.cache
def get_cu_num():
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
