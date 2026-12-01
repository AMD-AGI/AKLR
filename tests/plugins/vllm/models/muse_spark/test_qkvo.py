# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.platform.device import DeviceTarget
from aklr.plugins.vllm.models.muse_spark import configuration
from aklr.plugins.vllm.models.muse_spark.qkvo import supports_qkvo


@pytest.mark.parametrize(
    ("m", "n", "k", "input_stride", "weight_stride", "with_bias", "dtype", "expected"),
    [
        (8, 2304, 8192, 8192, 8192, False, torch.bfloat16, True),
        (256, 8192, 1024, 1024, 1024, False, torch.bfloat16, True),
        (128, 2304, 8192, 8192, 8192, False, torch.bfloat16, True),
        (384, 2304, 8192, 8192, 8192, False, torch.bfloat16, False),
        (512, 8192, 1024, 1024, 1024, False, torch.bfloat16, False),
        (64, 8192, 1024, 1024, 1024, False, torch.bfloat16, False),
        (8, 2304, 8192, 8192, 8192, True, torch.bfloat16, False),
        (8, 2304, 8192, 8192, 8200, False, torch.bfloat16, False),
        (256, 8192, 1024, 1200, 1024, False, torch.bfloat16, False),
        (256, 4096, 8192, 8192, 8192, False, torch.bfloat16, False),
        (8, 2304, 8192, 8192, 8192, False, torch.float16, False),
    ],
)
def test_only_verified_dense_native_points_are_selected(
    m, n, k, input_stride, weight_stride, with_bias, dtype, expected
):
    x = torch.empty_strided((m, k), (input_stride, 1), device="meta", dtype=dtype)
    weight = torch.empty_strided((n, k), (weight_stride, 1), device="meta", dtype=dtype)
    assert supports_qkvo(x, weight, object() if with_bias else None) is expected


@pytest.mark.parametrize("selected_rows", [(8, 256), ()])
def test_qualified_rows_require_aklr_selection(selected_rows):
    from aklr.plugins.vllm.models.muse_spark.qkvo import qualified_rows

    def explain(op, x, weight):
        assert op == "gemm_a16w16" and x.shape[1] == weight.shape[1]
        m = x.shape[0]
        if m in selected_rows:
            decision = SimpleNamespace(route="provider", provider="aklr")
        elif m == 128:
            decision = SimpleNamespace(route="provider", provider="other")
        elif m == 512:
            decision = None
        else:
            decision = SimpleNamespace(route="native", provider=None)
        return SimpleNamespace(decision=decision)

    weight = torch.empty((2304, 8192), device="meta", dtype=torch.bfloat16)
    assert qualified_rows(SimpleNamespace(explain=explain), weight) == frozenset(selected_rows)


class FakeTensor:
    """What the route reads of a GPU tensor: the GPU and its driver are the boundary this test replaces."""

    device = SimpleNamespace(type="cuda")
    dtype = torch.bfloat16

    def __init__(self, *shape):
        self.shape, self.ndim = shape, len(shape)

    def is_contiguous(self):
        return True

    def new_empty(self, shape):
        return FakeTensor(*shape)


@pytest.fixture
def muse_worker(monkeypatch):
    """A Muse Spark TP8 worker on MI355X whose attention holds vLLM's unquantized QKV and output layers, with
    aiter selecting AKLR's kernel for the QKV projection at 8 rows only; and the calls of aiter's GEMM."""
    calls = []

    def native(layer, x, weight, bias):
        return "native"

    class UnquantizedLinearMethod:
        _gemm_impl = staticmethod(native)

        def apply(self, layer, x, bias=None):
            return self._gemm_impl(layer, x, layer.weight, bias)

    class MuseSparkAttention(torch.nn.Module):
        pass

    def explain(op, x, weight):
        assert op == "gemm_a16w16"
        chosen = weight.shape[0] == 2304 and x.shape[0] == 8
        decision = SimpleNamespace(
            route="provider" if chosen else "native", provider="aklr" if chosen else None
        )
        return SimpleNamespace(decision=decision)

    modules = {
        "aiter": {},
        "aiter.plugin": {"status": lambda: {"routed_ops": {"gemm_a16w16": {}}}, "explain": explain},
        "aiter.tuned_gemm": {"gemm_a16w16": lambda x, w: calls.append(x.shape[0]) or "aiter"},
        "vllm": {},
        "vllm.model_executor": {},
        "vllm.model_executor.layers": {},
        "vllm.model_executor.layers.linear": {"UnquantizedLinearMethod": UnquantizedLinearMethod},
        "vllm.model_executor.layers.utils": {"rocm_unquantized_gemm": native},
        "vllm.models": {},
        "vllm.models.muse_spark": {},
        "vllm.models.muse_spark.amd": {},
        "vllm.models.muse_spark.amd.model": {"MuseSparkAttention": MuseSparkAttention},
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__path__ = []
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent:
            monkeypatch.setattr(sys.modules[parent], child, module, raising=False)
    monkeypatch.setattr(configuration, "version", lambda name: "0.34.0+rocm100")
    monkeypatch.setattr(
        DeviceTarget, "current", classmethod(lambda cls: DeviceTarget(arch="gfx950", hardware="MI355X"))
    )
    attention = MuseSparkAttention()
    original = UnquantizedLinearMethod()
    for role, shape in (("qkv_proj", (2304, 8192)), ("o_proj", (8192, 1024))):
        layer = torch.nn.Module()
        layer.weight, layer.quant_method = FakeTensor(*shape), original
        attention.add_module(role, layer)
    parallel = SimpleNamespace(
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        nnodes=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        expert_placement_strategy="linear",
        enable_eplb=False,
        use_sequence_parallel_moe=False,
    )
    config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="muse_spark_text")),
    )
    worker = SimpleNamespace(
        rank=0, vllm_config=config, model_runner=SimpleNamespace(get_model=lambda: attention)
    )
    return SimpleNamespace(worker=worker, attention=attention, original=original, calls=calls)


def test_muse_layers_use_only_provider_qualified_rows(muse_worker):
    from aklr.plugins.vllm.models.muse_spark.qkvo import configure_qkvo

    configure_qkvo(muse_worker.worker)
    qkv, o = muse_worker.attention.qkv_proj, muse_worker.attention.o_proj
    assert o.quant_method is muse_worker.original
    assert qkv.quant_method is not muse_worker.original
    served = [qkv.quant_method.apply(qkv, FakeTensor(m, 8192)) for m in (8, 128, 384)]
    assert served == ["aiter", "native", "native"]
    assert muse_worker.calls == [8]
