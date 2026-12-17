# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import torch

import aklr.plugins.aiter.provider.gemm
from aklr.core.contract.export import read_calls
from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import WorkloadSpec
from aklr.core.platform import env
from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime import LoadError
from aklr.core.runtime.builder import BuilderRegistry
from aklr.core.runtime.dispatch import (
    CallRecorder,
    DispatcherRegistry,
    DispatchTable,
    FallbackReason,
    KernelDispatcher,
    trace,
)
from tests.op_case import GEMM_KERNEL_SOURCE, KERNEL_TARGET, OpCase


class TestKernelDispatcher:
    """One contract's dispatch: serving, fallback reasons and call recording."""

    def _dispatcher(
        self,
        builder_registry: BuilderRegistry,
        schemas: tuple[OpContract, ...],
        *,
        min_speedup: float = 0.0,
    ) -> KernelDispatcher:
        contract_id = schemas[0].contract_id if schemas else "gemm@1.0"
        contract = ContractRegistry.default().get(contract_id)
        dispatcher = KernelDispatcher(contract)
        if schemas:
            table = DispatchTable.from_schemas(
                contract,
                torch.device("cpu"),
                [(s, builder_registry.build(s), s.workloads) for s in schemas],
                min_speedup=min_speedup,
            )
            table.warmed_keys.update(table.runnables)
            dispatcher.set_table(table)
        return dispatcher

    @pytest.mark.parametrize("served", ["allocated", "caller", "strided_a_scale"])
    def test_api_fn_runs_served_kernel(self, builder_registry: BuilderRegistry, served: str) -> None:
        """The kernel fills the caller's ``out`` as is, else one dispatch allocates;
        sglang's column-major a_scale view reaches it as the stored tensor."""
        if served == "strided_a_scale":
            case = next(
                c
                for c in OpCase.all()
                if c.contract_id == "gemm_a8w8_blockwise_scaled@1.0"
                and c.point.layout_variant_name == "b_shuffled"
            )
            # view(-1) raises on a strided view, as the committed kernels' launch does
            source = (
                "def run(*, a_scale, out, **_):\n"
                "    out.view(-1)[: a_scale.numel()].copy_(a_scale.view(-1))\n"
            )
            dispatcher = self._dispatcher(builder_registry, (case.schema(source),))
            call = case.call(case.inputs())
            stored = call["a_scale"]
            call["a_scale"] = stored.view(*stored.shape[::-1]).mT
            result = dispatcher.dispatch(call)
            assert isinstance(result, torch.Tensor)
            expected = stored.view(-1).to(result.dtype)
            torch.testing.assert_close(result.view(-1)[: stored.numel()], expected)
            return
        caller_out = served == "caller"
        case = OpCase.of("gemm@1.0")
        dispatcher = self._dispatcher(builder_registry, (case.schema(GEMM_KERNEL_SOURCE),))
        api_fn = dispatcher.make_api_fn(aklr.plugins.aiter.provider.gemm.gemm.__wrapped__)
        call = case.call(case.inputs())
        if caller_out:
            call["out"] = torch.empty(
                case.contract.storage_shape_of("out", case.point),
                dtype=call["out_dtype"],
            )
        result = api_fn(**call)
        assert isinstance(result, torch.Tensor)
        if caller_out:
            assert result is call["out"]
        torch.testing.assert_close(result, call["a"] @ call["b"].mT, rtol=0, atol=0)

    @pytest.mark.parametrize(
        ("miss", "reason"),
        [
            ("no_table", FallbackReason.NO_SCHEMA),
            ("other_point", FallbackReason.NO_WORKLOAD),
            ("unmeasured", FallbackReason.NOT_MEASURED),
            ("slow", FallbackReason.NOT_QUALIFIED),
            ("undescribed_call", FallbackReason.OUT_OF_CONTRACT),
            ("misaligned", FallbackReason.OUT_OF_CONTRACT),
            ("non_contiguous", FallbackReason.OUT_OF_CONTRACT),
            ("aliased_out", FallbackReason.OUT_OF_CONTRACT),
            ("not_warmed", FallbackReason.NOT_WARMED),
        ],
    )
    def test_missed_call_returns_fallback_reason(
        self,
        builder_registry: BuilderRegistry,
        monkeypatch: pytest.MonkeyPatch,
        miss: str,
        reason: FallbackReason,
    ) -> None:
        case = OpCase.of("gemm@1.0")
        schema = case.schema(GEMM_KERNEL_SOURCE)
        workload = schema.workloads[0]
        with_workload = lambda **update: schema.model_copy(
            update={"workloads": (workload.model_copy(update=update),)}
        )
        schemas, min_speedup = {
            "no_table": ((), 0.0),
            "other_point": ((with_workload(axes={**workload.axes, "m": 8}),), 0.0),
            "unmeasured": ((schema,), 1.0),
            "slow": ((with_workload(accuracy="passed", speedup=0.5),), 1.0),
            "undescribed_call": ((schema,), 0.0),
            "misaligned": ((schema,), 0.0),
            "non_contiguous": ((schema,), 0.0),
            "aliased_out": ((schema,), 0.0),
            "not_warmed": ((schema,), 0.0),
        }[miss]
        dispatcher = self._dispatcher(builder_registry, schemas, min_speedup=min_speedup)
        call = case.call(case.inputs())
        call["out"] = torch.full(
            case.contract.storage_shape_of("out", case.point),
            float("nan"),
            dtype=call["out_dtype"],
        )
        if miss == "undescribed_call":
            call["a"] = call["a"].float()
        elif miss == "misaligned":
            a = call["a"]
            call["a"] = torch.empty(a.numel() + 1, dtype=a.dtype, device=a.device)[1:].view_as(a).copy_(a)
        elif miss == "non_contiguous":
            call["a"] = call["a"].mT.contiguous().mT
        elif miss == "aliased_out":
            call["out"] = call["a"].view(-1)[: call["out"].numel()].view_as(call["out"]).fill_(float("nan"))
        elif miss == "not_warmed":
            dispatcher.table.warmed_keys.clear()
            monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        # asked first, the same reason
        assert dispatcher.fallback_reason(call) is reason
        assert dispatcher.dispatch(call) is reason
        assert call["out"].isnan().all()
        if miss == "not_warmed":  # capture never marks the key warm
            assert not dispatcher.table.warmed_keys

    def _state_dispatcher(
        self,
        builder_registry: BuilderRegistry,
        workloads: tuple[WorkloadSpec, ...] = (),
        min_speedup: float = 0.0,
    ) -> tuple[OpCase, KernelDispatcher]:
        """gdn_decode served at its case's workload, or at ``workloads``, by a kernel that
        zeroes the output and the two state pools, its mutable inputs."""
        case = OpCase.of("gdn_decode@1.0")
        schema = case.schema(
            "def run(*, normalized, conv_state, delta_state, **_):\n"
            "    normalized.zero_()\n"
            "    conv_state.zero_()\n"
            "    delta_state.zero_()\n"
        )
        if workloads:
            schema = schema.model_copy(update={"workloads": workloads})
        dispatcher = self._dispatcher(
            builder_registry,
            (schema,),
            min_speedup=min_speedup,
        )
        return case, dispatcher

    def test_any_size_axis_matches_every_value(self, builder_registry: BuilderRegistry) -> None:
        """A schema serving one value of an any_size axis serves every value of it: state
        pools of twice the workload's slots are served, and written in place."""
        case, dispatcher = self._state_dispatcher(builder_registry)
        call = case.call(case.inputs())
        for name in ("conv_state", "delta_state"):
            call[name] = torch.cat([call[name], call[name]])
        output = dispatcher.dispatch(call)
        assert not output.any() and not call["conv_state"].any() and not call["delta_state"].any()

    @pytest.mark.parametrize("slots", [0, 2], ids=["below_its_lo", "constrained"])
    def test_any_size_axis_keeps_its_domain(self, builder_registry: BuilderRegistry, slots: int) -> None:
        """An any_size axis matches only values its bounds and the constraints reading it
        admit: state pools of no slots (below n_slots' lowest) or of 2 (4 tokens <=
        n_slots + 1 fails) fall back."""
        case, dispatcher = self._state_dispatcher(builder_registry)
        call = case.call(case.inputs())
        for name in ("conv_state", "delta_state"):
            call[name] = call[name][:slots]
        assert dispatcher.dispatch(call) is FallbackReason.OUT_OF_CONTRACT

    @pytest.mark.parametrize(
        ("others", "reason"),
        [
            (({"accuracy": "passed", "speedup": 0.5},), None),
            (({"accuracy": "failed"},), FallbackReason.INACCURATE),
            (({"accuracy": "failed"}, {"accuracy": "passed", "speedup": 0.5}), FallbackReason.INACCURATE),
        ],
        ids=["too_slow", "failed", "failed_beside_too_slow"],
    )
    def test_any_size_axis_needs_one_workload_qualified(
        self,
        builder_registry: BuilderRegistry,
        others: tuple[dict[str, Any], ...],
        reason: FallbackReason | None,
    ) -> None:
        """Workloads differing in an any_size axis alone share a key, served if one of
        them qualifies: one too slow beside it still serves the case's call, a failed one
        does not, and is the reason even beside one too slow."""
        case = OpCase.of("gdn_decode@1.0")
        workload = case.contract.workload_for(case.point, {})
        n_slots = workload.axes["n_slots"]
        _, dispatcher = self._state_dispatcher(
            builder_registry,
            (
                workload.model_copy(update={"accuracy": "passed", "speedup": 2.0}),
                *(
                    workload.model_copy(
                        update={"axes": {**workload.axes, "n_slots": (i + 2) * n_slots}, **other}
                    )
                    for i, other in enumerate(others)
                ),
            ),
            min_speedup=1.0,
        )
        output = dispatcher.dispatch(case.call(case.inputs()))
        if reason is None:
            assert not output.any()
        else:
            assert output is reason

    def test_mutable_input_sharing_bytes_declines(self, builder_registry: BuilderRegistry) -> None:
        """A mutable input sharing a byte with another input falls back, unwritten."""
        case, dispatcher = self._state_dispatcher(builder_registry)
        call = case.call(case.inputs())
        conv_bytes = call["conv_state"].view(torch.uint8).view(-1)
        n = call["cache_indices"].numel()
        conv_bytes[: 4 * n].view(torch.int32).copy_(call["cache_indices"])
        call["cache_indices"] = conv_bytes[: 4 * n].view(torch.int32)
        before = conv_bytes.clone()
        assert dispatcher.dispatch(call) is FallbackReason.OUT_OF_CONTRACT
        assert torch.equal(conv_bytes, before)

    def test_failing_kernel_raises(
        self, builder_registry: BuilderRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A kernel's error is not caught; the log names the kernel, its toolchain here
        and the switch that turns its op off."""
        case = OpCase.of("gemm@1.0")
        schema = case.schema("def run(**_):\n    raise RuntimeError('broken')\n")
        dispatcher = self._dispatcher(builder_registry, (schema,))
        with pytest.raises(RuntimeError, match="broken"):
            dispatcher.dispatch(case.call(case.inputs()))
        assert f"the kernel serving {schema.name} at m=" in caplog.text
        assert f"AKLR_DISABLE={case.contract_id} turns this op off" in caplog.text

    @pytest.mark.parametrize("ask", ["dispatch", "fallback_reason", "serving"])
    def test_a_dispatch_no_point_describes_names_its_arguments_once(
        self,
        builder_registry: BuilderRegistry,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        ask: str,
    ) -> None:
        """``[aklr op]`` writes such a dispatch ``scenario=- point=-``: with ``AKLR_TRACE_UNKEYED=1`` the same
        place says what came in, for a route that goes on to another op and for aiter's provider alike."""
        monkeypatch.setenv("AKLR_TRACE_UNKEYED", "1")
        case = OpCase.of("gemm@1.0")
        dispatcher = self._dispatcher(builder_registry, (case.schema(GEMM_KERNEL_SOURCE),))
        call = case.call(case.inputs())
        unkeyed = {**call, "a": call["a"].float()}
        for _ in range(2):
            assert getattr(dispatcher, ask)(unkeyed) is FallbackReason.OUT_OF_CONTRACT
        getattr(dispatcher, ask)(call)
        lines = [r.message for r in caplog.records if r.message.startswith("[aklr unkeyed op]")]
        a, b = (",".join(map(str, unkeyed[name].shape)) for name in ("a", "b"))
        assert len(lines) == 1
        assert lines[0].startswith(
            f"[aklr unkeyed op] pid={os.getpid()} contract=gemm@1.0 args=a=float32[{a}];"
        )
        assert f";b={str(call['b'].dtype).removeprefix('torch.')}[{b}];" in lines[0]

    def test_without_the_switch_no_dispatch_names_its_arguments(
        self, builder_registry: BuilderRegistry, caplog: pytest.LogCaptureFixture
    ) -> None:
        case = OpCase.of("gemm@1.0")
        dispatcher = self._dispatcher(builder_registry, (case.schema(GEMM_KERNEL_SOURCE),))
        call = case.call(case.inputs())
        assert dispatcher.dispatch({**call, "a": call["a"].float()}) is FallbackReason.OUT_OF_CONTRACT
        assert trace() is None
        assert "[aklr unkeyed op]" not in caplog.text

    def test_a_bad_trace_value_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AKLR_TRACE", "1")
        with pytest.raises(ValueError, match="AKLR_TRACE"):
            trace()

    def test_best_ranked_kernel_serves(self, builder_registry: BuilderRegistry) -> None:
        case = OpCase.of("gemm@1.0")
        workload = case.schema().workloads[0]
        measured = lambda source, speedup: case.schema(source).model_copy(
            update={"workloads": (workload.model_copy(update={"accuracy": "passed", "speedup": speedup}),)}
        )
        faster = measured(GEMM_KERNEL_SOURCE, 2.0)
        slower = measured("def run(*, out, **_):\n    out.zero_()\n", 1.5)
        for schemas in [(slower, faster), (faster, slower)]:
            dispatcher = self._dispatcher(builder_registry, schemas)
            call = case.call(case.inputs())
            result = dispatcher.dispatch(call)
            torch.testing.assert_close(result, call["a"] @ call["b"].mT, rtol=0, atol=0)

    def test_fallback_reason_asks_without_serving(
        self, builder_registry: BuilderRegistry, tmp_path: Path
    ) -> None:
        """A call a kernel serves: ``None``, nothing run, allocated or counted; a missed one:
        dispatch's reason, counted as dispatch counts it. The api function's
        ``fallback_reason`` takes the api's arguments."""
        case = OpCase.of("gemm@1.0")
        dispatcher = self._dispatcher(builder_registry, (case.schema(GEMM_KERNEL_SOURCE),))
        recorder = CallRecorder(tmp_path, DeviceTarget.from_names(**KERNEL_TARGET))
        dispatcher.set_table(dispatcher.table, recorder)
        api_fn = dispatcher.make_api_fn(aklr.plugins.aiter.provider.gemm.gemm.__wrapped__)
        call = case.call(case.inputs())
        call["out"] = torch.full(
            case.contract.storage_shape_of("out", case.point),
            float("nan"),
            dtype=call["out_dtype"],
        )
        assert api_fn.fallback_reason(**call) is None
        assert call["out"].isnan().all() and not recorder.calls
        out_of_contract = {**call, "a": call["a"].float()}
        assert api_fn.fallback_reason(**out_of_contract) is FallbackReason.OUT_OF_CONTRACT
        assert {k.reason: n for k, n in recorder.calls.items()} == {FallbackReason.OUT_OF_CONTRACT: 1}

    def test_serving_names_the_kernel_without_serving(self, builder_registry: BuilderRegistry) -> None:
        """``serving``: the metadata of the kernel ``dispatch`` would run, nothing run; else
        ``fallback_reason``'s reason."""
        case = OpCase.of("gemm@1.0")
        dispatcher = self._dispatcher(builder_registry, (case.schema(GEMM_KERNEL_SOURCE),))
        api_fn = dispatcher.make_api_fn(aklr.plugins.aiter.provider.gemm.gemm.__wrapped__)
        call = case.call(case.inputs())
        call["out"] = torch.full(
            case.contract.storage_shape_of("out", case.point),
            float("nan"),
            dtype=call["out_dtype"],
        )
        meta = api_fn.serving(**call)
        assert meta is dispatcher.table.runnables[next(iter(dispatcher.table.runnables))].metadata
        assert meta.kernel_ref == f"flydsl:{meta.schema_name}:{meta.content_hash[:12]}"
        assert call["out"].isnan().all()
        assert api_fn.serving(**{**call, "a": call["a"].float()}) is FallbackReason.OUT_OF_CONTRACT

    def test_recorder_counts_calls(self, builder_registry: BuilderRegistry, tmp_path: Path) -> None:
        case = OpCase.of("gemm@1.0")
        dispatcher = self._dispatcher(builder_registry, (case.schema(GEMM_KERNEL_SOURCE),))
        recorder = CallRecorder(tmp_path, DeviceTarget.from_names(**KERNEL_TARGET))
        dispatcher.set_table(dispatcher.table, recorder)
        served = case.call(case.inputs())
        out_of_contract = {**served, "a": served["a"].float()}
        assert isinstance(dispatcher.dispatch(served), torch.Tensor)
        # the first key is saved at once
        assert [r.n_calls for r in read_calls(tmp_path)] == [1]
        assert isinstance(dispatcher.dispatch(served), torch.Tensor)
        assert dispatcher.dispatch(out_of_contract) is FallbackReason.OUT_OF_CONTRACT
        assert {k.reason: n for k, n in recorder.calls.items()} == {
            None: 2,
            FallbackReason.OUT_OF_CONTRACT: 1,
        }
        recorder.save()
        records = {r.fallback_reason: r for r in read_calls(tmp_path)}
        assert set(records) == {None, FallbackReason.OUT_OF_CONTRACT.value}
        assert (records[None].point, records[None].n_calls) == (case.point, 2)
        out_of_contract_record = records[FallbackReason.OUT_OF_CONTRACT.value]
        assert (out_of_contract_record.point, out_of_contract_record.n_calls) == (
            None,
            1,
        )
        assert {r.target for r in records.values()} == {recorder.target}


class TestDispatcherRegistry:
    """``DispatcherRegistry.init`` over the committed schemas."""

    def test_concurrent_first_calls_init_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Two threads starting AKLR at once: one init, and the other waits for it."""
        calls = []

        def init(registry: DispatcherRegistry) -> None:
            calls.append(threading.get_ident())
            time.sleep(0.05)
            registry.is_initialized = True

        monkeypatch.setattr(DispatcherRegistry, "init", init)
        registry = DispatcherRegistry()
        threads = [threading.Thread(target=registry.init_once) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(calls) == 1 and registry.is_initialized

    def test_disabled_init_closes_every_dispatcher(
        self,
        default_dispatchers: DispatcherRegistry,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("AKLR_DISABLE", "1")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        default_dispatchers.init()
        dispatchers = default_dispatchers.dispatchers()
        assert set(dispatchers) == {c.contract_id for c in ContractRegistry.default().contracts()}
        assert {d.dispatch({}) for d in dispatchers.values()} == {FallbackReason.DISABLED}
        case = OpCase.of("gemm@1.0")
        assert aklr.plugins.aiter.provider.gemm.gemm(**case.call(case.inputs())) is FallbackReason.DISABLED
        # an init failing partway leaves every dispatcher closed
        (tmp_path / "file").touch()
        monkeypatch.setenv("AKLR_EXPORT", "1")
        monkeypatch.setenv("AKLR_EXPORT_DIR", str(tmp_path / "file"))
        env.reset_cache("AKLR_EXPORT", "AKLR_EXPORT_DIR")
        with pytest.raises(LoadError):
            default_dispatchers.init()
        assert {d.dispatch({}) for d in default_dispatchers.dispatchers().values()} == {
            FallbackReason.DISABLED
        }
