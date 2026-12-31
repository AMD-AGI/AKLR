# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The seam before a one-request DSpark step's draft replay (speculative/dspark's step boundary routes, sglang 1.0.0),
its ops on their reference implementations and sglang's code on stand-ins that issue what it issues: everything is
held and launched once with the target verify's inputs, whose replay then launches nothing; whatever breaks the
sequence runs what is held, in order, before it is read."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.speculative.dspark import api, contract

HIP_BACKEND = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
OVERLAP = "sglang.srt.managers.overlap_utils"
SCHEDULER = "sglang.srt.managers.scheduler"
RUNTIME = "sglang.srt.runtime_context"
SPEC_INFO = "sglang.srt.speculative.spec_info"
ROUTES = {
    declared.target.rpartition(".")[2]: declared.route
    for declared in hook.routes()
    if declared.around and declared.route.__module__ == api.__name__
}
OPS = {
    "dspark_step_results": contract.DSPARK_STEP_RESULTS,
    "dspark_relay_gather": contract.DSPARK_RELAY_GATHER,
    "dspark_replay_inputs": contract.DSPARK_REPLAY_INPUTS,
    "dspark_simulated_step": contract.DSPARK_SIMULATED_STEP,
    "dspark_step_inputs": contract.DSPARK_STEP_INPUTS,
}
N, WIDTH, SLOT = 5, 6, 3
I64, I32 = torch.int64, torch.int32
DSPARK = SimpleNamespace(is_dspark=lambda: True, is_none=lambda: False)
NONE_SPEC = SimpleNamespace(is_dspark=lambda: False, is_none=lambda: True)


class DraftMetadata(SimpleNamespace):
    pass


class VerifyMetadata(SimpleNamespace):
    pass


class StandInBackend:
    """SGLang's ``DeepseekV4HipRadixBackend`` stand-in for a graph runner."""

    MAX_SEQ_LEN_FOR_CAPTURE = 1 << 20

    def __init__(self, n, chosen, is_draft):
        self.target_verify_num_draft_tokens = n
        self.cuda_graph_metadata_of_bucket_and_bs = {"verify": {1: chosen}}
        self._is_draft = is_draft
        self.forward_metadata = None

    def _uses_dspark_draft_window(self):
        return self._is_draft

    def _refresh_fp4_prefill_workspace(self, batch):
        return None

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        return None


class Executor:
    """SGLang's ``TargetVerifyExecutor`` stand-in for simulated acceptance draws."""

    def __init__(self):
        self.verify_epilogue = SimpleNamespace(sim_seed_buf=torch.zeros(1, dtype=I32))
        self._simulated_correct_len = torch.zeros(1, dtype=I64)
        self._simulated_acc_len_rng = torch.Generator().manual_seed(5)
        self._simulate_acc_len = 4.0
        self.gamma = N

    def drawn(self) -> tuple[int, int]:
        return int(self._simulated_correct_len), int(self.verify_epilogue.sim_seed_buf)


class Runner(SimpleNamespace):
    """A graph runner of ``n`` tokens a request: its buffers, its captured metadata and its attention backend."""

    def __init__(self, n, shared, metadata, is_draft):
        buffers = {
            name: torch.full((4 * n,), -1) for name in ("input_ids", "positions", "out_cache_loc")
        } | shared
        slots = {
            name: SimpleNamespace(buffer=b, padding_policy=SimpleNamespace(name="ZERO"))
            for name, b in buffers.items()
        }
        chosen = metadata(
            block_size=n,
            out_cache_loc=torch.full((n,), -1, dtype=I32),
            req_pool_indices=shared["req_pool_indices"][:1],
            seq_lens=shared["seq_lens"][:1],
            extend_seq_lens="stale",
        )
        super().__init__(
            buffers=buffers,
            chosen=chosen,
            buffer_registry=SimpleNamespace(get_slot=slots.__getitem__),
            model_runner=SimpleNamespace(
                is_draft_worker=is_draft, lora_manager=None, hisparse_coordinator=None
            ),
            attn_backend=StandInBackend(n, chosen, is_draft),
            enable_two_batch_overlap=False,
        )
        self._metadata_glue = None
        self._verify_checkpoint_ids = None

    __hash__ = object.__hash__


class Step:
    """sglang's side of a server's DSpark steps, each piece called through its route."""

    def __init__(self, launched):
        self.launched = launched  # the ops and sglang's own launches, in order
        self.relay = SimpleNamespace(
            new_seq_lens_buf=torch.arange(100, 108),
            output_tokens_buf=torch.arange(7000, 7008),
            spec_algo=DSPARK,
            needs_cpu_seq_lens=False,
            need_topk=False,
            need_hidden_states=False,
            publish_ready=None,
            _deferred_relay=None,
            takes_deferred_relay=lambda batch: False,
            flush_deferred_relay=lambda: None,
        )
        self.req_to_token = torch.arange(8 * 200, dtype=I32).view(8, 200) * 7
        shared = {name: torch.full((4,), -1) for name in ("req_pool_indices", "seq_lens")}
        self.draft = Runner(N, shared, DraftMetadata, True)
        self.verify = Runner(WIDTH, shared, VerifyMetadata, False)
        self.draft_ids = torch.tensor([[-1, 11, 12, 13, 14]])
        self.verify_ids = self.verify.buffers["input_ids"][:WIDTH].view(1, WIDTH)
        self.executor = Executor()
        self.draws = []
        self.last_sources = []
        self.drop_ticket = False

    def _own(self, name, result=None):
        def orig(*args, **kwargs):
            self.launched.append(name)
            return result() if callable(result) else result

        return orig

    def results(self, n_reqs=1):
        sources = (
            torch.arange(n_reqs * WIDTH) + 40,
            torch.full((n_reqs,), 4, dtype=I32),
            torch.full((n_reqs,), 5, dtype=I32),
        )
        self.last_sources = list(sources)
        result = SimpleNamespace(
            next_token_ids=sources[0],
            accept_lens=sources[1],
            block_accept_lens=sources[2],
            logits_output=None,
            copy_done=None,
            copy_auxiliary_output_to_cpu=lambda: None,
        )
        ROUTES["copy_to_cpu"](self._own("sglang results"), result, False)
        return result

    def resolve(self, indices=(SLOT,), batch=None):
        fi = torch.tensor(indices)
        spec = SimpleNamespace(future_indices=fi, future_dsa_topk_indices_available=False)
        batch = batch or SimpleNamespace(
            spec_info=spec,
            req_pool_indices=fi.clone(),
            enable_overlap=True,
            spec_algorithm=DSPARK,
            prefill_input_ids_cpu=None,
        )
        ROUTES["resolve_seq_lens_cpu"](self._own("sglang lens"), self.relay, batch, stream_ordered=True)
        ROUTES["_resolve_spec_extras"](self._own("sglang extras"), self.relay, batch)
        return batch

    def window(self, batch):
        positions = torch.full((1, WIDTH), -1)
        anchor = batch.spec_info.bonus_tokens

        def orig(
            rows,
            req_to_token,
            start,
            bs,
            width,
            device,
            *,
            full_v2p=None,
            swa_v2p=None,
            full_out=None,
            swa_out=None,
            page_size=1,
            positions_out=None,
            anchor_src=None,
            anchor_out=None,
        ):
            self.launched.append("sglang window")
            positions_out.copy_(start.view(-1, 1) + torch.arange(width))
            anchor_out[:, 0] = anchor_src
            return req_to_token[rows, positions_out[0]].to(I64)

        slots = ROUTES["assign_extend_cache_locs_uniform_func"](
            orig,
            batch.req_pool_indices,
            self.req_to_token,
            batch.seq_lens,
            1,
            WIDTH,
            "cpu",
            positions_out=positions,
            anchor_src=anchor.view(-1),
            anchor_out=self.draft_ids,
        )
        return positions, slots

    def replay(self, runner, ids, positions, slots, batch):
        """``load_batch`` to the replay metadata; whether AKLR's metadata prep took it."""
        sources = dict(
            input_ids=ids,
            positions=positions,
            out_cache_loc=slots,
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
        )
        forward_batch = SimpleNamespace(
            spec_algorithm=DSPARK,
            input_embeds=None,
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
            batch_size=1,
            ragged_verify_layout=None,
            seq_lens_cpu=None,
            out_cache_loc=slots,
            req_pool_indices=runner.buffers["req_pool_indices"],
            seq_lens=runner.buffers["seq_lens"],
        )

        def copies(dsts, srcs):
            self.launched.append("sglang fill")
            for dst, src in zip(dsts, srcs):
                dst.copy_(src)

        def metadata(backend, forward_batch, in_capture=False):
            self.launched.append("sglang metadata")
            runner.chosen.out_cache_loc.copy_(forward_batch.out_cache_loc)

        def load(self_, forward_batch, pp_proxy_tensors=None):
            dsts = [runner.buffers[name][: src.numel()] for name, src in sources.items()]
            ROUTES["_grouped_foreach_copy_"](copies, dsts, list(sources.values()))
            ROUTES["init_forward_metadata_out_graph"](metadata, runner.attn_backend, forward_batch)

        ROUTES["load_batch"](load, runner, forward_batch)

    def simulate(self):
        def orig(executor):
            raise AssertionError("sglang's own fills")

        ROUTES["begin_simulated_step"](orig, self.executor)
        self.draws.append(self.executor.drawn())

    def decode(self):
        """A whole step; its results, held or not."""
        batch = self.resolve()
        positions, slots = self.window(batch)
        self.replay(self.draft, self.draft_ids.flatten(), positions[:, :N].reshape(-1), slots[:N], batch)
        self.verify_ids.copy_(torch.cat([self.draft_ids[:, :1], torch.arange(900, 900 + N).view(1, N)], 1))
        self.simulate()
        self.replay(self.verify, self.verify_ids.reshape(-1), positions.reshape(-1), slots, batch)
        self.check()
        return self.results()

    def check(self):
        """Both graphs' inputs are the relay's request's."""
        start, bonus = int(self.relay.new_seq_lens_buf[SLOT]), int(self.relay.output_tokens_buf[SLOT])
        positions = torch.arange(start, start + WIDTH)
        slots = self.req_to_token[SLOT, positions].to(I64)
        for runner, n, ids in (
            (self.draft, N, [bonus, 11, 12, 13, 14]),
            (self.verify, WIDTH, [bonus, *range(900, 900 + N)]),
        ):
            assert runner.buffers["input_ids"][:n].tolist() == ids
            assert torch.equal(runner.buffers["positions"][:n], positions[:n])
            assert torch.equal(runner.buffers["out_cache_loc"][:n], slots[:n])
            assert torch.equal(runner.chosen.out_cache_loc, slots[:n].to(I32))
            assert runner.buffers["req_pool_indices"][0] == SLOT
            assert runner.buffers["seq_lens"][0] == start

    def advance(self):
        self.relay.new_seq_lens_buf += 5
        self.relay.output_tokens_buf += 1


@pytest.fixture
def step(monkeypatch):
    launched = []

    def op(name, declared):
        def run(**call):
            launched.append(name.removeprefix("dspark_"))
            if name in state.refuses:
                return FallbackReason.NO_SCHEMA
            given = dict.fromkeys(declared.inputs) | call  # what the call leaves out is None
            for key, value in declared.reference.reference(**given).items():
                call[key].copy_(value)
            if name == "dspark_step_inputs" and state.drop_ticket:
                call["results_done"].zero_()
            return None

        run.fallback_reason = lambda **call: None
        return run

    for name, declared in OPS.items():
        monkeypatch.setattr(api, name, op(name, declared))
    monkeypatch.setattr(
        api,
        "host_buffer",
        lambda nbytes, device: (lambda b: (b, b.view(-1)))(torch.zeros(nbytes, dtype=torch.uint8)),
    )
    monkeypatch.setattr(torch.version, "hip", "7.15")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(api, "serves_flash", lambda: True)
    read_by = []
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: read_by.append(self.data_ptr()))
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    recorded = SimpleNamespace(record=lambda stream=None: None, synchronize=lambda: None, query=lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", lambda: recorded)

    backend = ModuleType(HIP_BACKEND)
    backend.DeepseekV4HipRadixBackend = StandInBackend
    backend.DSV4RawDSparkDraftMetadata, backend.DSV4RawVerifyMetadata = DraftMetadata, VerifyMetadata
    vars(backend).update(_GraphBucket=SimpleNamespace(TARGET_VERIFY="verify"))
    verify = ModuleType(VERIFY)
    verify.SIMULATE_ACC_METHOD = "m"
    verify.sample_simulated_acc_len = lambda mean, method, n, generator: int(
        torch.randint(1, n + 1, (1,), generator=generator)
    )
    overlap = ModuleType(OVERLAP)
    resolve_fn = lambda *args, **kwargs: None
    vars(overlap).update(_DEBUG_ASSERT=False, resolve_forward_inputs=resolve_fn)
    scheduler = ModuleType(SCHEDULER)
    scheduler.Scheduler = SimpleNamespace(resolve_forward_inputs=resolve_fn)
    runtime = ModuleType(RUNTIME)
    runtime.get_spec = lambda: SimpleNamespace(speculative_algorithm="DSPARK")
    spec_info = ModuleType(SPEC_INFO)
    spec_info.SpeculativeAlgorithm = SimpleNamespace(from_string=lambda name: DSPARK)
    for mod in (backend, verify, overlap, scheduler, runtime, spec_info):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    state = Step(launched)
    state.refuses, state.read_by = set(), read_by

    def reset_seam():
        ROUTES["can_run_graph"](lambda self, fb: False, state.draft, None)
        ROUTES["resolve_seq_lens_cpu"](
            lambda *a, **k: None,
            state.relay,
            SimpleNamespace(spec_info=None),
            stream_ordered=False,
        )
        launched.clear()
        read_by.clear()

    reset_seam()
    yield state
    reset_seam()


def warmed(step):
    """After the first decode step, whose predecessor held no results: the next is one launch."""
    result = step.decode()
    step.launched.clear()
    step.advance()
    return result


def arrived(result):
    result.copy_done.synchronize()
    assert result.next_token_ids.tolist() == list(range(40, 46))
    assert (result.accept_lens.tolist(), result.block_accept_lens.tolist()) == ([4], [5])


def test_a_step_is_one_launch_and_its_verify_s_replay_none(step):
    before = warmed(step)
    assert before.next_token_ids.tolist() == [0] * WIDTH  # held: not written to host yet
    held = list(step.last_sources)
    for _ in range(3):
        after = step.decode()
        assert step.launched == ["step_inputs"]
        assert {tensor.data_ptr() for tensor in held} <= {
            *step.read_by
        }  # the allocator keeps them for the copy
        held = list(step.last_sources)
        step.read_by.clear()
        assert step.verify.chosen.extend_seq_lens is None
        arrived(before)
        assert step.launched == ["step_inputs"]
        step.launched.clear()
        step.advance()
        before = after


def test_the_simulated_acceptance_is_drawn_once_a_step_in_sglang_s_order(step):
    warmed(step)
    for _ in range(3):
        step.decode()
    rng, expected = torch.Generator().manual_seed(5), []
    for _ in range(4):
        correct_len = int(torch.randint(1, N + 2, (1,), generator=rng)) - 1
        expected.append((correct_len, int(torch.randint(0, 2**31, (1,), generator=rng))))
    assert step.draws == expected


def test_a_draw_before_the_draft_s_replay_is_the_only_one_of_its_step(step):
    warmed(step)
    for _ in range(3):
        batch = step.resolve()
        positions, slots = step.window(batch)
        step.simulate()
        drawn = step.draws[-1]
        step.replay(step.draft, step.draft_ids.flatten(), positions[0, :N], slots[:N], batch)
        assert step.executor.drawn() == drawn
        step.verify_ids[0] = torch.tensor([int(step.draft_ids[0, 0]), *range(900, 900 + N)])
        step.replay(step.verify, step.verify_ids.reshape(-1), positions.reshape(-1), slots, batch)
        step.check()
        step.results()
        step.advance()
    rng, expected = torch.Generator().manual_seed(5), []
    for _ in range(4):
        correct_len = int(torch.randint(1, N + 2, (1,), generator=rng)) - 1
        expected.append((correct_len, int(torch.randint(0, 2**31, (1,), generator=rng))))
    assert step.draws == expected


def test_the_last_step_s_results_are_copied_when_the_host_asks(step):
    result = warmed(step)
    arrived(result)
    assert step.launched == ["step_results"]
    assert not ROUTES["can_run_graph"](lambda self, forward_batch: False, step.draft, None)
    assert step.launched == ["step_results"]


def test_a_step_that_is_not_a_decode_runs_the_held_results_first(step):
    result = warmed(step)
    prefill = SimpleNamespace(
        spec_info=None,
        req_pool_indices=torch.tensor([1]),
        enable_overlap=True,
        spec_algorithm=NONE_SPEC,
        prefill_input_ids_cpu=None,
    )
    step.resolve(batch=prefill)
    assert step.launched == ["step_results", "sglang lens", "sglang extras"]
    arrived(result)


def test_two_requests_take_the_ops_of_the_seams(step):
    warmed(step)
    batch = step.resolve(indices=(SLOT, 1))
    assert step.launched == ["step_results", "relay_gather"]
    assert batch.seq_lens.tolist() == step.relay.new_seq_lens_buf[[SLOT, 1]].tolist()
    assert batch.spec_info.bonus_tokens.tolist() == step.relay.output_tokens_buf[[SLOT, 1]].tolist()
    step.launched.clear()
    step.results(n_reqs=2)
    assert step.launched == ["step_results"]


@pytest.mark.parametrize("refused", [set(), {"dspark_replay_inputs", "dspark_relay_gather"}])
def test_a_refused_launch_runs_what_was_held_in_order(step, refused):
    result = warmed(step)
    step.refuses = {"dspark_step_inputs", *refused}
    step.decode()
    assert step.launched[:4] == ["step_inputs", "simulated_step", "step_results", "relay_gather"]
    assert step.launched[4:6] == ["sglang window", "replay_inputs"]
    arrived(result)
    assert len(step.draws) == 2


def test_a_draft_that_is_not_replayed_reads_what_was_held(step):
    warmed(step)
    batch = step.resolve()
    positions, slots = step.window(batch)
    assert not step.launched
    assert not ROUTES["can_run_graph"](lambda self, forward_batch: False, step.draft, None)
    assert step.launched == ["step_results", "relay_gather", "sglang window"]
    start = int(step.relay.new_seq_lens_buf[SLOT])
    assert positions.tolist() == [list(range(start, start + WIDTH))]
    assert torch.equal(slots, step.req_to_token[SLOT, start : start + WIDTH].to(I64))
    assert step.draft_ids[0, 0] == step.relay.output_tokens_buf[SLOT]


def test_a_verify_whose_ids_are_elsewhere_copies_its_inputs(step):
    step.verify_ids = torch.empty(1, WIDTH, dtype=I64)
    warmed(step)
    step.decode()
    assert step.launched == ["step_inputs", "replay_inputs"]


def test_a_ticket_that_never_comes_is_an_error(step, monkeypatch):
    result = warmed(step)
    step.drop_ticket = True
    step.decode()
    ticks = iter([0.0, 2.0])
    monkeypatch.setattr(api, "time", SimpleNamespace(perf_counter=lambda: next(ticks), sleep=lambda _: None))
    with pytest.raises(RuntimeError, match="without its ticket"):
        result.copy_done.synchronize()


def test_the_draft_graph_writes_the_verify_s_ids_in_place(step):
    sampler = SimpleNamespace(verify_ids=torch.empty(4, WIDTH, dtype=I64))
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(decode_cuda_graph_runner=step.verify))
    )
    assert ROUTES["_maybe_build_draft_sampler"](lambda self: sampler, worker) is sampler
    assert sampler.verify_ids.shape == (4, WIDTH)
    assert sampler.verify_ids.data_ptr() == step.verify.buffers["input_ids"].data_ptr()
