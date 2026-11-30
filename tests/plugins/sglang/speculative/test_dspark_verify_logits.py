# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark's verify logits on a split vocabulary: which graphs keep their shards, what their tail's argmax is,
and when the shards are gathered into SGLang's logits buffer."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang.speculative import dspark_verify_logits as dvl

STRIDE, MAX_BS, HIDDEN, PART, WORLD = 3, 4, 8, 16, 2
VOCAB = PART * WORLD - 3  # the last rank's shard is padded
MAX_ROWS = MAX_BS * STRIDE


def cast_to_float32_logits(logits, out):
    out.copy_(logits)
    return out


class Processor:
    """SGLang's LogitsProcessor on rank 0 of two, as the routes read it: the peer's shard is this rank's,
    negated."""

    use_fp32_lm_head = use_fp32_lm_head_output = False
    rl_on_policy_target = logit_scale = None
    final_logit_softcapping = 0.0
    do_tensor_parallel_all_gather = True
    use_attn_tp_group = do_tensor_parallel_all_gather_dp_attn = use_tp_lm_head_all_to_all = False
    vocab_size = VOCAB

    def __init__(self):
        self.gathers = []

    def _logits_gatherer(self, local):
        self.gathers.append(tuple(local.shape))
        return torch.cat([local, -local], dim=1)


def whole(shard):
    """The float32 logits SGLang's graph leaves of a rank-0 shard."""
    return torch.cat([shard, -shard], dim=1)[:, :VOCAB].float()


@pytest.fixture
def sglang(monkeypatch):
    """SGLang as the routes read it: the processor's module, the parallel context, a built epilogue, the
    target's shared logits buffer and its head; ``capturing`` switches a CUDA graph capture on."""
    module = ModuleType(Processor.__module__ + "_sglang")
    module.should_apply_lm_head_quant_method = lambda lm_head, quant_method: False
    module.cast_to_float32_logits = cast_to_float32_logits
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(Processor, "__module__", module.__name__)
    group = SimpleNamespace(world_size=WORLD, rank_in_group=0)
    parallel = SimpleNamespace(tp_group=group, attn_dp_enabled=False)
    context = ModuleType("sglang.srt.runtime_context")
    context.get_parallel = lambda: parallel
    monkeypatch.setitem(sys.modules, context.__name__, context)
    monkeypatch.delenv(dvl.ENV_VERIFY_LOGITS, raising=False)
    for name in dvl._OBSERVERS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dvl, "_STATE", dvl._State())
    world = SimpleNamespace(
        parallel=parallel,
        processor=Processor(),
        base=torch.full((MAX_ROWS, VOCAB), 7.0),
        lm_head=SimpleNamespace(
            weight=torch.randn(PART, HIDDEN, generator=torch.Generator().manual_seed(0)).bfloat16(),
            tp_size=WORLD,
            shard_indices=SimpleNamespace(org_vocab_start_index=0),
        ),
        capturing=False,
    )
    monkeypatch.setattr(dvl, "_capturing", lambda: world.capturing)
    world.epilogue = epilogue()
    built(world.epilogue)
    return world


def built(epilogue_):
    """SGLang building its verify epilogue, as the route wraps it."""
    dvl._epilogue_init(
        lambda self, **kwargs: None,
        epilogue_,
        max_bs=MAX_BS,
        verify_num_draft_tokens=STRIDE,
        device="cpu",
        tp_sync=None,
    )


def epilogue(**changed):
    values = dict(
        simulate_fold=False,
        _fused_accept_tail=True,
        _accept_tail_bs=(1, 0),
        _serves_accept_tail=lambda bs: True,
    )
    return SimpleNamespace(**{**values, **changed})


def hidden(rows, seed=1):
    return torch.randn(rows, HIDDEN, generator=torch.Generator().manual_seed(seed)).bfloat16()


def get_logits(world, rows, *, verify=True, seed=1, **changed):
    """One ``LogitsProcessor._get_logits`` call through the route: (what it returned, SGLang's own)."""
    metadata = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: verify),
        next_token_logits_buffer=world.base[:rows],
    )
    sglangs = torch.full((rows, VOCAB), -1.0)
    args = {"embedding_bias": None, "use_logits_buffer": True, **changed}
    got = dvl._get_logits(
        lambda *a: sglangs,
        world.processor,
        hidden(rows, seed),
        world.lm_head,
        metadata,
        args["embedding_bias"],
        args["use_logits_buffer"],
    )
    return got, sglangs


def shard(world, rows, seed=1):
    return torch.matmul(hidden(rows, seed), world.lm_head.weight.T)


def tail_hook(world, logits, *, ragged=False, takes_argmax=True, target=None):
    """SGLang's epilogue hook at the end of the capture, through the route: the argmax its tail took."""
    seen = []

    def orig(self, runner, out, forward_batch, num_tokens):
        if takes_argmax:
            seen.append(
                dvl._row_argmax(lambda logits, fused=False: "sglang's argmax", out.next_token_logits, True)
            )

    runner = SimpleNamespace(ragged_verify_mode=ragged, model_runner=SimpleNamespace(is_draft_worker=False))
    out = SimpleNamespace(next_token_logits=logits, hidden_states=object())
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: True), batch_size=logits.shape[0] // STRIDE
    )
    dvl._capture_hook(orig, target or world.epilogue, runner, out, batch, logits.shape[0])
    return seen


def capture(world, rows, monkeypatch, seed=1, **hook):
    """A static verify graph's capture: its logits, then its tail hook; returns the tail's argmax."""
    monkeypatch.setattr(
        dvl,
        "shard_argmax",
        lambda shard, *, valid, start, gather: ("the ranks' best", shard.clone(), valid, start),
    )
    world.capturing = True
    try:
        logits, _ = get_logits(world, rows, seed=seed)
        return tail_hook(world, logits, **hook)
    finally:
        world.capturing = False


def warm(world):
    """The eager run before the captures, at the largest batch."""
    return get_logits(world, MAX_ROWS)


def test_the_eager_run_before_the_captures_is_sglangs_and_sizes_the_shards(sglang):
    got, sglangs = warm(sglang)
    assert got is sglangs
    assert dvl._STATE.shards.shape == (MAX_ROWS, PART) and dvl._STATE.shards.dtype == torch.bfloat16
    assert (dvl._STATE.valid, dvl._STATE.start) == (PART, 0)


def test_a_captured_verify_graph_keeps_its_shard_and_leaves_the_buffer_unwritten(sglang, monkeypatch):
    warm(sglang)
    rows = 2 * STRIDE
    (argmax,) = capture(sglang, rows, monkeypatch)
    name, taken_shard, valid, start = argmax
    assert name == "the ranks' best" and (valid, start) == (PART, 0)
    assert torch.equal(taken_shard, shard(sglang, rows))
    assert torch.equal(sglang.base, torch.full_like(sglang.base, 7.0))
    assert sglang.processor.gathers == []
    assert dvl._STATE.fused and dvl._STATE.sizes == {rows}


def test_the_last_ranks_shard_counts_its_columns_inside_the_vocabulary(sglang):
    sglang.parallel.tp_group.rank_in_group = 1
    sglang.lm_head.shard_indices.org_vocab_start_index = PART
    warm(sglang)
    assert (dvl._STATE.valid, dvl._STATE.start) == (VOCAB - PART, PART)


@pytest.mark.parametrize(
    "refused",
    [
        "the switch",
        "no epilogue",
        "simulate fold",
        "no fused tail",
        "a tail of some batch sizes",
        "an observer",
        "dp attention",
        "a soft cap",
        "a bias",
        "an fp32 head",
        "a quantized head",
        "shards out of order",
        "not a verify",
    ],
)
def test_other_setups_gather_as_sglang_does(sglang, monkeypatch, refused):
    changed, verify = {}, True
    if refused == "the switch":
        monkeypatch.setenv(dvl.ENV_VERIFY_LOGITS, "0")
        monkeypatch.setattr(dvl, "_STATE", dvl._State())
        built(sglang.epilogue)
    elif refused == "no epilogue":
        monkeypatch.setattr(dvl, "_STATE", dvl._State())
    elif refused == "simulate fold":
        sglang.epilogue.simulate_fold = True
    elif refused == "no fused tail":
        sglang.epilogue._fused_accept_tail = False
    elif refused == "a tail of some batch sizes":
        sglang.epilogue._accept_tail_bs = (2, 0)
    elif refused == "an observer":
        monkeypatch.setenv(dvl._OBSERVERS[0], "/tmp/sts")
    elif refused == "dp attention":
        sglang.parallel.attn_dp_enabled = True
    elif refused == "a soft cap":
        sglang.processor.final_logit_softcapping = 30.0
    elif refused == "a bias":
        changed["embedding_bias"] = torch.zeros(1)
    elif refused == "an fp32 head":
        sglang.processor.use_fp32_lm_head_output = True
    elif refused == "a quantized head":
        sys.modules[Processor.__module__].should_apply_lm_head_quant_method = lambda lm_head, quant_method: (
            True
        )
    elif refused == "shards out of order":
        sglang.lm_head.shard_indices.org_vocab_start_index = PART
    elif refused == "not a verify":
        verify = False
    warm(sglang)
    sglang.capturing = True
    got, sglangs = get_logits(sglang, STRIDE, verify=verify, **changed)
    assert got is sglangs
    assert dvl._STATE.pending is None and not dvl._STATE.fused


def test_once_a_graph_gathers_as_sglang_every_graph_does(sglang):
    warm(sglang)
    sglang.capturing = True
    sglang.processor.final_logit_softcapping = 30.0
    get_logits(sglang, 2 * STRIDE)
    sglang.processor.final_logit_softcapping = 0.0
    got, sglangs = get_logits(sglang, STRIDE)
    assert got is sglangs and dvl._STATE.off is not None


def test_a_graph_that_cannot_keep_its_shards_after_one_that_did_stops_the_start(sglang, monkeypatch):
    warm(sglang)
    capture(sglang, 2 * STRIDE, monkeypatch)
    sglang.capturing = True
    sglang.processor.final_logit_softcapping = 30.0
    with pytest.raises(RuntimeError, match="cannot keep its logits on the shards"):
        get_logits(sglang, STRIDE)


def test_a_ragged_graphs_tail_reads_the_whole_logits_gathered_in_the_graph(sglang, monkeypatch):
    warm(sglang)
    rows = 2 * STRIDE
    assert capture(sglang, rows, monkeypatch, ragged=True) == ["sglang's argmax"]
    assert torch.equal(sglang.base[:rows], whole(shard(sglang, rows)))
    assert not dvl._STATE.fused and dvl._STATE.off is not None
    # and the graphs after it are SGLang's
    sglang.capturing = True
    got, sglangs = get_logits(sglang, STRIDE)
    assert got is sglangs


def test_a_static_tail_that_does_not_take_the_argmax_stops_the_start(sglang, monkeypatch):
    warm(sglang)
    with pytest.raises(RuntimeError, match="did not take its row argmax"):
        capture(sglang, STRIDE, monkeypatch, takes_argmax=False)


def test_a_capture_that_never_reached_its_tail_hook_stops_the_start(sglang):
    warm(sglang)
    sglang.capturing = True
    get_logits(sglang, 2 * STRIDE)
    with pytest.raises(RuntimeError, match="without its epilogue's capture hook"):
        get_logits(sglang, STRIDE)


def test_an_argmax_of_other_logits_is_sglangs(sglang, monkeypatch):
    warm(sglang)
    capture(sglang, STRIDE, monkeypatch)
    assert dvl._row_argmax(lambda logits, fused=False: "sglang's argmax", sglang.base[:STRIDE], True) == (
        "sglang's argmax"
    )


def step(world, rows, *, armed=True, graph=True, logprob=False, begun=True, seed=1):
    """A verify step's forward through the routes: the graph of ``rows`` replays (its shard written, as its
    captured matmul writes it), then the step's logits are settled."""
    bs = rows // STRIDE
    executor = SimpleNamespace(verify_epilogue=world.epilogue)
    if begun:
        dvl._begin_static_step(lambda self, bs, armed: None, world.epilogue, bs, armed)

    def orig(self, *, batch, verify_input, seq_lens_cpu_backup, seq_lens_sum_backup):
        dvl._STATE.shards[:rows] = shard(world, rows, seed)
        return SimpleNamespace(
            logits_output=SimpleNamespace(next_token_logits=world.base[:rows]), can_run_cuda_graph=graph
        )

    dvl._forward_prepared_verify(
        orig,
        executor,
        batch=SimpleNamespace(return_logprob=logprob),
        verify_input=None,
        seq_lens_cpu_backup=None,
        seq_lens_sum_backup=None,
    )


def test_a_step_of_the_graphs_own_greedy_accept_gathers_nothing(sglang, monkeypatch):
    warm(sglang)
    capture(sglang, 2 * STRIDE, monkeypatch)
    step(sglang, 2 * STRIDE)
    assert sglang.processor.gathers == []
    assert torch.equal(sglang.base, torch.full_like(sglang.base, 7.0))


@pytest.mark.parametrize(
    "reads", ["an accept that is not folded", "logprobs", "a step SGLang did not begin as static"]
)
def test_a_step_that_reads_its_logits_gets_them_as_sglangs_graph_leaves_them(sglang, monkeypatch, reads):
    warm(sglang)
    rows = 2 * STRIDE
    capture(sglang, rows, monkeypatch)
    step(
        sglang,
        rows,
        seed=5,
        armed=reads != "an accept that is not folded",
        logprob=reads == "logprobs",
        begun=reads != "a step SGLang did not begin as static",
    )
    assert sglang.processor.gathers == [(rows, PART)]
    assert torch.equal(sglang.base[:rows], whole(shard(sglang, rows, 5)))
    assert torch.equal(sglang.base[rows:], torch.full_like(sglang.base[rows:], 7.0))


def test_a_padded_step_gets_every_row_of_the_graph_that_ran(sglang, monkeypatch):
    warm(sglang)
    capture(sglang, 4 * STRIDE, monkeypatch)
    capture(sglang, 2 * STRIDE, monkeypatch)
    executor = SimpleNamespace(verify_epilogue=sglang.epilogue)
    dvl._STATE.shards[: 4 * STRIDE] = shard(sglang, 4 * STRIDE, 9)
    result = SimpleNamespace(
        logits_output=SimpleNamespace(next_token_logits=sglang.base[: 3 * STRIDE]), can_run_cuda_graph=True
    )
    assert dvl.settle(executor, SimpleNamespace(return_logprob=False), result, (3, False))
    assert torch.equal(sglang.base, whole(shard(sglang, 4 * STRIDE, 9)))


def test_an_eager_step_is_left_alone(sglang, monkeypatch):
    warm(sglang)
    capture(sglang, 2 * STRIDE, monkeypatch)
    step(sglang, 2 * STRIDE, armed=False, graph=False)
    assert sglang.processor.gathers == []


def test_a_step_is_folded_only_when_sglang_began_it(sglang, monkeypatch):
    """The mark of one static step does not reach the next forward."""
    warm(sglang)
    rows = 2 * STRIDE
    capture(sglang, rows, monkeypatch)
    step(sglang, rows)
    step(sglang, rows, begun=False)
    assert sglang.processor.gathers == [(rows, PART)]


@pytest.mark.gfx950
@pytest.mark.parametrize("vocab", [2 * 64640, 2 * 64640 - 37], ids=["whole shards", "a padded last shard"])
@pytest.mark.parametrize("rows", [1, 6, 192])
def test_the_ranks_best_is_torchs_argmax_of_the_whole_row(vocab, rows):
    """Ties to the lowest index, a row of -inf, a NaN first and the vocabulary's last column, on either
    rank; and SGLang's fused row_argmax where it defines one (no NaN)."""
    from sglang.kernels.ops.speculative.dspark.dspark_accept import _row_argmax

    part, world, device = 64640, 2, torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(rows)
    full = (torch.randn(rows, vocab, generator=g, device=device) * 4).bfloat16()
    full[0, 5] = full[0].max()
    full[0, vocab - 1] = full[0, 5]
    if rows > 1:
        full[1, :] = float("-inf")
    if rows > 3:
        full[2, 70000] = full[2, 100] = float("nan")
        full[3, vocab - 1] = 1e4
    padded = torch.full((rows, part * world), 123.0, device=device, dtype=torch.bfloat16)
    padded[:, :vocab] = full
    shards = [padded[:, r * part : (r + 1) * part].contiguous() for r in range(world)]
    valid = [max(0, min(part, vocab - r * part)) for r in range(world)]

    def partials_of(rank):
        kept = []
        dvl.shard_argmax(
            shards[rank],
            valid=valid[rank],
            start=rank * part,
            gather=lambda p: (kept.append(p.clone()), torch.cat([p] * world))[1],
        )
        return kept[0]

    want = torch.argmax(full.float(), dim=-1)
    sglangs = _row_argmax(full.float(), fused=True)
    finite = ~full.float().isnan().any(dim=1)
    for rank in range(world):
        got = dvl.shard_argmax(
            shards[rank],
            valid=valid[rank],
            start=rank * part,
            gather=lambda own, rank=rank: torch.cat(
                [own if r == rank else partials_of(r) for r in range(world)]
            ),
        )
        assert torch.equal(got, want)
        assert torch.equal(got[finite], sglangs[finite])
