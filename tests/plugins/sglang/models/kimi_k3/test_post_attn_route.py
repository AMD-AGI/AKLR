# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The K3 / K3.1 post_attn route of SGLang's own path: what it decides before capture, the same on every TP rank,
which steps it routes, and that it stands aside where SGLang's monokernel is on."""

import sys
from collections import namedtuple
from types import ModuleType, SimpleNamespace

import pytest

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_indexer import api as indexer_api
from aklr.plugins.sglang.models.kimi_k3 import api, dsa_front_route
from aklr.plugins.sglang.models.kimi_k3 import post_attn_route as route

K3 = "KimiK3ForConditionalGeneration"


def _runner(arch: str = K3, *, draft: bool = False):
    return SimpleNamespace(model=type(arch, (), {})(), is_draft_worker=draft)


def _batch(requests: int, rows: int, *, verify: bool = True):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: verify),
        batch_size=requests,
        input_ids=SimpleNamespace(shape=(rows,)),
    )


def test_hooks_the_step_after_the_load_of_1_0_0_around_sglangs_own():
    (declared,) = (r for r in hook.routes() if r.route is route.install_after_load)
    target = "sglang.srt.model_executor.model_runner.ModelRunner.maybe_warmup_bf16_gemms"
    assert declared.target == target
    assert declared.versions == ("1.0.0",) and declared.around


@pytest.mark.parametrize(("arch", "installs"), [(K3, True), ("DeepseekV3ForCausalLM", False)])
def test_installs_before_sglangs_own_step_and_returns_its_result(monkeypatch, arch, installs):
    order = []
    monkeypatch.setattr(route, "install", lambda runner: order.append("install") or [])
    assert route.install_after_load(lambda runner: order.append("sglang") or "own", _runner(arch)) == "own"
    assert order == (["install", "sglang"] if installs else ["sglang"])


@pytest.mark.parametrize(
    ("widths", "tokens", "capture_bs", "shapes"),
    [
        ((8, 16), 8, [1, 2, 4], {(1, 8), (2, 16)}),
        ((5, 10), 5, [2, 4], {(2, 10)}),
        ((8, 16), 8, [4], set()),
        ((8, 16), 8, [], {(1, 8), (2, 16)}),
        ((8, 16), 3, [1, 2], set()),
    ],
)
def test_step_shapes_are_the_widths_with_a_graph_of_their_own(widths, tokens, capture_bs, shapes):
    assert route.step_shapes(widths, tokens, capture_bs) == frozenset(shapes)


def test_every_rank_must_be_able_and_name_the_same_shapes():
    served = frozenset({(1, 8)})
    assert route.agreed([([], served)] * 8) == ([], served)
    reasons, shapes = route.agreed([([], served)] * 7 + [(["no A8W4"], served)])
    assert shapes == frozenset() and reasons == ["rank 7: no A8W4"]
    reasons, shapes = route.agreed([([], served)] * 7 + [([], frozenset({(2, 16)}))])
    assert shapes == frozenset() and "different step shapes" in reasons[0]
    reasons, shapes = route.agreed([([], frozenset())] * 8)
    assert shapes == frozenset() and reasons


def test_routes_only_verify_steps_of_an_agreed_shape():
    served = frozenset({(1, 8), (2, 16)})
    assert route.routed_rows(_batch(1, 8), served) == 8
    assert route.routed_rows(_batch(2, 16), served) == 16
    assert route.routed_rows(_batch(2, 8), served) is None
    assert route.routed_rows(_batch(3, 24), served) is None
    assert route.routed_rows(_batch(1, 8, verify=False), served) is None
    assert route.routed_rows(_batch(1, 8), frozenset()) is None


def _never(*_):
    raise AssertionError("no rank may be asked here")


def test_the_default_kernel_is_the_fp32_post_attn():
    from aklr.plugins.sglang.models.kimi_k3.post_attn.api import kimi_k3_post_attn

    assert route.default_kernel() is kimi_k3_post_attn


@pytest.mark.parametrize(
    ("runner", "mono", "why"),
    [
        (_runner(), True, "--enable-amd-monokernel"),
        (_runner(draft=True), False, "draft"),
        (_runner("LlamaForCausalLM"), False, "not Kimi"),
    ],
)
def test_stands_aside_before_any_collective(runner, mono, why):
    forward = getattr(runner.model, "forward", None)
    reasons = route.install(runner, kernel=_never, gather=_never, mono_enabled=lambda: mono)
    assert why in reasons[0]
    assert getattr(runner.model, "forward", None) is forward


class OwedHandle:
    """Stands for sglang's OwedOutput where sglang is absent: what a layer hands on while its sum is owed, with
    nothing a tensor has."""

    __slots__ = ("contribution",)

    def __init__(self, contribution):
        self.contribution = contribution


def owed_output():
    try:
        from sglang.srt.layers.layer_boundary.residual.stream import OwedOutput
    except ImportError:
        return OwedHandle(object())
    return OwedOutput(object())


HIDDEN, O_COLS = 64, 16


class FakeLayer:
    """A covered decoder layer as the routed forward drives it: its boundary's read, its attention up to o_proj."""

    def __init__(self, idx: int, n_blocks: int, new_block: bool, bank: SimpleNamespace):
        import torch

        self.layer_idx, self.variant, self.bank = idx, (n_blocks, new_block), bank
        self.mlp = SimpleNamespace(experts=object())
        o_proj = SimpleNamespace(weight=torch.zeros(HIDDEN, O_COLS), quant_method=SimpleNamespace())
        self.self_attn = SimpleNamespace(o_proj=o_proj)
        self.attn_boundary = SimpleNamespace(prepare=self.prepare)

    def prepare(self, hidden_states, forward_batch, capture_gathered=None):
        import torch

        n_blocks, new_block = self.variant
        self.bank.num_valid_blocks = n_blocks
        rows = forward_batch.input_ids.shape[0]
        forward_batch.residual = None if new_block else torch.ones(rows, HIDDEN)
        return torch.zeros(rows, HIDDEN)

    def _run_self_attn(self, x, positions, forward_batch, zero_allocator):
        import torch

        return self.self_attn.o_proj.quant_method.apply(
            self.self_attn.o_proj, torch.zeros(x.shape[0], O_COLS)
        )

    def forward(self, positions, hidden_states, forward_batch, zero_allocator, capture_gathered=None):
        return "sglang's own layer"


def stand_in_sglang(
    monkeypatch, tokens: int, *, pp_size=1, features=(), moe_falls_back=False, world_size=8
) -> None:
    """The sglang modules and the monokernel spec's checks the route reads, stood in for: a TP8 server of
    ``pp_size`` stages with ``features`` in use."""
    import torch.distributed

    from aklr.plugins.sglang.models import moe_blocks
    from aklr.plugins.sglang.monokernels import kimik3

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: world_size)
    monkeypatch.setattr(moe_blocks, "runtime_falls_back", lambda: moe_falls_back)
    Feature = namedtuple("Feature", "name value")  # hashable, as SGLang's enum members are
    in_use = {Feature(f, f) for f in features}
    binding = SimpleNamespace(features_in_use=lambda cfg: in_use)
    for name in ("sglang.srt.kernel_plugins", "sglang.srt.kernel_plugins.amd"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(binding=binding))
    monkeypatch.setitem(sys.modules, "sglang.srt.kernel_plugins.amd.binding", binding)

    graph = SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[1, 2])))
    context = SimpleNamespace(
        get_parallel=lambda: SimpleNamespace(tp_size=8, pp_size=pp_size),
        get_server_args=lambda: None,
        get_exec=lambda: SimpleNamespace(graph=graph),
        get_spec=lambda: SimpleNamespace(speculative_num_draft_tokens=tokens),
    )
    batch = SimpleNamespace(
        written_residual=lambda forward_batch: forward_batch.residual,
        set_written=lambda hidden_states, forward_batch: hidden_states,
    )
    spec = SimpleNamespace(
        SPEC=SimpleNamespace(features=frozenset()),
        SPEC_K31=SimpleNamespace(features=frozenset()),
        config_disable_reasons=lambda *_: [],
        layer_reasons=lambda *_: [],
        variant=lambda layer: layer.variant,
        layer_call_args=lambda layer: {"o_weight": layer.self_attn.o_proj.weight},
        stand_in_call=lambda rows, n_blocks, new_block, device, tp_size: {
            "warm": (rows, n_blocks, new_block)
        },
    )
    names = ("sglang", "srt", "layers", "layer_boundary", "residual")
    for depth in range(1, len(names) + 1):
        name = ".".join(names[:depth])
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(batch=batch))
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", context)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.layer_boundary.residual.batch", batch)
    monkeypatch.setitem(sys.modules, "aklr.plugins.sglang.monokernels.kimik3.spec", spec)
    monkeypatch.setattr(kimik3, "spec", spec, raising=False)
    stand_in_module(monkeypatch, [])


def fake_kernel(declined=()):
    """(kernel, its launches): a stand-in api that declines the (rows, bank rows) of ``declined`` when asked, as a
    schema without a measured value there does."""
    from aklr.core.runtime.dispatch import FallbackReason

    launches = []

    def kernel(**call):
        launches.append(call)
        return call.get("out")

    kernel.fallback_reason = lambda **call: (
        FallbackReason.NOT_MEASURED if call["warm"][:2] in declined else None
    )
    kernel.serving = lambda **call: SimpleNamespace(misc={"module_name": KERNEL_MODULE})
    return kernel, launches


KERNEL_MODULE = "post_attn_kernel_stand_in"


def stand_in_module(monkeypatch, log: list, *, prepare_raises=None, connect_raises=None):
    """The served kernel's module: what ``prepare`` and ``connect`` were asked for goes into ``log``."""
    module = ModuleType(KERNEL_MODULE)

    def prepare(**call):
        log.append(("prepare", call["warm"]))
        if prepare_raises:
            raise prepare_raises
        return "offer of rank 0"

    def connect(device, tp_size, offers):
        log.append(("connect", tp_size, list(offers)))
        if connect_raises:
            raise connect_raises

    module.prepare, module.connect = prepare, connect
    monkeypatch.setitem(sys.modules, KERNEL_MODULE, module)
    return module


def model_runner(arch, layers, bank, forward):
    model = type(arch, (), {})()
    model.forward = forward
    backbone = SimpleNamespace(layers=layers, attn_bank=SimpleNamespace(require=lambda: bank))
    model.language_model = SimpleNamespace(model=backbone)
    return SimpleNamespace(model=model, is_draft_worker=False, model_config=SimpleNamespace(hf_config=None))


class MissingLayer:
    """As SGLang's PPMissingLayer: a stand-in with nothing of a layer."""

    def __getattr__(self, name):
        raise AssertionError(f"layer.{name} read")


@pytest.mark.parametrize(
    ("server", "why"),
    [
        ({"pp_size": 2}, "pipeline parallelism"),
        ({"world_size": 16}, "a default group of 16 ranks"),
        ({"features": ("lora",)}, "lora is in use"),
        ({"moe_falls_back": True}, "MoE settings"),
    ],
)
def test_stands_aside_on_a_server_setup_it_cannot_serve(monkeypatch, server, why):
    stand_in_sglang(monkeypatch, 8, **server)
    runner = model_runner(K3, [MissingLayer()], None, lambda *a: "sglang's own")
    forward = runner.model.forward
    reasons = route.install(
        runner, kernel=_never, gather=lambda state: [state] * 8, mono_enabled=lambda: False
    )
    assert why in reasons[0]
    assert runner.model.forward is forward


def test_one_unmeasured_point_at_16_rows_leaves_8_rows_routed(monkeypatch, caplog):
    import torch

    stand_in_sglang(monkeypatch, 8)
    bank = SimpleNamespace(num_valid_blocks=0, block_residual=torch.zeros(1))
    layers = [FakeLayer(1, 1, False, bank), FakeLayer(2, 2, True, bank)]
    kernel, launches = fake_kernel(declined={(16, 2)})  # one of the two layer variants

    def forward(input_ids, positions, forward_batch):
        hidden = torch.zeros(1)
        for layer in layers:
            hidden = layer.forward(positions, hidden, forward_batch, None)
        return hidden

    runner = model_runner(K3, layers, bank, forward)
    why = route.install(runner, kernel=kernel, gather=lambda state: [state] * 8, mono_enabled=lambda: False)
    assert why == []
    assert "left to SGLang: rank 0: 16 rows, 2 bank rows, starting a block: not_measured" in caplog.text
    assert "step shapes (requests, rows) [(1, 8)]" in caplog.text
    assert [c["warm"] for c in launches] == [(8, 1, False), (8, 2, True)]  # no launch of the declined width
    launches.clear()
    assert runner.model.forward(None, None, _batch(2, 16)) == "sglang's own layer"
    assert launches == []
    runner.model.forward(None, None, _batch(1, 8))
    assert len(launches) == 2


@pytest.mark.parametrize("declining", [(8,), (16,)])
def test_a_width_one_rank_declines_is_left_to_sglang_on_every_rank(monkeypatch, declining):
    import torch

    stand_in_sglang(monkeypatch, 8)
    bank = SimpleNamespace(num_valid_blocks=0, block_residual=torch.zeros(1))
    layers = [FakeLayer(1, 1, False, bank)]
    kernel, launches = fake_kernel()

    def gather(state):
        # the decline reports are the only mappings gathered: rank 7's says it declines ``declining``
        if isinstance(state, dict):
            return [state] * 7 + [{(w // 8, w): f"{w} rows: not_measured" for w in declining}]
        return [state] * 8

    runner = model_runner(K3, layers, bank, lambda *a: None)
    assert route.install(runner, kernel=kernel, gather=gather, mono_enabled=lambda: False) == []
    assert {c["warm"][0] for c in launches} == {8, 16} - set(declining)


@pytest.mark.parametrize("parted", [True, False])
def test_a_warm_up_launch_that_fails_on_some_ranks_alone_ends_the_start(monkeypatch, parted):
    import torch

    stand_in_sglang(monkeypatch, 8)
    bank = SimpleNamespace(num_valid_blocks=0, block_residual=torch.zeros(1))
    layers = [FakeLayer(1, 1, False, bank)]
    kernel, _ = fake_kernel()

    def failing(**call):
        raise MemoryError("no room")

    failing.fallback_reason, failing.serving = kernel.fallback_reason, kernel.serving

    def gather(state):
        # rank 0 failed at its first launch; its peers either went past it or failed there too
        if isinstance(state, tuple) and isinstance(state[0], str):
            return [state] + [None if parted else state] * 7
        return [state] * 8

    runner = model_runner(K3, layers, bank, lambda *a: None)
    forward = runner.model.forward

    def install():
        return route.install(runner, kernel=failing, gather=gather, mono_enabled=lambda: False)

    if parted:
        # the other ranks are inside a launch that waits for rank 0: nothing on the host can call it back
        with pytest.raises(RuntimeError, match="warm-up launches parted: rank 0: 8 rows, 1 bank rows"):
            install()
    else:
        reasons = install()
        assert len(reasons) == 8 and "MemoryError" in reasons[7]
    assert runner.model.forward is forward


@pytest.mark.parametrize(
    ("arch", "tokens", "requests", "rows"),
    [
        (K3, 8, 1, 8),
        (K3, 8, 2, 16),
        ("KimiK31ForConditionalGeneration", 5, 1, 5),
        ("KimiK31ForConditionalGeneration", 5, 2, 10),
    ],
)
def test_a_routed_step_takes_a_stream_that_still_owes_a_sum(monkeypatch, arch, tokens, requests, rows):
    import torch

    handle = (
        owed_output()
    )  # taken before sglang is stood in for, so that it is sglang's own class where present
    stand_in_sglang(monkeypatch, tokens)
    bank = SimpleNamespace(num_valid_blocks=0, block_residual=torch.zeros(1))
    layers = [FakeLayer(1, 1, False, bank), FakeLayer(2, 2, True, bank)]
    kernel, launches = fake_kernel()

    def forward(input_ids, positions, forward_batch):
        hidden = handle  # what the dense layer 0 hands the first covered one while its sum is owed
        for layer in layers:
            hidden = layer.forward(positions, hidden, forward_batch, None)
        return hidden

    runner = model_runner(arch, layers, bank, forward)
    model = runner.model
    why = route.install(runner, kernel=kernel, gather=lambda state: [state] * 8, mono_enabled=lambda: False)
    assert why == []

    launches.clear()  # the warm-up's
    out = model.forward(None, None, _batch(requests, rows))
    assert [(c["n_blocks"], c["new_block"]) for c in launches] == [(1, False), (2, True)]
    assert all(c["out"].shape == (rows, HIDDEN) and c["core"].shape == (rows, O_COLS) for c in launches)
    assert out is launches[-1]["out"]
    assert torch.equal(launches[0]["prefix"], torch.ones(rows, HIDDEN))  # the written residual
    assert not launches[1]["prefix"].any()  # a new block's: the stand-in

    launches.clear()
    assert model.forward(None, None, _batch(requests, rows + 1)) == "sglang's own layer"
    assert model.forward(None, None, _batch(requests, rows, verify=False)) == "sglang's own layer"
    assert launches == []


class OwnLinearMethod:
    """Stands for SGLang's UnquantizedLinearMethod: the class its DCP decode tests o_proj's quant method against,
    with the two calls it makes on it."""

    def __init__(self):
        self.tag = object()

    def apply(self, layer, x, bias=None):
        return x

    def apply_into(self, layer, x, out):
        return out


class OtherLinearMethod(OwnLinearMethod):
    """A quantized o_proj's method: not the class SGLang projects first for."""


def project_before_merge(o_proj):
    """The part of SGLang 1.0.0's DeepseekV2AttentionMLA._dcp_project_before_merge that reads o_proj:
    isinstance(self.o_proj.quant_method, UnquantizedLinearMethod). True: every head's partial is projected before
    the DCP exchange (v_head_dim columns); False: the kv_lora_rank latent is exchanged."""
    return type(o_proj.quant_method) is OwnLinearMethod and isinstance(o_proj.quant_method, OwnLinearMethod)


@pytest.mark.parametrize("own_class", [OwnLinearMethod, OtherLinearMethod])
def test_installing_leaves_what_sglang_reads_of_o_projs_quant_method(monkeypatch, own_class):
    import torch

    stand_in_sglang(monkeypatch, 8)
    bank = SimpleNamespace(num_valid_blocks=0, block_residual=torch.zeros(1))
    layers = [FakeLayer(1, 1, False, bank), FakeLayer(2, 2, True, bank)]
    owns = [own_class(), own_class()]
    for layer, own in zip(layers, owns):
        layer.self_attn.o_proj.quant_method = own
    before = [project_before_merge(layer.self_attn.o_proj) for layer in layers]
    kernel, _ = fake_kernel()
    runner = model_runner(K3, layers, bank, lambda *a: None)
    assert (
        route.install(runner, kernel=kernel, gather=lambda state: [state] * 8, mono_enabled=lambda: False)
        == []
    )

    assert [project_before_merge(layer.self_attn.o_proj) for layer in layers] == before
    for layer, own in zip(layers, owns):
        method = layer.self_attn.o_proj.quant_method
        assert method is not own and type(method) is own_class
        assert method.apply != own.apply and method.tag is own.tag and hasattr(method, "apply_into")
        assert "apply" not in vars(own), "the layer's own method is left as it was"


# the route's gathers, in order: every rank's reasons and shapes, the declines, the preparation, the connection
PREPARE, CONNECT = 2, 3


def gather_apart(stage: int, answers):
    """A gather of eight ranks that all answer as this one, but at the ``stage``-th: ``answers(own)`` there."""
    seen = []

    def gather(state):
        seen.append(state)
        return answers(state) if len(seen) - 1 == stage else [state] * 8

    return gather


def two_variants():
    import torch

    bank = SimpleNamespace(num_valid_blocks=0, block_residual=torch.zeros(1))
    return bank, [FakeLayer(1, 1, False, bank), FakeLayer(2, 2, True, bank)]


@pytest.mark.parametrize("mine", [True, False], ids=["this rank", "another rank"])
@pytest.mark.parametrize(
    ("raising", "stage", "report"),
    [
        (RuntimeError("the kernel does not compile"), PREPARE, "prepare raised"),
        (MemoryError("no room for the peer buffer"), PREPARE, "prepare raised"),
        (RuntimeError("hipIpcOpenMemHandle: invalid argument"), CONNECT, "connect raised"),
    ],
    ids=["compile", "allocation", "handle exchange"],
)
def test_a_rank_failing_before_the_launches_leaves_every_rank_on_sglang(
    monkeypatch, mine, raising, stage, report
):
    stand_in_sglang(monkeypatch, 8)
    stand_in_module(
        monkeypatch,
        [],
        prepare_raises=raising if mine and stage == PREPARE else None,
        connect_raises=raising if mine and stage == CONNECT else None,
    )
    bank, layers = two_variants()
    kernel, launches = fake_kernel()
    text = f"{report} {raising!r}"
    fine = (None, {KERNEL_MODULE: "offer"}) if stage == PREPARE else None
    failed = (text, {}) if stage == PREPARE else text
    answers = (lambda own: [own] + [fine] * 7) if mine else (lambda own: [own] * 7 + [failed])
    runner = model_runner(K3, layers, bank, lambda *a: "sglang's own")
    forward = runner.model.forward

    reasons = route.install(
        runner, kernel=kernel, gather=gather_apart(stage, answers), mono_enabled=lambda: False
    )

    (reason,) = reasons
    assert reason.startswith("rank 0: " if mine else "rank 7: ") and text in reason
    assert launches == [], "no rank may be in a launch that another cannot join"
    assert runner.model.forward is forward


def test_every_variant_is_compiled_and_connected_before_the_first_launch(monkeypatch):
    stand_in_sglang(monkeypatch, 8)
    log: list = []
    stand_in_module(monkeypatch, log)
    bank, layers = two_variants()
    kernel, _ = fake_kernel()

    def launch(**call):
        log.append(("launch", call["warm"]))
        return kernel(**call)

    launch.fallback_reason, launch.serving = kernel.fallback_reason, kernel.serving
    runner = model_runner(K3, layers, bank, lambda *a: None)

    # every other rank offers its own: connect takes each rank's, in rank order
    theirs = [(None, {KERNEL_MODULE: f"offer of rank {r}"}) for r in range(1, 8)]
    gather = gather_apart(PREPARE, lambda own: [own, *theirs])
    assert route.install(runner, kernel=launch, gather=gather, mono_enabled=lambda: False) == []

    kinds = [entry[0] for entry in log]
    assert kinds == ["prepare"] * 4 + ["connect"] + ["launch"] * 4
    assert [e[1] for e in log if e[0] == "prepare"] == [e[1] for e in log if e[0] == "launch"]
    assert log[4] == ("connect", 8, [f"offer of rank {r}" for r in range(8)])


# Kimi-K3.1's DSA front under this route: which layers it takes, what a routed step runs in which order, and that
# installing it changes no class and no attribute SGLang reads of those layers.

K31 = "KimiK31ForConditionalGeneration"
DSA_HIDDEN, TOKENS = 7168, 5
FRONT_MODULE = "dsa_front_kernel_stand_in"


class FakeBank:
    """SGLang's attention-residual bank as a block-writing layer's read leaves it: the one call the route makes."""

    def __init__(self, seen: list):
        import torch

        self.num_valid_blocks, self.block_residual, self.seen = 0, torch.zeros(1), seen

    def _count_write(self, _):
        self.num_valid_blocks += 1
        self.seen.append(("banked",))


class Indexer:
    """SGLang's indexer as the route calls it: its NoPE prologue returns what a launch handed, then it scores."""

    def __init__(self, seen: list):
        import torch

        self.seen = seen
        self.rocm_nope_prologue = SimpleNamespace(
            k_gate_weight=torch.zeros(160, DSA_HIDDEN, dtype=torch.bfloat16)
        )
        self.wq_b = SimpleNamespace(weight=torch.zeros(4096, 1536, dtype=torch.bfloat16))
        self.k_norm = SimpleNamespace(weight=torch.ones(128), bias=torch.zeros(128), variance_epsilon=1e-6)

    def __call__(self, *, x, q_lora, positions, forward_batch, layer_id):
        q_fp8, head_weights = indexer_api.take_nope_result(self)
        self.seen.append(
            ("scored", tuple(x.shape), tuple(q_lora.shape), tuple(q_fp8.shape), tuple(head_weights.shape))
        )
        return "topk"


class Attention:
    def __init__(self, seen: list):
        import torch

        def weight(*shape):
            return SimpleNamespace(weight=torch.zeros(shape, dtype=torch.bfloat16))

        self.seen, self.layer_id, self.dcp_size, self.rotary_emb = seen, 3, 8, None
        self.indexer = Indexer(seen)
        self.fused_qkv_a_proj_with_mqa = weight(2112, DSA_HIDDEN)
        self.q_b_proj, self.g_proj = weight(2304, 1536), weight(1536, DSA_HIDDEN)
        self.w_kc = torch.zeros(12, 128, 512, dtype=torch.bfloat16)
        self.q_a_layernorm, self.kv_a_layernorm = weight(1536), weight(512)
        self.o_proj = SimpleNamespace(weight=torch.zeros(64, 16), quant_method=OProjMethod())

    def forward_absorb_rocm_core(self, q_pe, k_pe, q_nope_out, k_nope, forward_batch, zero_allocator, positions,
                                 topk_indices, llama_4_scaling, q_nope_unabsorbed):  # fmt: skip
        import torch

        assert q_nope_out.is_contiguous() and q_pe.is_contiguous()
        self.seen.append(("core", tuple(q_pe.shape), tuple(k_pe.shape), tuple(q_nope_out.shape), tuple(k_nope.shape),
                          topk_indices))  # fmt: skip
        self.o_proj.quant_method.apply(self.o_proj, torch.full((q_pe.shape[0], 16), 7.0))


class OProjMethod:
    def apply(self, layer, x, bias=None):
        return x


class DsaLayer(FakeLayer):
    """A K3.1 DSA layer as the route drives it."""

    def __init__(self, idx: int, prev_blocks: int, block_write: bool, bank, seen: list):
        import torch

        super().__init__(idx, prev_blocks + int(block_write), block_write, bank)
        self.prev_valid_blocks, self.is_block_write_layer, self.seen = prev_blocks, block_write, seen
        self.self_attn = Attention(seen)

        def weight(n):
            return SimpleNamespace(weight=torch.zeros(n, dtype=torch.bfloat16), variance_epsilon=1e-5)

        self.self_attention_res_proj, self.self_attention_res_norm = weight(DSA_HIDDEN), weight(DSA_HIDDEN)
        self.input_layernorm = weight(DSA_HIDDEN)

    def prepare(self, hidden_states, forward_batch, capture_gathered=None):
        self.seen.append(("sglang attention", self.layer_idx))
        return super().prepare(hidden_states, forward_batch, capture_gathered)


def stand_in_stream(monkeypatch, seen: list) -> None:
    batch = sys.modules["sglang.srt.layers.layer_boundary.residual.batch"]
    batch.stream_of = lambda forward_batch: SimpleNamespace(
        pending=None, residual=getattr(forward_batch, "residual", None)
    )

    def set_written(hidden_states, forward_batch):
        forward_batch.residual = hidden_states
        return hidden_states

    batch.set_written = set_written
    monkeypatch.setattr(dsa_front_route, "step_reason", lambda *args: None)
    monkeypatch.setattr(
        indexer_api, "index_k_pages", lambda layer_id: ("pages", lambda: seen.append(("stale",)))
    )
    monkeypatch.setattr(api, "hand_output_gate", lambda attn, gate: seen.append(("gate", tuple(gate.shape))))


def fake_front(
    monkeypatch, seen: list, *, declines=False, prepare_raises=None, connect_raises=None, launch_raises=None
):
    """The front's api and served module: ``log`` holds what was asked of them before the first routed step."""
    log: list = []
    module = ModuleType(FRONT_MODULE)

    def prepare(**call):
        log.append(("prepare", call["prefix"].shape[0], call["n_blocks"]))
        if prepare_raises:
            raise prepare_raises
        return "offer of rank 0"

    def connect(device, tp_size, offers):
        log.append(("connect", tp_size, len(offers)))
        if connect_raises:
            raise connect_raises

    module.prepare, module.connect = prepare, connect
    monkeypatch.setitem(sys.modules, FRONT_MODULE, module)

    def front(**call):
        log.append(("launch", call["prefix"].shape[0], call["n_blocks"]))
        if launch_raises:
            raise launch_raises
        seen.append(("front", call["n_blocks"], call["write_bank"], call["index_k_cache"] == "pages"))

    front.fallback_reason = lambda **call: FallbackReason.NOT_MEASURED if declines else None
    front.serving = lambda **call: SimpleNamespace(misc={"module_name": FRONT_MODULE})
    front.log = log
    return front


def _dsa_batch():
    import torch

    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        batch_size=1,
        input_ids=SimpleNamespace(shape=(TOKENS,)),
        out_cache_loc=torch.zeros(TOKENS, dtype=torch.int64),
    )


def _model(monkeypatch, seen: list, block_write: bool):
    import torch

    stand_in_sglang(monkeypatch, TOKENS)
    stand_in_stream(monkeypatch, seen)
    bank = FakeBank(seen)
    layers = [FakeLayer(1, 1, False, bank), DsaLayer(2, 1, block_write, bank, seen)]

    def kernel(**call):
        if "core" in call:
            seen.append(("post_attn", call["n_blocks"]))
        return call.get("out")

    kernel.fallback_reason = lambda **call: None
    kernel.serving = lambda **call: SimpleNamespace(misc={"module_name": KERNEL_MODULE})

    def forward(input_ids, positions, forward_batch):
        hidden = torch.zeros(1)
        for layer in layers:
            hidden = layer.forward(positions, hidden, forward_batch, None)
        return hidden

    return model_runner(K31, layers, bank, forward), kernel, layers


def _install(runner, kernel, front):
    return route.install(
        runner, kernel=kernel, dsa=front, gather=lambda state: [state] * 8, mono_enabled=lambda: False
    )


@pytest.mark.parametrize("block_write", [False, True])
def test_the_dsa_front_takes_a_dsa_layers_attention_before_post_attn(monkeypatch, block_write):
    seen: list = []
    runner, kernel, _ = _model(monkeypatch, seen, block_write)
    assert _install(runner, kernel, fake_front(monkeypatch, seen)) == []

    seen.clear()  # the warm-up's
    runner.model.forward(None, None, _dsa_batch())
    banked = [("banked",)] if block_write else []
    assert seen == [
        ("post_attn", 1),
        ("stale",),
        ("front", 1, block_write, True),
        *banked,
        ("gate", (TOKENS, 1536)),
        ("scored", (TOKENS, DSA_HIDDEN), (TOKENS, 1536), (TOKENS, 32, 128), (TOKENS, 32, 1)),
        ("core", (TOKENS, 96, 64), (TOKENS, 1, 64), (TOKENS, 96, 512), (TOKENS, 1, 512), "topk"),
        ("post_attn", 1 + int(block_write)),
    ]


def test_a_front_no_rank_serves_leaves_the_dsa_attention_to_sglang(monkeypatch, caplog):
    seen: list = []
    runner, kernel, _ = _model(monkeypatch, seen, False)
    front = fake_front(monkeypatch, seen, declines=True)
    assert _install(runner, kernel, front) == []
    assert "dsa_front route: left to SGLang: rank 0: 5 rows" in caplog.text
    assert front.log == [], "a declined shape is neither compiled nor launched"
    seen.clear()
    runner.model.forward(None, None, _dsa_batch())
    assert ("sglang attention", 2) in seen and not any(event[0] == "front" for event in seen)


def test_installing_changes_no_class_and_no_attribute_of_the_dsa_layer(monkeypatch):
    seen: list = []
    runner, kernel, layers = _model(monkeypatch, seen, False)
    attn = layers[1].self_attn
    before = (
        type(attn),
        type(attn.indexer),
        type(attn.o_proj.quant_method),
        dict(vars(attn)),
        dict(vars(attn.indexer)),
    )
    own_method = attn.o_proj.quant_method
    assert _install(runner, kernel, fake_front(monkeypatch, seen)) == []
    runner.model.forward(None, None, _dsa_batch())
    assert (type(attn), type(attn.indexer)) == before[:2]
    method = attn.o_proj.quant_method
    assert type(method) is before[2] and isinstance(method, OProjMethod) and method is not own_method
    assert vars(attn) == before[3], "the route keeps nothing on the attention"
    assert vars(attn.indexer) == before[4], "the hand-over leaves nothing on the indexer"
    assert indexer_api.take_nope_result(attn.indexer) is None


def test_the_launch_takes_only_a_dsa_layer_that_spans_the_dcp_group(monkeypatch):
    seen: list = []
    _, _, layers = _model(monkeypatch, seen, False)
    assert dsa_front_route.call_args(layers[1], 8) is not None
    assert dsa_front_route.call_args(layers[1], 4) is None
    layers[1].self_attn.rotary_emb = object()
    assert dsa_front_route.call_args(layers[1], 8) is None
    layers[1].self_attn.rotary_emb, layers[1].self_attn.indexer = None, None
    assert dsa_front_route.call_args(layers[1], 8) is None


def test_the_front_is_compiled_and_connected_before_its_first_launch(monkeypatch):
    seen: list = []
    runner, kernel, _ = _model(monkeypatch, seen, False)
    front = fake_front(monkeypatch, seen)
    assert _install(runner, kernel, front) == []
    widths = (TOKENS, 2 * TOKENS)
    assert front.log == [("prepare", w, 1) for w in widths] + [("connect", 8, 8)] + [
        ("launch", w, 1) for w in widths
    ]


@pytest.mark.parametrize("where", ["prepare_raises", "connect_raises", "launch_raises"])
def test_a_front_that_cannot_load_leaves_the_dsa_attention_to_sglang(monkeypatch, caplog, where):
    seen: list = []
    runner, kernel, _ = _model(monkeypatch, seen, False)
    front = fake_front(monkeypatch, seen, **{where: RuntimeError("no memory")})
    assert _install(runner, kernel, front) == [], "post_attn stays routed"
    assert "dsa_front route: left to SGLang: rank 0" in caplog.text and "no memory" in caplog.text
    if where != "launch_raises":
        assert not any(entry[0] == "launch" for entry in front.log), (
            "no rank may launch what another cannot join"
        )
    seen.clear()
    runner.model.forward(None, None, _dsa_batch())
    assert ("sglang attention", 2) in seen and ("post_attn", 1) in seen
    assert not any(event[0] == "front" for event in seen)


def test_front_launches_that_fail_on_some_ranks_alone_end_the_start(monkeypatch):
    seen: list = []
    runner, kernel, _ = _model(monkeypatch, seen, False)
    front = fake_front(monkeypatch, seen)

    def gather(state):
        # the warm-up's answer: None where every launch passed
        if state is None and any(entry[0] == "launch" for entry in front.log):
            return [None] * 7 + [("5 rows", "5 rows: warm-up raised")]
        return [state] * 8

    with pytest.raises(RuntimeError, match="dsa_front: the ranks' warm-up launches parted: rank 7: 5 rows"):
        route.install(runner, kernel=kernel, dsa=front, gather=gather, mono_enabled=lambda: False)


def test_preparing_compiles_every_variant_and_launches_nothing(monkeypatch):
    seen: list = []
    _, _, layers = _model(monkeypatch, seen, False)
    dsa = dsa_front_route.dsa_layers({2: layers[1]}, 8)
    prepared = []
    module = SimpleNamespace(
        __name__="stand_in_front_kernel", prepare=lambda **call: prepared.append(call) or "offer"
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)

    def kernel(**call):
        raise AssertionError("prepare launches nothing")

    kernel.serving = lambda **call: SimpleNamespace(misc={"module_name": module.__name__})
    served = frozenset({(1, 5), (2, 10)})
    assert dsa_front_route.prepare_each_variant(dsa, served, kernel, 8, 8) == (
        None,
        {module.__name__: "offer"},
    )
    assert sorted({c["prefix"].shape[0] for c in prepared}) == [5, 10]
    module.prepare = lambda **call: (_ for _ in ()).throw(RuntimeError("no memory"))
    why, offers = dsa_front_route.prepare_each_variant(dsa, served, kernel, 8, 8)
    assert offers == {} and "prepare raised" in why and "no memory" in why


def test_a_layer_whose_top_k_the_next_one_reuses_stays_sglangs(monkeypatch):
    def module(name, **members):
        stand_in = SimpleNamespace(__name__=name, **members)
        monkeypatch.setitem(sys.modules, name, stand_in)
        return stand_in

    forward_method = SimpleNamespace(MLA_ROCM="mla_rocm")
    indexer_module = module("sglang.srt.layers.attention.dsa.dsa_indexer", _index_k_dcp=lambda: (8, 0))
    module("sglang.srt.layers.attention.dsa", dsa_indexer=indexer_module)
    module("sglang.srt.models.deepseek_v2", AttnForwardMethod=forward_method)
    module("sglang.srt.runtime_context", get_parallel=lambda: SimpleNamespace(tp_rank=0))
    attn = SimpleNamespace(
        is_dcp_q_replicate_phase=lambda batch: True,
        is_dcp_mla_decode_phase=lambda batch: True,
        q_b_proj_qrep_weight=object(),
        w_kc_qrep=object(),
        dispatch_attn_forward_method=lambda batch: forward_method.MLA_ROCM,
        should_run_indexer=lambda prev: True,
        next_skip_topk=True,
    )
    assert dsa_front_route.step_reason(attn, None, None, 8) == "a layer whose top-k the next one reuses"


@pytest.mark.parametrize("front_takes", [True, False], ids=["the front takes it", "it does not"])
def test_the_mla_front_stands_for_a_layers_attention_where_it_takes_the_step(monkeypatch, front_takes):
    import torch

    stand_in_sglang(monkeypatch, 8)
    bank = SimpleNamespace(num_valid_blocks=0, block_residual=torch.zeros(1))
    layers = [FakeLayer(0, 1, False, bank), FakeLayer(1, 1, False, bank)]
    kernel, launches = fake_kernel()
    given, asked, attentions = object(), [], []
    front = route.mla_front_route.Front(given, frozenset({8, 16}), {1: {"of": 1}})

    def set_up(covered, served, front_kernel, gather, tp_size, max_bank_blocks):
        asked.append((sorted(covered), served, front_kernel, tp_size, max_bank_blocks))
        return front

    def core(got, args, layer, hand, got_bank, hidden_states, forward_batch, *rest):
        assert got is front and args == {"of": 1} and layer is layers[1] and got_bank is bank
        if not front_takes:
            return None
        bank.num_valid_blocks = 1  # what the boundary's read would have left
        forward_batch.residual = torch.ones(8, HIDDEN)
        return torch.full((8, O_COLS), 3.0)

    for layer in layers:  # the boundary's read is SGLang's path alone
        own = layer.attn_boundary.prepare
        layer.attn_boundary.prepare = lambda *a, own=own, idx=layer.layer_idx, **k: (
            attentions.append(idx) or own(*a, **k)
        )
    monkeypatch.setattr(route.mla_front_route, "set_up", set_up)
    monkeypatch.setattr(route.mla_front_route, "core", core)

    def forward(input_ids, positions, forward_batch):
        hidden = torch.zeros(1)
        for layer in layers:
            hidden = layer.forward(positions, hidden, forward_batch, None)
        return hidden

    runner = model_runner(K3, layers, bank, forward)
    why = route.install(
        runner, kernel=kernel, gather=lambda s: [s] * 8, mono_enabled=lambda: False, front_kernel=given
    )
    assert why == []
    assert asked == [([0, 1], frozenset({(1, 8), (2, 16)}), given, 8, 8)]

    launches.clear()
    runner.model.forward(None, None, _batch(1, 8))
    assert attentions == ([0] if front_takes else [0, 1])
    assert len(launches) == 2 and launches[1]["core"].shape == (8, O_COLS)
    assert bool((launches[1]["core"] == 3.0).all()) == front_takes
    assert launches[1]["out"].shape == (8, HIDDEN)


@pytest.mark.parametrize("front_takes", [True, False], ids=["the front takes it", "it does not"])
def test_the_kda_front_stands_for_a_layers_attention_where_it_takes_the_step(monkeypatch, front_takes):
    import torch

    stand_in_sglang(monkeypatch, 8)
    bank = SimpleNamespace(num_valid_blocks=0, block_residual=torch.zeros(1))
    layers = [FakeLayer(0, 1, False, bank), FakeLayer(1, 1, False, bank)]
    kernel, launches = fake_kernel()
    given, asked, attentions = object(), [], []
    front = route.kda_front_route.Front(given, frozenset({8, 16}), {1: {"of": 1}}, set())

    def set_up(covered, served, kda_front_kernel, gather, tp_size):
        asked.append((sorted(covered), served, kda_front_kernel, tp_size))
        return front

    def core(got, args, layer, got_bank, hidden_states, forward_batch, capture_gathered, rows):
        assert got is front and args == {"of": 1} and layer is layers[1] and got_bank is bank and rows == 8
        if not front_takes:
            return None
        bank.num_valid_blocks = 1  # what the boundary's read would have left
        forward_batch.residual = torch.ones(8, HIDDEN)
        return torch.full((8, O_COLS), 3.0)

    for layer in layers:  # the boundary's read is SGLang's path alone
        own = layer.attn_boundary.prepare
        layer.attn_boundary.prepare = lambda *a, own=own, idx=layer.layer_idx, **k: (
            attentions.append(idx) or own(*a, **k)
        )
    monkeypatch.setattr(route.kda_front_route, "set_up", set_up)
    monkeypatch.setattr(route.kda_front_route, "core", core)

    def forward(input_ids, positions, forward_batch):
        hidden = torch.zeros(1)
        for layer in layers:
            hidden = layer.forward(positions, hidden, forward_batch, None)
        return hidden

    runner = model_runner(K3, layers, bank, forward)
    why = route.install(
        runner, kernel=kernel, gather=lambda s: [s] * 8, mono_enabled=lambda: False, kda_front_kernel=given
    )
    assert why == []
    assert asked == [([0, 1], frozenset({(1, 8), (2, 16)}), given, 8)]

    launches.clear()
    runner.model.forward(None, None, _batch(1, 8))
    assert attentions == ([0] if front_takes else [0, 1])
    assert len(launches) == 2 and launches[1]["core"].shape == (8, O_COLS)
    assert bool((launches[1]["core"] == 3.0).all()) == front_takes
    assert launches[1]["out"].shape == (8, HIDDEN)


def test_under_the_monokernel_the_kda_front_route_says_it_stands_aside(caplog):
    route.install(_runner(), kernel=_never, gather=_never, mono_enabled=lambda: True)
    said = [r.getMessage() for r in caplog.records if "kda_front route" in r.getMessage()]
    assert said == [
        "aklr Kimi-K3 kda_front route not installed: --enable-amd-monokernel: the monokernel launches "
        "kimik3_kda_front itself"
    ]


@pytest.mark.parametrize("kda_on", [True, False], ids=["kda on", "kda off"])
@pytest.mark.parametrize("mla_on", [True, False], ids=["mla on", "mla off"])
def test_each_layer_takes_its_own_front_whether_or_not_the_other_is_on(monkeypatch, mla_on, kda_on):
    import torch

    stand_in_sglang(monkeypatch, 8)
    bank = SimpleNamespace(num_valid_blocks=0, block_residual=torch.zeros(1))
    layers = [FakeLayer(idx, 1, False, bank) for idx in range(3)]  # 1 an MLA layer, 2 a KDA one
    kernel, launches = fake_kernel()
    attentions, fronted = [], []

    def front_core(value, args, layer, hidden_states, forward_batch):
        fronted.append((layer.layer_idx, args["of"]))
        bank.num_valid_blocks = 1  # what the boundary's read would have left
        forward_batch.residual = torch.ones(8, HIDDEN)
        return torch.full((8, O_COLS), value)

    def mla_core(front, args, layer, hand, got_bank, hidden_states, forward_batch, *rest):
        return front_core(3.0, args, layer, hidden_states, forward_batch)

    def kda_core(front, args, layer, got_bank, hidden_states, forward_batch, *rest):
        return front_core(5.0, args, layer, hidden_states, forward_batch)

    for layer in layers:  # the boundary's read is SGLang's path alone
        own = layer.attn_boundary.prepare
        layer.attn_boundary.prepare = lambda *a, own=own, idx=layer.layer_idx, **k: (
            attentions.append(idx) or own(*a, **k)
        )
    mla = route.mla_front_route.Front(object(), frozenset({8}), {1: {"of": 1}}) if mla_on else None
    kda = route.kda_front_route.Front(object(), frozenset({8}), {2: {"of": 2}}, set()) if kda_on else None
    monkeypatch.setattr(route.mla_front_route, "set_up", lambda *a: mla)
    monkeypatch.setattr(route.mla_front_route, "core", mla_core)
    monkeypatch.setattr(route.kda_front_route, "set_up", lambda *a: kda)
    monkeypatch.setattr(route.kda_front_route, "core", kda_core)

    def forward(input_ids, positions, forward_batch):
        hidden = torch.zeros(1)
        for layer in layers:
            hidden = layer.forward(positions, hidden, forward_batch, None)
        return hidden

    runner = model_runner(K3, layers, bank, forward)
    assert route.install(runner, kernel=kernel, gather=lambda s: [s] * 8, mono_enabled=lambda: False) == []

    launches.clear()
    runner.model.forward(None, None, _batch(1, 8))
    taken = [(1, 1)] * mla_on + [(2, 2)] * kda_on
    assert fronted == taken
    assert attentions == [idx for idx in range(3) if (idx, idx) not in taken]
    assert [float(c["core"][0, 0]) for c in launches[1:]] == [3.0 if mla_on else 0.0, 5.0 if kda_on else 0.0]


def test_under_the_monokernel_neither_front_is_set_up(monkeypatch):
    monkeypatch.setattr(route.mla_front_route, "set_up", _never)
    monkeypatch.setattr(route.kda_front_route, "set_up", _never)
    runner = _runner()
    assert route.install(runner, kernel=_never, gather=_never, mono_enabled=lambda: True)
    assert not hasattr(runner.model, "forward")
