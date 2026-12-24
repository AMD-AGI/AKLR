# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-Flash-Next gfx950 monokernel spec on CPU, ported from sgl-amd-mono's
test/unit/test_qwen38_flash_next_spec.py (``VENDORED.md``) to its public seams: the
configurations it refuses before load, the layer views it refuses after load (meta
tensors of the real shapes), the verify widths it serves on the NEXTN recipe (aklr:
1 or 2 requests), its launch plan, and the start-up refusal of a width AKLR serves no kernel. SGLang checks
the declared requirements, the same way for every spec."""

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

# the spec reads SGLang's monokernel interface: without SGLang there is nothing to test
sglang = pytest.importorskip("sglang")

try:
    from sglang.kernels.plugin_kernels.amd import spec as registry
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels import spec as registry
try:
    from sglang.srt.kernel_plugins.amd.binding import covered_capture_sizes
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.guards import covered_capture_sizes

from aklr.plugins.sglang.monokernels.qwen38_flash_next import (
    HF_CONFIG,
    INDEXER_CONFIG,
    LAYER_PATTERN,
    MAX_CTX,
    runner,
    weights,
)
from aklr.plugins.sglang.monokernels.qwen38_flash_next import draft as mtp
from aklr.plugins.sglang.monokernels.qwen38_flash_next import spec as q38
from aklr.plugins.sglang.monokernels.qwen38_flash_next.runner import launch_plans

TARGET, DRAFT = "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"
# amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8 config.json, text_config
TEXT = SimpleNamespace(
    **HF_CONFIG,
    **INDEXER_CONFIG,
    layer_types=list(LAYER_PATTERN) * 12,
    mamba_ssm_dtype="float32",
    max_position_embeddings=262144,
    eos_token_id=248044,
)
VL = SimpleNamespace(
    text_config=TEXT,
    architectures=[TARGET],
    quantization_config={"quant_method": "quark"},
)
# the NEXTN recipe's server arguments the spec reads
CFG = SimpleNamespace(context_length=None)


def _replace(ns, **changes):
    return SimpleNamespace(**{**vars(ns), **changes})


def _config_reasons(cfg=CFG, hf_config=VL, flydsl=True):
    import importlib.util

    find = importlib.util.find_spec
    without = lambda name, *a, **kw: None if name == "flydsl" else find(name, *a, **kw)  # noqa: E731
    with mock.patch.object(importlib.util, "find_spec", find if flydsl else without):
        return q38.SPEC.config_disable_reasons(cfg, hf_config)


def test_the_draft_spec_declares_the_drafts_own_backend():
    assert mtp.SPEC.api_version == registry.MONOKERNEL_API_VERSION
    # the draft runs on its QSA backends, stamped "qsa", never the target's
    assert mtp.SPEC.requires.attention_backends == {"qsa"}
    assert not mtp.SPEC.requires.attention_backends & q38.SPEC.requires.attention_backends
    assert mtp.SPEC.tokens_per_request(None) == q38.TOKENS
    assert registry.Feature.SPECULATIVE_DECODING in mtp.SPEC.features


def test_every_draft_call_site_calls_the_model_forward_attribute():
    # the wrapper replaces the instance attribute model.forward: pin that SGLang's
    # draft paths call it, so a refactor fails here, not as a silent fallback
    root = Path(sglang.__file__).resolve().parent / "srt"
    calls = {
        "model_executor/runner/eager_runner.py": "model_runner.model.forward(",
        "speculative/eagle_draft_extend_cuda_graph_runner.py": ("self.model_runner.model.forward("),
        "speculative/eagle_worker_v2.py": "self.draft_runner.forward(",
        "speculative/eagle_draft_cuda_graph_runner.py": ("self.eagle_worker.draft_forward("),
    }
    for path, call in calls.items():
        assert call in (root / path).read_text(), (path, call)


def test_the_recipe_is_accepted():
    assert _config_reasons() == []
    assert _config_reasons(cfg=_replace(CFG, context_length=131072)) == []


@pytest.mark.parametrize(
    "cfg, hf_config, flydsl",
    [
        (CFG, _replace(VL, text_config=_replace(TEXT, hidden_size=4096)), True),
        (CFG, _replace(VL, text_config=_replace(TEXT, num_experts=256)), True),
        (CFG, _replace(VL, text_config=_replace(TEXT, indexer_budget=1024)), True),
        (
            CFG,
            _replace(
                VL,
                text_config=_replace(TEXT, layer_types=["linear_attention"] * 48),
            ),
            True,
        ),
        (CFG, _replace(VL, quantization_config={"quant_method": "fp8"}), True),
        (
            CFG,
            _replace(VL, text_config=_replace(TEXT, mamba_ssm_dtype="float16")),
            True,
        ),
        (_replace(CFG, context_length=MAX_CTX), VL, True),
        (CFG, VL, False),
        (CFG, _replace(VL, text_config=_replace(TEXT, norm_topk_prob=False)), True),
        (
            CFG,
            _replace(
                VL,
                text_config=_replace(
                    TEXT, rope_scaling={"mrope_section": [16, 24, 24], "mrope_interleaved": True}
                ),
            ),
            True,
        ),
        (
            CFG,
            _replace(
                VL,
                text_config=_replace(
                    TEXT, rope_scaling={"mrope_section": [11, 11, 10], "mrope_interleaved": False}
                ),
            ),
            True,
        ),
        (
            CFG,
            _replace(
                VL,
                text_config=_replace(
                    TEXT,
                    rope_scaling={"mrope_section": [11, 11, 10], "mrope_interleaved": True},
                    rope_parameters={"mrope_section": [24, 20, 20], "mrope_interleaved": True},
                ),
            ),
            True,
        ),
    ],
    ids=[
        "hidden size",
        "experts",
        "index budget",
        "layer pattern",
        "quantization",
        "ssm dtype",
        "context",
        "no flydsl",
        "unnormalized top-k",
        "other mrope sections",
        "mrope not interleaved",
        "rope_parameters over rope_scaling",
    ],
)
def test_each_unsupported_setting_is_one_reason(cfg, hf_config, flydsl):
    assert len(_config_reasons(cfg=cfg, hf_config=hf_config, flydsl=flydsl)) == 1


def test_the_ple_layer_is_one_reason():
    # PLE on layer 1 (ple_layer_ids counts from 1) is built into the second launch
    text = _replace(TEXT, ple_layer_ids=[2, 6])
    assert len(_config_reasons(hf_config=_replace(VL, text_config=text))) == 1


def test_the_recipe_routes_verify_batches_of_one_and_two():
    # NEXTN, 3 steps: 4 verify rows a request; aklr: the 4- and 8-row launches only
    assert q38.SPEC.widths("gfx950") == (4, 8) == q38.WIDTHS
    assert q38.SPEC.devices["gfx950"].tp_sizes == (1,)
    # the c1 and c2 recipes (--cuda-graph-max-bs-decode 1 / 2)
    for sizes in ([1], [1, 2]):
        assert (
            covered_capture_sizes(widths=q38.SPEC.widths("gfx950"), tokens_per_request=4, sizes=sizes)
            == sizes
        )
    # above 2 requests the normal path, at the configured sizes
    assert covered_capture_sizes(
        widths=q38.SPEC.widths("gfx950"), tokens_per_request=4, sizes=[1, 2, 3, 4]
    ) == [1, 2, 3, 4]
    # the draft takes extend steps of 4 or 8 rows and decode steps of 1 or 2
    assert set(mtp.SPEC.widths("gfx950")) >= {1, 2, 4, 8}


def test_the_requirements_are_declared_sglang_reads():
    # SGLang checks each by name: test_contract.py pins the names it reads
    reads = q38.SGLANG_READS
    assert set(q38.SPEC.requires.server_args) <= set(reads["srt/arg_groups/fields/*.py"])
    assert set(q38.SPEC.requires.env) <= set(reads["srt/environ.py"])
    # NEXTN resolves to EAGLE; the kernel verifies 4 rows a request of one chain
    args = q38.SPEC.requires.server_args
    assert args["speculative_algorithm"] == {"EAGLE"}
    assert args["speculative_num_draft_tokens"] == {q38.TOKENS}
    assert args["enable_linear_replayssm_spec"] == {False}


def test_a_verify_is_thirteen_launches_of_the_48_layers():
    kinds = ["qsa" if t == "full_attention" else "gdn" for t in TEXT.layer_types]
    plans = launch_plans(kinds)
    assert len(plans) == 13
    assert plans[0] == ("gdn", [0]) and plans[1] == ("gdn,gdn,qsa", [1, 2, 3])
    assert all(p == "gdn,gdn,gdn,qsa" for p, _ in plans[2:])
    assert [i for _, ids in plans for i in ids] == list(range(48))


def test_the_layer_pattern_matches_the_config():
    assert len(LAYER_PATTERN) == HF_CONFIG["full_attention_interval"]


# ---------------------------------------------------------------- layer views
def _meta(*shape, dtype=torch.bfloat16, **attrs):
    t = torch.empty(*shape, dtype=dtype, device="meta")
    for k, v in attrs.items():
        setattr(t, k, v)
    return t


def _fp8(n, k, scale=True):
    """A Quark W8A8 FP8 linear as SGLang keeps it: the [N, K] weight behind a
    transposed view, f32 per-channel scales."""
    return SimpleNamespace(
        weight=_meta(n, k, dtype=torch.float8_e4m3fn).t(),
        weight_scale=_meta(n, dtype=torch.float32) if scale else None,
    )


def _w(*shape, dtype=torch.bfloat16):
    return SimpleNamespace(weight=_meta(*shape, dtype=dtype))


def _hc():
    return SimpleNamespace(
        hc_norm=_w(10240),
        input_mix_weight_down=_w(320, 10240),
        input_mix_weight_up=_w(10240, 320),
        block_inject_weight=_w(4, 10240),
    )


def _experts(inter=768):
    """SGLang's MXFP4 FusedMoE params: the intermediate size padded to aiter's 768, or 640 as is
    (SGLANG_AITER_K3_OPT=1); w2's scale groups padded to 8 by aiter's e8m0_shuffle."""
    E = 513
    return SimpleNamespace(
        num_fused_shared_experts=1,
        moe_runner_config=SimpleNamespace(activation="silu"),
        w13_weight=_meta(E, 2 * inter, 1280, dtype=torch.uint8, is_shuffled=True),
        w2_weight=_meta(E, 2560, inter // 2, dtype=torch.uint8, is_shuffled=True),
        w13_weight_scale=_meta(E, 2 * inter, 80, dtype=torch.uint8),
        w2_weight_scale=_meta(E, 2560, 24, dtype=torch.uint8),
    )


def _layer(kind, ple=False, **changes):
    """A decoder layer as SGLang builds it, its tensors on the meta device."""
    layer = SimpleNamespace(
        attn_hyper_connection=_hc(),
        mlp_hyper_connection=_hc(),
        mlp=SimpleNamespace(experts=_experts(), gate=_w(512, 2560), shared_expert_gate=_w(1, 2560)),
        ple=None,
    )
    if kind == "gdn":
        layer.linear_attn = SimpleNamespace(
            in_proj_qkvz=_fp8(16384, 2560),
            in_proj_ba=_fp8(96, 2560),
            out_proj=_fp8(2560, 6144),
            A_log=_meta(48, dtype=torch.float32),
            dt_bias=_meta(48),
            conv1d=_w(10240, 1, 4),
            norm=_w(128),
        )
    else:
        layer.is_qsa = True
        layer.qkv_proj = _fp8(13312, 2560)
        layer.o_proj = _fp8(2560, 6144)
        layer.q_norm, layer.k_norm = _w(256), _w(256)
        layer.indexer = SimpleNamespace(
            index_qk_proj=_fp8(640, 2560), q_layernorm=_w(128), k_layernorm=_w(128)
        )
        layer.rotary_emb = SimpleNamespace(cos_sin_cache_as=lambda dtype: None)
    if ple:
        layer.ple = SimpleNamespace(
            key_proj=_w(10240, 2560),
            value_proj=_w(2560, 2560),
            norm_key=_w(10240),
            norm_query=_w(10240),
            norm_conv=_w(10240),
            conv1d=_w(10240, 1, 4),
            ple_embedding=SimpleNamespace(
                ngram_embedding=SimpleNamespace(
                    weight=_meta(1000, 160, dtype=torch.float8_e4m3fn),
                    weight_scale=_meta(1),
                )
            ),
        )
    for path, value in changes.items():
        owner, name = layer, path
        while "." in name:
            head, name = name.split(".", 1)
            owner = getattr(owner, head)
        setattr(owner, name, value)
    return layer


@pytest.mark.parametrize("inter", [768, 640], ids=["padded experts", "unpadded experts (K3_OPT=1)"])
def test_the_views_accept_the_experts_padded_or_not(inter):
    for kind in ("gdn", "qsa"):
        assert weights.layer_reasons(_layer(kind, **{"mlp.experts": _experts(inter)}), 3, kind) == []


@pytest.mark.parametrize("inter", [512, 896])
def test_experts_of_another_intermediate_size_are_refused(inter):
    assert len(weights.layer_reasons(_layer("gdn", **{"mlp.experts": _experts(inter)}), 3, "gdn")) >= 1


def test_the_views_accept_the_layers():
    assert weights.layer_reasons(_layer("gdn"), 0, "gdn") == []
    assert weights.layer_reasons(_layer("gdn", ple=True), 1, "gdn") == []
    assert weights.layer_reasons(_layer("qsa"), 3, "qsa") == []
    assert weights.ngram_reasons(_layer("gdn", ple=True).ple) == []
    assert weights.mixer_reasons(_hc()) == []


@pytest.mark.parametrize(
    "kind, changes",
    [
        ("gdn", {"mlp.experts.num_fused_shared_experts": 0}),
        (
            "gdn",
            {"mlp.experts.w13_weight": _meta(513, 1536, 1280, dtype=torch.uint8, is_shuffled=False)},
        ),
        ("gdn", {"mlp.experts.moe_runner_config": SimpleNamespace(activation="situ")}),
        ("gdn", {"mlp.experts.w2_weight_scale": _meta(513, 2560, 24)}),
        ("gdn", {"linear_attn.out_proj": _fp8(2560, 6144, scale=False)}),
        ("gdn", {"linear_attn.in_proj_ba": _fp8(256, 2560)}),
        ("gdn", {"linear_attn.in_proj_qkvz": _w(16384, 2560)}),
        ("gdn", {"linear_attn.conv1d": _w(10240, 4)}),
        ("gdn", {"attn_hyper_connection.hc_norm": _w(10240, dtype=torch.float32)}),
        ("qsa", {"indexer.index_qk_proj": _fp8(640, 1280)}),
        ("qsa", {"q_norm": _w(128)}),
        ("qsa", {"mlp.gate": _w(256, 2560)}),
    ],
    ids=[
        "no fused shared expert",
        "unshuffled experts",
        "interleaved gate and up",
        "2-byte scales",
        "dequantized projection",
        "wide b / a projection",
        "bf16 projection",
        "conv weight",
        "f32 norm",
        "index projection",
        "q norm",
        "router",
    ],
)
def test_each_unsupported_view_is_refused(kind, changes):
    assert len(weights.layer_reasons(_layer(kind, **changes), 3, kind)) == 1


def test_an_offloaded_ngram_table_is_refused():
    ple = _layer("gdn", ple=True).ple
    ple.ple_embedding.ngram_embedding.weight = torch.empty(8, 160, dtype=torch.float8_e4m3fn)
    assert len(weights.ngram_reasons(ple)) == 1


def _model(**changes):
    kinds = ["qsa" if t == "full_attention" else "gdn" for t in TEXT.layer_types]
    layers = [_layer(k, ple=i == 1) for i, k in enumerate(kinds)]
    m = SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        hyper_connection_mixer=_hc(),
        embed_tokens=_w(248320, 2560),
    )
    lm = SimpleNamespace(model=m, capture_aux_hidden_states=False)
    for name, value in changes.items():
        setattr(lm, name, value)
    return lm


def _model_reasons(lm, tp=1, context_len=262144, unserved=None):
    parallel = SimpleNamespace(tp_size=tp, pp_size=1, attn_cp_size=1, moe_ep_size=1)
    with (
        mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
        mock.patch(
            "sglang.srt.runtime_context.process_model_config",
            return_value=SimpleNamespace(context_len=context_len),
        ),
        # the served check asks AKLR's dispatch on the model's weights (a GPU's): every width served here
        mock.patch.object(runner, "verify_unserved", return_value=unserved or {}),
    ):
        return q38.SPEC.model_disable_reasons(lm, VL, {})


def test_the_model_is_accepted():
    assert _model_reasons(_model()) == []


def test_each_unsupported_model_is_one_reason():
    assert len(_model_reasons(_model(), tp=2)) == 1
    assert len(_model_reasons(_model(), context_len=MAX_CTX)) == 1
    assert len(_model_reasons(_model(capture_aux_hidden_states=True))) == 1
    lm = _model()
    lm.model.layers[5].ple = lm.model.layers[1].ple
    assert len(_model_reasons(lm)) == 1
    lm = _model()
    lm.model.end_layer = 24  # pipeline stage
    assert len(_model_reasons(lm)) == 1


def test_a_width_aklr_serves_no_kernel_runs_sglang_s_forward_and_says_why(caplog):
    """A schema not measured yet (or AKLR_DISABLE=qwen38_verify_layers@1.0) serves no 8-row verify: start-up goes on,
    the verify steps of 2 requests run SGLang's forward (a captured graph then holds SGLang's step), and the start
    logs the op, the width and why."""
    kinds = ["qsa" if t == "full_attention" else "gdn" for t in TEXT.layer_types]
    assert _model_reasons(_model(), unserved={8: ("qwen38_verify_layers", "disabled")}) == []
    with mock.patch.object(runner, "verify_unserved", return_value={8: ("qwen38_verify_layers", "disabled")}):
        assert q38.served_widths(_model(), VL, kinds) == {4}
    assert "qwen38_verify_layers at 8 rows" in caplog.text and "disabled" in caplog.text


def test_the_mtp_draft_views_are_checked():
    lm = SimpleNamespace(
        model=SimpleNamespace(layers=[_layer("qsa")], hyper_connection_mixer=_hc()),
        pre_fc_norm_embedding=_w(2560),
        pre_fc_norm_hidden=_w(10240),
        fc_embedding=_w(2560, 2560),
        fc_hidden=_w(2560, 2560),
    )
    assert weights.mtp_reasons(lm) == []
    lm.fc_hidden = None
    assert len(weights.mtp_reasons(lm)) == 1


@pytest.fixture
def no_capture():
    """No CUDA graph capture going on (the CPU has no device to ask)."""
    with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
        yield


class _VerifyModel:
    """A model whose own forward stands for SGLang's: it records the steps it runs."""

    is_mrope_enabled = True

    def __init__(self, model):
        self.model, self.steps = model, []

    def forward(self, input_ids, positions, forward_batch, *args):
        self.steps.append(forward_batch)
        return "sglang"


def _verify(built, batch_size=1):
    plan = SimpleNamespace(
        key=SimpleNamespace(forward_mode="target_verify", tokens_per_request=4, batch_size=batch_size)
    )
    fb = SimpleNamespace(mrope_positions=torch.zeros(3, 4 * batch_size, dtype=torch.int64))
    return built.forward(plan, torch.zeros(4 * batch_size, dtype=torch.int64), None, fb)


def _built(unserved, step_unserved=None):
    """SPEC.build on the test model, AKLR's answers given: ``unserved`` at start-up, ``step_unserved`` on a step's
    real pools; the launches' runner a stub that fails if launched."""
    lm = _VerifyModel(_model().model)
    asked = []

    class Runner:
        def __init__(self, **kw):
            self.kinds, self.plans = kw["kinds"], launch_plans(kw["kinds"])

        def unserved(self, fb, pos):
            asked.append(pos.shape)
            return step_unserved

        def launch(self, fb, pos):
            raise AssertionError("launched")

    ctx = SimpleNamespace(copies={}, widths=q38.WIDTHS)
    with (
        mock.patch.object(runner, "verify_unserved", return_value=unserved),
        mock.patch.object(runner, "VerifyRunner", Runner),
        mock.patch.object(weights, "layer_views", return_value={}),
        mock.patch.object(weights, "mixer_views", return_value={}),
        mock.patch.object(weights, "ngram_views", return_value={}),
        mock.patch.object(weights, "param_ptrs", return_value=set()),
    ):
        built = q38.SPEC.build(lm, VL, ctx)
    return lm, built, asked


def test_no_width_aklr_serves_packs_no_layer_and_runs_sglang_s_forward(no_capture):
    with mock.patch.object(weights, "layer_views", side_effect=AssertionError("packed")):
        lm = _VerifyModel(_model().model)
        unserved = {w: ("qwen38_verify_entry", "disabled") for w in q38.WIDTHS}
        with mock.patch.object(runner, "verify_unserved", return_value=unserved):
            built = q38.SPEC.build(lm, VL, SimpleNamespace(copies={}, widths=q38.WIDTHS))
    assert _verify(built) == "sglang" and len(lm.steps) == 1


def test_a_width_whose_first_step_aklr_does_not_serve_runs_sglang_s_forward_from_then_on(no_capture, caplog):
    """Start-up's stand-in pools served the width, the step's real ones (its ring, its slot map) are not: the
    step, and every later one of the width, runs SGLang's forward, and AKLR is asked once."""
    lm, built, asked = _built({}, step_unserved="qwen38_verify_layers (launch 2): no_workload")
    assert _verify(built) == "sglang" and _verify(built) == "sglang"
    assert len(lm.steps) == 2 and asked == [(3, 4)]
    assert "no_workload" in caplog.text
