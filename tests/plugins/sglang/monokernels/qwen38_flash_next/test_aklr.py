# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.8-Flash-Next monokernel's SGLang side: concurrency 1 and 2 only, the GDN and PLE states read through
SGLang 1.0.0's layer router, every SGLang name the package reads present in the installed SGLang, and the setups
the spec refuses."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import aklr
from aklr.plugins.sglang import monokernels

# the specs read SGLang's monokernel interface: without SGLang there is nothing to test
pytest.importorskip("sglang")
from aklr.plugins.sglang.monokernels.qwen38_flash_next import contract as C  # noqa: E402
from aklr.plugins.sglang.monokernels.qwen38_flash_next import runner as R  # noqa: E402
from aklr.plugins.sglang.monokernels.qwen38_flash_next import spec as q38  # noqa: E402

PACKAGE = Path(aklr.__file__).parent / "plugins/sglang/monokernels/qwen38_flash_next"


def test_the_launches_take_one_or_two_requests():
    assert q38.MAX_R == 2 and q38.WIDTHS == (4, 8)
    assert [c.contract_id for c in C.CONTRACTS] == [
        "qwen38_verify_entry@1.0",
        "qwen38_verify_ple_layers@1.0",
        "qwen38_verify_layers@1.0",
        "qwen38_verify_last_layers@1.0",
        "qwen38_mtp_draft@1.0",
    ]
    for contract in C.CONTRACTS:
        assert contract.axes["n_requests"].hi == q38.MAX_R, contract.contract_id


def test_the_target_and_the_draft_are_registered_on_1_0_0():
    for arch, module in (("Qwen4ExpForConditionalGeneration", "spec"), ("Qwen4ExpForCausalLMMTP", "draft")):
        path, versions = monokernels.SPECS[arch]
        assert path == f"aklr.plugins.sglang.monokernels.qwen38_flash_next.{module}:SPEC"
        assert versions == ("1.0.0",)


def test_the_states_are_read_through_the_kv_pools_layer_router():
    """SGLang 1.0.0 (upstream's): the GDN state and the PLE short-conv states by the layer router of the KV pool,
    which waits for a layer-wise load-back, as SGLang's GDN backend and Qwen4-Exp's PLE read them."""
    view = SimpleNamespace(
        mamba2_layer_cache=lambda i: ("gdn", i),
        layer_cache=lambda i: ("ple", i),
        layer_intermediate_cache=lambda i: ("iple", i),
    )
    parts = []
    kvp = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda layer_id, part: (
                parts.append(part) or SimpleNamespace(view=view, view_layer_id=layer_id + 100)
            )
        )
    )
    assert R.gdn_cache(kvp, 4) == ("gdn", 104)
    assert R.ple_states(kvp, 1) == (("ple", 101), ("iple", 101))
    assert parts == ["state", "short_conv"]


def _reads():
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "SGLANG_READS" for t in node.targets
            ):
                for pattern, names in ast.literal_eval(node.value).items():
                    yield path.relative_to(PACKAGE), pattern, names


def test_every_name_the_package_reads_is_in_the_installed_sglang():
    """Each module's ``SGLANG_READS``: a file is named by its locations newest first (``new.py|old.py``), and
    the first the installed SGLang has must hold every name (a parameter ``f(p)`` as its function's name)."""
    reads = list(_reads())
    assert reads
    spec = importlib.util.find_spec("sglang")
    if spec is None:
        pytest.skip("sglang is not installed")
    root = Path(spec.origin).parent
    missing = []
    for module, pattern, names in reads:
        files = next((found for alt in pattern.split("|") if (found := sorted(root.glob(alt)))), [])
        text = "".join(f.read_text() for f in files)
        missing += [(str(module), pattern, n) for n in names if not files or n.split("(")[0] not in text]
    assert missing == []


def test_the_spec_refuses_fp8_index_keys_and_adaptive_speculation():
    """SGLang 0.5.23 can keep the compressed index keys in fp8, and adaptive speculation runs draft steps of other
    widths: the launches read bf16 keys and take 4-row draft extends."""
    args = q38.SPEC.requires.server_args
    assert args["qsa_indexer_dtype"] == {"auto", "bfloat16"}
    assert args["speculative_adaptive"] == {False}


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16])
def test_a_qsa_pool_of_other_index_key_dtypes_is_refused(dtype):
    """Caught again when the step's tables are built: the kernel moves 256 bytes a key."""
    bf16 = dict(dtype=torch.bfloat16, device="meta")
    kvp = SimpleNamespace(
        get_key_buffer=lambda layer_id: torch.empty(64, 2, 256, **bf16),
        get_value_buffer=lambda layer_id: torch.empty(64, 2, 256, **bf16),
        get_qsa_key_state_buffer=lambda layer_id: torch.empty(16, 128, **bf16),
        get_qsa_compressed_k_buffer=lambda layer_id: torch.empty(16, 128, dtype=dtype, device="meta"),
        qsa_rope_position_buffer=torch.empty(16, 3, dtype=torch.int64, device="meta"),
        qsa_num_request_slots=4,
    )
    reasons = R.qsa_cache_reasons(kvp, 3)
    assert len(reasons) == 1 and "compressed index keys" in reasons[0] and "bf16" in reasons[0]


@pytest.mark.parametrize("input_scale", [None, torch.ones(1)], ids=["dynamic", "static"])
def test_a_projection_with_a_static_input_scale_is_refused(input_scale):
    """The launches quantize activations per token: a Quark W8A8 projection with a static activation scale (SGLang
    keeps it as the layer's input_scale; a dynamic one leaves it None) is not what they compute."""
    from aklr.plugins.sglang.monokernels.qwen38_flash_next import weights

    proj = SimpleNamespace(
        weight=torch.empty(2560, 6144, dtype=torch.float8_e4m3fn, device="meta"),
        weight_scale=torch.empty(2560, dtype=torch.float32, device="meta"),
        input_scale=input_scale,
    )
    reasons = weights.proj_reasons(SimpleNamespace(o_proj=proj), {"out": ("o_proj", 2560, 6144)})
    assert (reasons == []) is (input_scale is None)
    assert input_scale is None or "static input scale" in reasons[0]


def test_a_draft_of_other_indexer_or_numerical_settings_is_refused(monkeypatch):
    """A draft loaded from its own config is held to the shapes, numerics and indexer settings the launch builds
    in, as the target is (``shape_reasons``)."""
    from sglang.srt import runtime_context

    from aklr.plugins.sglang.monokernels.qwen38_flash_next import HF_CONFIG, INDEXER_CONFIG
    from aklr.plugins.sglang.monokernels.qwen38_flash_next import draft as mtp

    monkeypatch.setattr(runtime_context, "get_parallel", lambda: SimpleNamespace(tp_size=1))
    text = SimpleNamespace(**{**HF_CONFIG, **INDEXER_CONFIG})
    assert q38.shape_reasons(SimpleNamespace(text_config=text)) == []
    # SGLang's MTP draft config: one layer of its own
    draft = SimpleNamespace(**{**vars(text), "num_hidden_layers": 1, "full_attention_interval": 1})
    reasons = mtp.SPEC.model_disable_reasons(SimpleNamespace(), SimpleNamespace(text_config=draft), {})
    assert not any(r.startswith("draft config") for r in reasons), reasons
    text = draft
    for change in ({"indexer_budget": 8192}, {"rms_norm_eps": 1e-5}, {"norm_topk_prob": False}):
        other = SimpleNamespace(text_config=SimpleNamespace(**{**vars(text), **change}))
        (name,) = change
        reasons = mtp.SPEC.model_disable_reasons(SimpleNamespace(), other, {})
        assert any(r.startswith(f"draft config {name}=") for r in reasons), reasons


def test_the_draft_keeps_the_bf16_lm_head_and_makes_no_fp8_copy(monkeypatch):
    """The MTP draft uses SGLang's own bf16 lm_head: building the spec does not wrap the
    target-head sharing hooks or quantize a copy, and launched draft extend / decode steps
    hand ``lm.lm_head`` straight to ``lm.logits_processor``."""
    try:
        from sglang.srt.kernel_plugins.amd import binding as mono_binding
    except ModuleNotFoundError:
        from sglang.srt.monokernels import runtime as mono_binding
    from sglang.srt.layers.attention.qsa import glue as qsa_glue
    from sglang.srt.model_executor import forward_context

    from aklr.plugins.sglang.monokernels.qwen38_flash_next import draft as mtp
    from aklr.plugins.sglang.monokernels.qwen38_flash_next import weights

    class FakeDraftRunner:
        def __init__(self, **kw):
            self.L_ext = kw["ntok_extend"]
            self.max_reqs = kw["max_reqs"]

        def unserved(self, fb, hidden):
            return None

        def launch(self, fb, hidden):
            rows = int(fb.input_ids.numel())
            return (
                torch.zeros(rows, C.HIDDEN, dtype=torch.bfloat16),
                torch.zeros(rows, C.HC_DIM, dtype=torch.bfloat16),
            )

    class DraftModel:
        def __init__(self):
            layer = SimpleNamespace(
                attn=SimpleNamespace(layer_id=48),
                rotary_emb=SimpleNamespace(cos_sin_cache_as=lambda dtype: torch.zeros(16, 64, dtype=dtype)),
            )
            self.model = SimpleNamespace(
                layers=[layer],
                embed_tokens=SimpleNamespace(weight=torch.zeros(16, C.HIDDEN, dtype=torch.bfloat16)),
            )
            self.lm_head = SimpleNamespace(weight=torch.zeros(32, C.HIDDEN, dtype=torch.bfloat16))
            self.seen_heads = []
            self.hc_calls = 0

        def set_embed_and_head(self, embed, head):
            self.model.embed_tokens.weight = embed
            self.lm_head.weight = head

        def set_lm_head_from_target(self, target_lm_head):
            self.lm_head = target_lm_head

        def logits_processor(self, input_ids, x, head, fb):
            self.seen_heads.append(head)
            return SimpleNamespace(next_token_logits=torch.zeros(x.shape[0], head.weight.shape[0]))

        def _set_hc_logits_hidden_states(self, out, hc, fb):
            self.hc_calls += 1
            out.hidden_states = hc

        def forward(self, input_ids, positions, forward_batch, input_embeds=None):
            raise AssertionError("launched draft step must not fall back to SGLang forward")

    monkeypatch.setattr(R, "draft_unserved", lambda model, widths: {})
    monkeypatch.setattr(R, "DraftRunner", FakeDraftRunner)
    monkeypatch.setattr(weights, "param_ptrs", lambda model: set())
    monkeypatch.setattr(weights, "mtp_views", lambda model, copies, params: {})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        forward_context,
        "get_attn_backend",
        lambda: SimpleNamespace(decode_attention_backend_str="qsa"),
    )
    monkeypatch.setattr(qsa_glue, "resolve_qsa_sparse_backend", lambda backend: SimpleNamespace())

    lm = DraftModel()
    orig_set_embed_and_head = lm.set_embed_and_head
    orig_set_lm_head = lm.set_lm_head_from_target
    ctx = SimpleNamespace(copies={})
    hf_config = SimpleNamespace(text_config=SimpleNamespace(index_share_for_mtp_iteration=True))
    saved_calls = {
        cls: cls.__call__
        for cls in vars(mono_binding).values()
        if isinstance(cls, type) and "__call__" in cls.__dict__
    }
    try:
        mtp.SPEC.build(lm, hf_config, ctx)

        assert lm.set_embed_and_head == orig_set_embed_and_head
        assert lm.set_lm_head_from_target == orig_set_lm_head
        assert ctx.copies == {}

        target_head = SimpleNamespace(weight=torch.randn(32, C.HIDDEN, dtype=torch.bfloat16))
        lm.set_lm_head_from_target(target_head)
        assert lm.lm_head is target_head and target_head.weight.dtype == torch.bfloat16

        for mode_name, is_extend, rows in (("DRAFT_EXTEND_V2", True, 4), ("DECODE", False, 1)):
            mode = SimpleNamespace(
                name=mode_name,
                is_draft_extend_v2=lambda _e=is_extend: _e,
                is_decode=lambda _e=is_extend: not _e,
            )
            fb = SimpleNamespace(
                forward_mode=mode,
                batch_size=1,
                input_ids=torch.zeros(rows, dtype=torch.int64),
                spec_info=SimpleNamespace(hidden_states=torch.zeros(rows, C.HC_DIM, dtype=torch.bfloat16)),
            )
            lm.forward(fb.input_ids, torch.zeros(rows, dtype=torch.int64), fb)

        assert lm.seen_heads == [target_head, target_head]
        assert lm.hc_calls == 2
    finally:
        for cls, orig_call in saved_calls.items():
            cls.__call__ = orig_call
