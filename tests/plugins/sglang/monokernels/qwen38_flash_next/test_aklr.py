# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's changes to the vendored Qwen3.8-Flash-Next monokernel (``VENDORED.md``): concurrency 1 and 2 only,
the GDN and PLE states read from SGLang 0.5.23's request pool, and every SGLang name the package reads present in
the installed SGLang."""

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
# the runner imports the HIP device runtime (FlyDSL, aiter)
pytest.importorskip("flydsl")
pytest.importorskip("aiter")
from aklr.plugins.sglang.monokernels.qwen38_flash_next import spec as q38
from aklr.plugins.sglang.monokernels.qwen38_flash_next.gfx950 import config
from aklr.plugins.sglang.monokernels.qwen38_flash_next.gfx950 import runner as R

PACKAGE = Path(aklr.__file__).parent / "plugins/sglang/monokernels/qwen38_flash_next"


def test_the_launches_take_one_or_two_requests():
    assert (q38.MAX_R, config.MAX_R, config.MAX_T) == (2, 2, 8)
    assert q38.WIDTHS == (4, 8)


def test_the_target_and_the_draft_are_registered_on_0_5_23():
    for arch, module in (("Qwen4ExpForConditionalGeneration", "spec"), ("Qwen4ExpForCausalLMMTP", "draft")):
        path, versions = monokernels.SPECS[arch]
        assert path == f"aklr.plugins.sglang.monokernels.qwen38_flash_next.{module}:SPEC"
        assert versions == ("0.5.23",)


def test_the_states_come_from_the_request_pool_without_a_layer_router(monkeypatch):
    """SGLang 0.5.23's KV pool has no layer_router: the GDN and PLE states are the request pool's, by layer id."""
    asked = []
    rtp = SimpleNamespace(
        mamba2_layer_cache=lambda layer_id: asked.append(("gdn", layer_id)) or "gdn cache",
        short_conv_layer_cache=lambda layer_id: asked.append(("ple", layer_id)) or "ple state",
        short_conv_layer_intermediate_cache=lambda layer_id: (
            asked.append(("iple", layer_id)) or "ple scratch"
        ),
    )
    from sglang.srt.model_executor import forward_context

    monkeypatch.setattr(forward_context, "get_req_to_token_pool", lambda: rtp)
    kvp = SimpleNamespace()
    assert R.gdn_cache(kvp, 4) == "gdn cache"
    assert R.ple_states(kvp, 1) == ("ple state", "ple scratch")
    assert asked == [("gdn", 4), ("ple", 1), ("iple", 1)]


def test_a_kv_pool_with_a_layer_router_is_read_through_it():
    """SGLang 1.0 (upstream's): the layer router of the KV pool."""
    view = SimpleNamespace(
        mamba2_layer_cache=lambda i: ("gdn", i),
        layer_cache=lambda i: ("ple", i),
        layer_intermediate_cache=lambda i: ("iple", i),
    )
    kvp = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda layer_id, part: SimpleNamespace(view=view, view_layer_id=layer_id + 100)
        )
    )
    assert R.gdn_cache(kvp, 4) == ("gdn", 104)
    assert R.ple_states(kvp, 1) == (("ple", 101), ("iple", 101))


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
    from aklr.plugins.sglang.monokernels.qwen38_flash_next.gfx950 import weights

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


@pytest.fixture
def draft_pools(monkeypatch):
    """SGLang's pools of a one-request draft step, as the draft runner reads them; ``slots`` request slots."""
    from sglang.srt.model_executor import forward_context

    from aklr.plugins.sglang.monokernels.qwen38_flash_next.gfx950 import packing

    def pools(slots):
        bf16 = dict(dtype=torch.bfloat16)
        rtp = SimpleNamespace(req_to_token=torch.zeros(slots, 64, dtype=torch.int32))
        kvp = SimpleNamespace(
            get_key_buffer=lambda layer_id: torch.zeros(64, 2, 256, **bf16),
            get_value_buffer=lambda layer_id: torch.zeros(64, 2, 256, **bf16),
            get_qsa_key_state_buffer=lambda layer_id: torch.zeros(4 * slots, 128, **bf16),
            get_qsa_compressed_k_buffer=lambda layer_id: torch.zeros(16, 128, **bf16),
            qsa_rope_position_buffer=torch.zeros(4 * slots, 3, dtype=torch.int64),
            qsa_num_request_slots=slots,
        )
        monkeypatch.setattr(forward_context, "get_req_to_token_pool", lambda: rtp)
        monkeypatch.setattr(forward_context, "get_token_to_kv_pool", lambda: kvp)
        # no GPU: no capture in progress
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        # the global row is the table's only row here: the MTP views are not the test's
        monkeypatch.setattr(packing, "mtp_rows", lambda views, k, v, ring, comp, grow: [grow])

    return pools


def _decode_step():
    one = torch.zeros(1, dtype=torch.int64)
    return SimpleNamespace(
        batch_size=1,
        input_ids=one,
        positions=one.clone(),
        out_cache_loc=one.clone(),
        req_pool_indices=one.clone(),
        seq_lens=one.clone(),
    )


def test_the_draft_tables_cover_every_request_slot_and_follow_the_shared_embedding(
    draft_pools, monkeypatch, tmp_path
):
    """The draft launch loads mamba_map[request slot] although it reads no mamba state, so the map covers every
    slot; and SGLang swaps the draft's embedding for the target's after the build, so a step after the swap gets
    tables that point at the new table."""
    from aklr.plugins.sglang.monokernels.qwen38_flash_next.gfx950 import layout

    draft_pools(slots=5000)
    # the runner points FlyDSL at a writable cache: this test's own
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))

    class HostScratch:  # the launch scratch is uncached GPU memory: a host buffer of its size here
        def __init__(self, nbytes, group, rank, npes, device):
            self.bytes = torch.zeros(nbytes, dtype=torch.uint8, device=device)

    monkeypatch.setattr(R, "PeerBuffer", HostScratch)
    embedding = [torch.zeros(4, 2560, dtype=torch.bfloat16)]
    cos = torch.zeros(8, 64, dtype=torch.bfloat16)
    runner = R.DraftRunner(
        views={},
        embed_w=lambda: embedding[0],
        cos_sin=lambda: cos,
        layer_id=48,
        ntok_extend=4,
        max_reqs=2,
        eos_token_id=0,
        device="cpu",
    )
    hidden = torch.zeros(1, 10240, dtype=torch.bfloat16)
    step = _decode_step()
    table, _ = runner.prepare_step(step, hidden)
    assert runner.mamba_map.numel() >= 5000
    assert table[0, layout.G_MAMBA_MAP].item() == runner.mamba_map.data_ptr()
    assert table[0, layout.G_EMBED_W].item() == embedding[0].data_ptr()
    assert runner.prepare_step(step, hidden)[0] is table
    embedding[0] = torch.ones(4, 2560, dtype=torch.bfloat16)
    swapped, _ = runner.prepare_step(step, hidden)
    assert swapped is not table and swapped[0, layout.G_EMBED_W].item() == embedding[0].data_ptr()


@pytest.mark.parametrize(("rows", "slots"), [(1, 4), (2, 4), (4, 4), (8, 7)])
def test_the_moe_down_gives_each_wave_one_row_group_task(rows, slots):
    """The down splits a step's expert slots into groups of ``dn_sg`` and gives each group an equal share of the
    CTAs; the 160 row-group tasks of a group fit its waves in one round at every served width (8 rows: groups of 7,
    as groups of 4 would leave 12 CTAs a group), and the scratch holds every group's partials."""
    from aklr.plugins.sglang.monokernels.common.plan import BLOCKS, WAVES
    from aklr.plugins.sglang.monokernels.qwen38_flash_next.gfx950 import layout

    assert layout.dn_sg(rows) == slots
    groups = layout.max_groups(rows, slots)
    assert (BLOCKS // groups) * WAVES >= layout.DN_RG
    regions, _ = layout.scratch_layout(1, rows, max(1, rows // 4))
    assert regions["L0.h2"] - regions["L0.dpart"] >= groups * rows * layout.HIDDEN * 8


def test_the_draft_head_copy_is_e4m3_with_one_scale_a_row():
    """The FP8 copy of the lm_head the draft reads: a row's largest weight maps to e4m3's 448, every weight is
    within e4m3's rounding (2^-4 of the row's largest) of the bf16 one."""
    from aklr.plugins.sglang.monokernels.qwen38_flash_next.gfx950 import draft_head

    g = torch.Generator().manual_seed(0)
    w = (torch.randn(300, 256, generator=g) * torch.rand(300, 1, generator=g)).bfloat16()
    q, s = draft_head.quantize_rows(w, chunk=128)
    amax = w.float().abs().amax(1)
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
    assert torch.allclose(s, amax / 448)
    assert torch.equal(q.float().abs().amax(1), torch.full((300,), 448.0))
    assert ((q.float() * s[:, None] - w.float()).abs() <= amax[:, None] / 16).all()
