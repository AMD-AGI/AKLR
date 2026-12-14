# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.8-Flash-Next ops' contracts against what the spec hands them: the packed weights are the contracts'
stored layout, and a verify step calls the four verify ops in order, each with exactly its contract's parameters,
on SGLang's pools (meta tensors of the real shapes)."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.semantics import Preshuffle

pytest.importorskip("sglang")

from aklr.plugins.sglang.monokernels.qwen38_flash_next import api, packing, runner  # noqa: E402
from aklr.plugins.sglang.monokernels.qwen38_flash_next import contract as C  # noqa: E402

KINDS = ["qsa" if i % 4 == 3 else "gdn" for i in range(48)]
VERIFY_OPS = (
    "qwen38_verify_entry",
    "qwen38_verify_ple_layers",
    "qwen38_verify_layers",
    "qwen38_verify_last_layers",
)


def test_the_packed_bf16_weights_are_the_contracts_stored_layout():
    """The spec packs the mixers', router's, PLE's and MTP fusion's bf16 matrices once at build: their bytes must
    be what the contracts declare (16 x 64 tiles: aiter's Preshuffle with a (16, 32) tile)."""
    w = torch.randn(48, 192).bfloat16()
    assert torch.equal(packing.pack_bf16(w), Preshuffle(tile=(16, 32)).encode(w))


def test_every_layer_tensor_has_a_layout_only_where_it_is_packed_or_shuffled():
    variant = C.QWEN38_VERIFY_LAYERS.layout_variants.by_name["aiter_tiles"].layouts
    assert variant["gdn0_attn_hc_down"] == Preshuffle(tile=(16, 32))
    assert variant["qsa_w13"] == Preshuffle(tile=(16, 16))
    assert "gdn1_conv_weight" not in variant and "qsa_k_cache" not in variant


def _meta(*shape, dtype=torch.bfloat16):
    return torch.empty(*shape, dtype=dtype, device="meta")


def _pools(R, L=4, slots=8):
    """SGLang 1.0.0's request and KV pools for a verify of R requests (meta tensors): the request table, the state
    slots and the n-gram history on the request pool; the GDN states with the deduplicated conv windows and the PLE
    short-conv states behind the KV pool's layer router, which the QSA caches and rings sit beside."""
    n_scr = R + 1

    def gdn(_):
        phys = _meta(n_scr, 10240, L + 2)
        s = phys.stride()
        return SimpleNamespace(
            conv=[_meta(slots, 10240, 3)],
            temporal=_meta(slots, 48, 128, 128),
            intermediate_ssm=_meta(n_scr, L, 48, 128, 128),
            intermediate_conv_window=[phys.as_strided((n_scr, L, 10240, 3), (s[0], s[2], s[1], s[2]))],
        )

    rtp = SimpleNamespace(
        req_to_token=_meta(slots, 1024, dtype=torch.int32),
        req_index_to_mamba_index_mapping=_meta(slots, dtype=torch.int32),
        ngram_pool=SimpleNamespace(
            context=_meta(slots, 2, dtype=torch.int64),
            intermediate_context=_meta(n_scr, L, 2, dtype=torch.int64),
        ),
    )
    views = {
        "state": SimpleNamespace(mamba2_layer_cache=gdn),
        "short_conv": SimpleNamespace(
            layer_cache=lambda i: _meta(slots, 10240, 9),
            layer_intermediate_cache=lambda i: _meta(n_scr, L, 10240, 9),
        ),
    }
    kvp = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda layer_id, part: SimpleNamespace(view=views[part], view_layer_id=layer_id)
        ),
        get_key_buffer=lambda i: _meta(4096, 2, 256),
        get_value_buffer=lambda i: _meta(4096, 2, 256),
        get_qsa_key_state_buffer=lambda i: _meta(slots * 4, 1, 128),
        get_qsa_compressed_k_buffer=lambda i: _meta(1024, 1, 128),
        qsa_rope_position_buffer=_meta(slots * 4, 3, dtype=torch.int64),
        qsa_num_request_slots=slots,
    )
    return rtp, kvp


def _weights(kind, ple=False):
    names = C.gdn_names("") if kind == "gdn" else C.qsa_names("")
    states = {
        "conv_state",
        "ssm_state",
        "inter_ssm",
        "inter_conv",
        "k_cache",
        "v_cache",
        "index_ring",
        "index_comp",
    }
    out = {n: _meta(1) for n in names if n not in states}
    if ple:
        out |= {
            n: _meta(1)
            for n in ("ple_weight", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv_weight")
        }
    return out


@pytest.fixture
def recorded(monkeypatch, tmp_path):
    """Every op call a step makes, by op name, the ops themselves not run."""
    from sglang.srt.model_executor import forward_context

    calls = []
    for op in (*VERIFY_OPS, "qwen38_mtp_draft"):
        monkeypatch.setattr(api, op, lambda _op=op, **kw: calls.append((_op, kw)))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))

    def install(R):
        rtp, kvp = _pools(R)
        monkeypatch.setattr(forward_context, "get_req_to_token_pool", lambda: rtp)
        monkeypatch.setattr(forward_context, "get_token_to_kv_pool", lambda: kvp)

    return calls, install


def _step(R, L=4):
    rows = R * L
    return SimpleNamespace(
        batch_size=R,
        input_ids=_meta(rows, dtype=torch.int64),
        out_cache_loc=_meta(rows, dtype=torch.int64),
        req_pool_indices=_meta(R, dtype=torch.int64),
        seq_lens=_meta(R, dtype=torch.int64),
    )


@pytest.mark.parametrize("R", [1, 2])
def test_a_verify_calls_the_four_ops_with_their_contracts_parameters(recorded, R):
    calls, install = recorded
    install(R)
    layers = {i: _weights(k, ple=i == 1) for i, k in enumerate(KINDS)}
    final = {n: _meta(1) for n in ("final_hc_norm", "final_hc_down", "final_hc_up")}
    ngram = {n: _meta(1) for n in ("ngram_table", "ngram_scale", "ngram_meta")}
    r = runner.VerifyRunner(
        kinds=KINDS,
        layers=layers,
        final=final,
        ngram=ngram,
        embed_w=_meta(1),
        cos_sin=lambda: _meta(64, 64),
        ntok=4,
        max_reqs=2,
        eos_token_id=248044,
        device="cpu",
    )
    positions = _meta(3, 9, dtype=torch.int64)[:, : 4 * R]  # rows of SGLang's wider MRoPE buffer
    x, h = r.launch(_step(R), positions)
    assert [op for op, _ in calls] == [VERIFY_OPS[0], VERIFY_OPS[1], *[VERIFY_OPS[2]] * 10, VERIFY_OPS[3]]
    for op, kw in calls:
        contract = getattr(C, op.replace("qwen38_", "QWEN38_").upper())
        assert set(kw) == {p.name for p in contract.api_params}, op
        assert kw["h_out"].shape == (4 * R, C.HC_DIM)
    # each launch reads the streams the one before it wrote
    for (_, before), (_, after) in zip(calls, calls[1:]):
        assert after["h_in"].data_ptr() == before["h_out"].data_ptr()
        assert after["h_in"].data_ptr() != after["h_out"].data_ptr()
    assert (
        x.data_ptr() == calls[-1][1]["hidden"].data_ptr() and h.data_ptr() == calls[-1][1]["h_out"].data_ptr()
    )
    assert calls[1][1]["ple_embedding"].data_ptr() == calls[0][1]["ple_embedding"].data_ptr()


@pytest.mark.parametrize(
    "text_positions",
    [
        lambda p: p,  # SGLang's positions where the model runs without MRoPE (--language-model-only)
        lambda p: p.expand(3, -1),  # an eager step's text positions broadcast to the 3 MRoPE axes
    ],
    ids=["one_axis", "broadcast_axes"],
)
@pytest.mark.parametrize("R", [1, 2])
def test_text_positions_reach_every_verify_op_as_three_equal_mrope_rows(recorded, R, text_positions):
    """The verify ops take [3, rows] MRoPE positions, rows apart; SGLang rotates text positions on every axis
    (QSA's RoPE position ring stores a 1-D position on all three)."""
    calls, install = recorded
    install(R)
    r = runner.VerifyRunner(
        kinds=KINDS,
        layers={i: _weights(k, ple=i == 1) for i, k in enumerate(KINDS)},
        final={n: _meta(1) for n in ("final_hc_norm", "final_hc_down", "final_hc_up")},
        ngram={n: _meta(1) for n in ("ngram_table", "ngram_scale", "ngram_meta")},
        embed_w=_meta(1),
        cos_sin=lambda: _meta(64, 64),
        ntok=4,
        max_reqs=2,
        eos_token_id=248044,
        device="cpu",
    )
    text = torch.arange(100, 100 + 4 * R, dtype=torch.int64)
    r.launch(_step(R), text_positions(text))
    assert len(calls) == 13
    for op, kw in calls:
        positions = kw["positions"]
        assert positions.shape == (3, 4 * R), op
        assert positions.stride(-1) == 1 and positions.stride(0) >= 4 * R, op
        assert torch.equal(positions, text.expand(3, -1)), op


@pytest.mark.parametrize(
    "malformed",
    [
        lambda p: p[:1],  # one position for the step's rows
        lambda p: p.as_strided((1, p.numel()), (0, 1)),  # one MRoPE axis, its row stride 0
    ],
    ids=["one_position", "one_axis_row"],
)
def test_positions_of_another_shape_reach_the_verify_ops_as_they_are(recorded, malformed):
    """Only the step's text positions are the three MRoPE rows; any other shape is left for the ops to decline."""
    calls, install = recorded
    install(1)
    r = runner.VerifyRunner(
        kinds=KINDS,
        layers={i: _weights(k, ple=i == 1) for i, k in enumerate(KINDS)},
        final={n: _meta(1) for n in ("final_hc_norm", "final_hc_down", "final_hc_up")},
        ngram={n: _meta(1) for n in ("ngram_table", "ngram_scale", "ngram_meta")},
        embed_w=_meta(1),
        cos_sin=lambda: _meta(64, 64),
        ntok=4,
        max_reqs=2,
        eos_token_id=248044,
        device="cpu",
    )
    positions = malformed(torch.arange(100, 104, dtype=torch.int64))
    r.launch(_step(1), positions)
    assert len(calls) == 13
    assert all(kw["positions"] is positions for _, kw in calls)


def test_a_draft_step_calls_its_op_with_its_contracts_parameters_and_the_current_embedding(recorded):
    """SGLang swaps the draft's embedding for the target's after the build: each step reads the one it has now.
    A previous step's streams are read in place, a new tensor through a fixed copy."""
    calls, install = recorded
    install(1)
    embedding = [torch.zeros(4, 2560, dtype=torch.bfloat16)]
    views = {n: _meta(1) for n in C.QWEN38_MTP_DRAFT.inputs if n.startswith(("mtp_", "final_"))}
    views |= {f"qsa_{n}": v for n, v in _weights("qsa").items()}
    d = runner.DraftRunner(
        views=views,
        embed_w=lambda: embedding[0],
        cos_sin=lambda: _meta(64, 64),
        layer_id=48,
        ntok_extend=4,
        max_reqs=2,
        device="cpu",
    )
    one = torch.zeros(1, dtype=torch.int64)
    step = SimpleNamespace(
        batch_size=1,
        input_ids=one,
        positions=one.clone(),
        out_cache_loc=one.clone(),
        req_pool_indices=one.clone(),
        seq_lens=one.clone(),
    )
    _, hc = d.launch(step, torch.ones(1, C.HC_DIM, dtype=torch.bfloat16))
    embedding[0] = torch.ones(4, 2560, dtype=torch.bfloat16)
    d.launch(step, hc)
    (op, first), (_, second) = calls
    assert op == "qwen38_mtp_draft"
    assert set(first) == {p.name for p in C.QWEN38_MTP_DRAFT.api_params}
    assert second["embed_weight"] is embedding[0] and first["embed_weight"] is not embedding[0]
    assert second["hidden_in"] is hc and first["hidden_in"].data_ptr() == d.hin_buf.data_ptr()


def test_the_entry_takes_the_checkpoints_n_gram_table():
    # the checkpoint's 16 heads' n-gram tables: 128 shards of 2,500,012 rows
    rows = C.QWEN38_VERIFY_ENTRY.domain.axes["ngram_rows"]
    assert rows.lo <= 128 * 2_500_012 <= rows.hi
