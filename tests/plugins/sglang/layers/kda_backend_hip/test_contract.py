# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kda_chain_verify_snapshots' reference: the chain verify of kda_chain_verify_ring with each token's state kept."""

import inspect

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import StridedRows
from aklr.plugins.sglang.layers.kda_backend_hip.contract import (
    KDA_CHAIN_VERIFY_RING,
    KDA_CHAIN_VERIFY_SNAPSHOTS,
)
from tests.op_case import OpCase


def _case():
    inputs = OpCase.of(KDA_CHAIN_VERIFY_SNAPSHOTS.contract_id).inputs()
    return inputs, KDA_CHAIN_VERIFY_SNAPSHOTS.reference.reference(**inputs)


def test_the_output_and_the_windows_are_the_ring_modes():
    inputs, expected = _case()
    slots, heads, steps = inputs["ssm_state"].shape[0], inputs["b"].shape[1], inputs["conv_window"].shape[1]
    rings = {
        "ring_v": torch.zeros(slots, heads, steps, 128, dtype=torch.bfloat16),
        "ring_k": torch.zeros(slots, heads, steps, 128, dtype=torch.bfloat16),
        "ring_g": torch.zeros(slots, heads, steps, 128),
        "ring_beta": torch.zeros(slots, heads, steps),
    }
    ring = KDA_CHAIN_VERIFY_RING.reference.reference(
        **{name: value for name, value in inputs.items() if name != "state_snapshots"}, **rings
    )
    assert torch.equal(expected["output"], ring["output"])
    assert torch.equal(expected["conv_window"], ring["conv_window"])


def test_a_chain_goes_on_from_a_snapshot_as_from_its_slot():
    """Token t's snapshot and window are the state and the convolution history the rest of the chain starts from:
    the last two tokens verified from the first token's snapshot give the full chain's last two outputs."""
    inputs, expected = _case()
    steps = inputs["conv_window"].shape[1]
    assert steps == 3
    slots, lines = inputs["cache_indices"].tolist(), inputs["window_indices"].tolist()
    rest = dict(inputs)
    rest["ssm_state"], rest["conv_state"] = inputs["ssm_state"].clone(), inputs["conv_state"].clone()
    for slot, line in zip(slots, lines, strict=True):
        rest["ssm_state"][slot] = expected["state_snapshots"][line, 0]
        rest["conv_state"][slot] = expected["conv_window"][line, 0]
    tail = torch.arange(inputs["mixed_qkv"].shape[0]).view(-1, steps)[:, 1:].reshape(-1)
    for name in ("mixed_qkv", "a", "b"):
        rest[name] = inputs[name][tail]
    rest["conv_window"] = inputs["conv_window"][:, 1:].clone()
    rest["state_snapshots"] = inputs["state_snapshots"][:, 1:].clone()
    resumed = KDA_CHAIN_VERIFY_SNAPSHOTS.reference.reference(**rest)
    assert torch.equal(resumed["output"], expected["output"][tail])
    assert torch.equal(resumed["state_snapshots"], expected["state_snapshots"][:, 1:])


def test_a_padding_request_and_an_unindexed_line_keep_their_snapshots():
    inputs, _ = _case()
    inputs["cache_indices"] = inputs["cache_indices"].clone()
    padded = int(inputs["window_indices"][0])
    inputs["cache_indices"][0] = -1
    expected = KDA_CHAIN_VERIFY_SNAPSHOTS.reference.reference(**inputs)
    assert torch.equal(expected["state_snapshots"][padded], inputs["state_snapshots"][padded])
    assert not expected["output"][: inputs["conv_window"].shape[1]].any()
    live = int(inputs["window_indices"][1])
    assert not torch.equal(expected["state_snapshots"][live], inputs["state_snapshots"][live])


def _checked(inputs=None):
    """The reference's outputs of the small case (of ``inputs`` when given), a copy of them to change, and the check
    of a kernel's outputs against them."""
    case = OpCase.of(KDA_CHAIN_VERIFY_SNAPSHOTS.contract_id)
    reference, schema = KDA_CHAIN_VERIFY_SNAPSHOTS.reference, case.schema()
    expected = reference.reference(**(case.inputs() if inputs is None else inputs))
    produced = {name: expected[name].clone() for name, spec in schema.tensors().items() if spec.error_bounds}
    return expected, produced, lambda: reference.check(produced, expected, schema)


def test_a_snapshot_whose_key_rounded_to_its_other_neighbour_passes_the_check():
    """A convolved key the kernel rounds to the other BF16 neighbour moves that key's column of the token's state in
    every value row, by the row's update times the key's move: 2**-8 a row here, where sglang's own kernel reaches
    1e-2 in single entries on validation's draws."""
    _, produced, check = _checked()
    assert check() == {}
    produced["state_snapshots"][1, 2, 0, :, 5] += 2**-8
    assert check() == {}


def test_snapshots_all_off_by_a_256th_fail_the_check():
    """An error in every entry a correct kernel has in none: no rounding of a key or a value moves a whole state."""
    _, produced, check = _checked()
    produced["state_snapshots"] *= 1 + 2**-8
    assert list(check()) == ["state_snapshots"]


def _padded_inputs():
    """The small case with its first request padding, and that request's line, which no live request indexes."""
    inputs = OpCase.of(KDA_CHAIN_VERIFY_SNAPSHOTS.contract_id).inputs()
    inputs["cache_indices"] = inputs["cache_indices"].clone()
    inputs["cache_indices"][0] = -1
    return inputs, int(inputs["window_indices"][0])


def test_a_line_no_live_request_indexes_is_checked_word_for_word():
    inputs, kept = _padded_inputs()
    _, produced, check = _checked(inputs)
    assert check() == {}
    produced["state_snapshots"][kept, 0, 0, 0, 0] += 2**-10
    assert list(check()) == ["state_snapshots"]


def test_the_snapshot_bound_is_over_the_written_lines_only():
    """The states written are smaller than a pool line's content can be, here a fourth of the untouched line's:
    over the whole pool that line would dilute their error, a 512th of every written state, to within the bound."""
    inputs, kept = _padded_inputs()
    inputs["state_snapshots"] = inputs["state_snapshots"].clone()
    inputs["state_snapshots"][kept] *= 4
    expected, produced, check = _checked(inputs)
    written = [line for line in range(produced["state_snapshots"].shape[0]) if line != kept]
    produced["state_snapshots"][written] *= 1 + 2**-9
    assert (
        OpReference.check(
            KDA_CHAIN_VERIFY_SNAPSHOTS.reference,
            produced,
            expected,
            OpCase.of(KDA_CHAIN_VERIFY_SNAPSHOTS.contract_id).schema(),
        )
        == {}
    )
    assert list(check()) == ["state_snapshots"]


def test_the_snapshot_op_takes_the_convolution_input_and_beta_as_rows_of_a_wider_output():
    """sglang's fused projection hands both over as column ranges of its output; the gate's input is dense."""
    variants = KDA_CHAIN_VERIFY_SNAPSHOTS.layout_variants.by_name
    assert set(variants) == {"row_major", "strided_rows"}
    assert variants["strided_rows"].layouts == {"mixed_qkv": StridedRows(), "b": StridedRows()}
    assert set(KDA_CHAIN_VERIFY_RING.layout_variants.by_name) == {"row_major"}


def test_the_baseline_takes_the_ops_storage_key():
    """Validation calls the baseline with the op's call, storage included; sglang's kernel reads the rows' strides."""
    assert "storage" in inspect.signature(KDA_CHAIN_VERIFY_SNAPSHOTS.baseline.baseline).parameters
