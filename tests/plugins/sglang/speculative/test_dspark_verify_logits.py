# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark's verify logits on the TP shards (dspark_verify_logits) on SGLang 1.0.0: the steps it takes around
SGLang's verify epilogue, logits and argmax hand SGLang's own calls through where nothing was kept on the
shards."""

from types import SimpleNamespace

import pytest

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.speculative import dspark_verify_logits

VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
ROUTES = {
    declared.target: declared
    for declared in hook.routes()
    if declared.route.__module__ == dspark_verify_logits.__name__
}
# what SGLang 1.0.0's DSpark worker passes its verify epilogue
EPILOGUE_ARGS = dict(
    max_bs=8,
    verify_num_draft_tokens=4,
    device="cpu",
    tp_sync=object(),
    commit_ctx=None,
    simulated_correct_len=None,
    simulate_fold=False,
    fused_accept_tail=True,
    accept_tail_min_bs=1,
    accept_tail_max_bs=0,
    deferred_draft_kv=None,
    post_fold=False,
)


def route(target):
    return ROUTES[target].route


def test_every_step_is_declared_on_sglang_1_0_0_only():
    assert ROUTES
    assert {declared.versions for declared in ROUTES.values()} == {("1.0.0",)}


def test_the_tail_argmax_is_sglang_s_sampling_argmax():
    assert f"{VERIFY}.sampling_argmax" in ROUTES
    assert f"{VERIFY}._row_argmax" not in ROUTES


def test_the_epilogue_is_built_with_sglang_s_arguments():
    received = []
    epilogue = SimpleNamespace()
    route(f"{VERIFY}.DsparkVerifyEpilogue.__init__")(
        lambda self, **kwargs: received.append((self, kwargs)), epilogue, **EPILOGUE_ARGS
    )
    assert received == [(epilogue, EPILOGUE_ARGS)]


def test_an_argmax_of_logits_no_graph_kept_on_the_shards_is_sglang_s():
    logits = SimpleNamespace(data_ptr=lambda: 1, shape=(2, 8))
    assert route(f"{VERIFY}.sampling_argmax")(lambda logits: ("sglang", logits), logits) == ("sglang", logits)


@pytest.mark.parametrize("defer", [True, False], ids=["deferred", "not_verify"])
def test_logits_sglang_defers_or_that_are_not_a_verify_s_are_sglang_s(defer):
    # an epilogue was built: the process runs a DSpark verify
    route(f"{VERIFY}.DsparkVerifyEpilogue.__init__")(
        lambda self, **kwargs: None, SimpleNamespace(), **EPILOGUE_ARGS
    )
    processor = SimpleNamespace(defer_verify_gather=defer)
    metadata = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: defer))
    calls = []

    def sglang(self, hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer):
        calls.append(self)
        return "sglang"

    get_logits = route("sglang.srt.layers.logits_processor.LogitsProcessor._get_logits")
    assert get_logits(sglang, processor, object(), object(), metadata) == "sglang"
    assert calls == [processor]
