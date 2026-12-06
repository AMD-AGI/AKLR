# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The layer kernel's api, and the vLLM route that runs Kimi-K3's and Kimi-K3.1's decoder layers on the two layer
kernels.

vLLM has these launches itself (``models/kimi_k3/amd/specialized_decode``, in vLLM 0.34.0 for Kimi-K3 and in the
Kimi-K3.1 image), behind ``decode_backend=latency_specialized``, which the daily recipes do not set and their
deployment refuses (the KV connector, ``max_num_seqs``). The route serves the same steps with the recipe as it is:
a decode step of whole requests verifying their drafts, at the rows of ``kimi_k3_layer_post``'s committed schemas
(one request's 5, two requests' 10), runs every MoE layer after the first on ``kimi_k3_layer_post``. In front of it
a KDA layer's attention is ``kimi_k3_kda_pre``'s launch at a one-request step, and vLLM's own attention ops up to
o_proj's input (``_to_o_proj``) at a two-request step, as a layer's that is not KDA is at any (Kimi-K3's MLA layers,
Kimi-K3.1's DSA layers: the two models have the same layers otherwise, and the same kernels serve both): from five
rows to ten the two launches together grow by more than vLLM's own ops do, so the layer launch alone is tried there
(``served_rows``, with the two limits of the server's environment that move which steps are taken and where the KDA
launch runs). A KDA layer whose in-projection vLLM quantizes fp8 per channel on aiter's preshuffled per-token GEMM
(Kimi-K3's daily recipe: the rows it reads fp8 per token) runs on ``kimi_k3_kda_pre_fp8`` in its place, the same
launch on that in-projection (``in_projection``). One whose in-projection neither op takes is no KDA launch's at
any step: the route decides layer by layer when it plans a model, and such a layer runs vLLM's own attention up to
o_proj's input, then ``kimi_k3_layer_post``, at every step it takes (``Plan.own_kda``). Every other step is vLLM's
own forward, untouched.

Two things are the Kimi-K3.1 image's alone (``_k31_image``), and vLLM 0.34.0's steps are as without them. A
two-request step runs its KDA layers' attention on ``kimi_k3_kda_pre`` too: served on that image, the launch is
ahead of vLLM's own KDA attention there by about 0.1 ms a step. And a DSA layer's head is one launch where
``kimi_k3_dsa_pre`` serves it (``dsa_head``, at the steps ``dsa_head_rows`` names): the attention side's
attention-residual read, ``fused_qkv_a_proj``, the prologue and ``g_proj``, four launches of vLLM's, the first
and the third AKLR's own ops there already. The layer's attention stays vLLM's own ops (its query gather, its
indexer on the auxiliary stream, the sparse attention and the combine cross the DCP group). The op runs before
vLLM's forward of the layer, which takes its tensors in place of those launches: its prologue through the DSA
prologue route's hand-over (``dsa_prologue.hand_over``), its two projections through modules that hand tensors
back for the length of the call. Behind the head, the layer's query gather and index are ``kimi_k3_dsa_mid``'s
one launch where that op takes the step (asked in ``dsa_head``, with the head's tensors: ``dsa_mid.api``), and
its merge, sparse attention and combine ``kimi_k3_dsa_back``'s (``dsa_back.api``); vLLM's forward of the layer
runs either way, and is handed their results at the calls it would have launched. The head has a verdict of its
own (``dsa_head_verdict``, agreed over the TP group in ``_agreed``): where a rank's dispatcher would not serve
it, or a layer's step is not one vLLM's prologue path takes, every rank keeps vLLM's four launches there and the
step is served as before, the line ``keeps vLLM's own DSA heads in`` saying why.
``AKLR_KIMI_K3_DSA_PRE_MAX_ROWS=0`` or ``AKLR_DISABLE=kimi_k3_dsa_pre@1.0`` keeps them in every step. The first
step's check has the head on the kernels' side of every DSA layer; at two requests its launch is in no step's
check, as ``kimi_k3_kda_pre``'s there: its schemas' validation alone holds it.

The route is ``KimiLinearModel.forward``, not a layer's: with amd_kernels' fused all-reduce on (the Kimi-K3.1
image's default without the specialized decode), vLLM's loop takes a layer's output for a TP partial, in the next
layer's attention residual, in the hidden states the draft reads and in the final read (``linear.py``,
``_akr_mlp_deferred``); the layer kernel's output is reduced already, so a served step runs the loop here, with
those three reading it as it is. vLLM 0.34.0's loop has no such partial: there the loop here is vLLM's with the
layers' launches in the layers' place. The first layer, the embedding, the final read and the norm stay vLLM's.

``kimi_k3_layer_post`` waits inside its launch on every other rank of the TP group, so a rank that serves a step
while another declines it leaves the first spinning until its wait gives up. Every decision here therefore reads
only what is the same on every rank (the step's rows and metadata, vLLM's config, whether a graph is being captured,
which state tensors are bound) or is agreed over the TP group: every rank's dispatcher's verdict on every layer's
two calls, the peer memory's set-up, and the first step's check against vLLM's own layers. Operands a rank has
alone (the step's slot indices) go over dense and aligned.

vLLM binds a KDA layer its convolution state and its recurrent states as two views of one pool, a slot's
recurrent states right after its convolution state. AKLR's dispatch key declines a call whose written tensor
shares its bytes' range with another tensor, whatever their strides, as those two do: ``kimi_k3_kda_pre`` takes
the pool's rows as one tensor instead, which the route makes of vLLM's two views without a copy
(``pooled_states``), and reads and writes both states in it. Where a layer's two states are not such rows the
step is vLLM's.

vLLM replays a CUDA graph for a decode step, and the route runs only where vLLM runs the model's Python: at an
eager step and at a graph's capture. A verify step of whole requests replays a FULL graph of its own, one a count
of requests (vLLM's uniform decode graphs): the route serves its capture, and the launches it makes there are what
every later step of that many requests replays. The PIECEWISE graph of as many rows is captured on one-row
requests and replayed by the other steps of that size: the route leaves it to vLLM. A FULL graph replayed for
fewer requests than it was captured for has whole requests of padding (vLLM's null state slot, one accepted
token), which the launches serve like real ones, as vLLM's own layer kernels do; with the recipe's capture sizes
every count of requests has a graph of its own, and no replay of the two graphs the route serves is one.

Before it serves anything the route checks the kernels once, on the first eager step of its kind that vLLM's layers
are whole on (vLLM's kernel warm-up runs one through the worker before any graph is captured). That step stays
vLLM's own, layer by layer, with the kernels beside it (``_checked_layer``): they run on copies of each layer's
inputs and on the layer's states, which are put back before vLLM's layer runs, so nothing of the kernels is left
in the step. Measured against vLLM's (``layer_check``, ``check_verdict``): the stream, the bank, the MoE's output,
the hidden states the draft reads, and a KDA layer's states at the step's slots. The eager pass vLLM makes inside a
graph capture's window is no such step: its custom all-reduce does not reduce there and hands back zeros
(``_reduces``), so whatever of vLLM's goes through it, the reduction of a layer's output among it, is no
reference, and the check waits. vLLM marks a dummy batch's rows as padding, which its stock MoE routers leave
without experts: the check has vLLM's layers compute them (``_no_row_padding``).

A two-request step has no eager step of vLLM's own before its graph is captured: vLLM's warm-up verifies one
request, then all of its requests, no count between. The one-request step's check covers it
(``_repeated_step``): the layer kernel's rows do not read one another, so its launches of ten rows are made of
the checked step's five, each twice, on what the layer hands the launch in a two-request step (after the route's
own call of vLLM's KDA attention, which runs on the checked step for it and whose states are measured), and
every row is held to vLLM's own layer's. Each count of rows has its own verdict: a launch that is wrong at ten
rows alone leaves the one-request steps served. Where the KDA launch runs at two requests too (the
environment's limit), its launch at that count is in no step's check: its schemas' validation alone holds it.

The MoE's output is not held to vLLM's own step's. The routed experts quantize their input and their
intermediate to 4-bit codes, so a rounding of the gate's input, which the kernels read off their own stream and
vLLM off its own, comes out as a difference of the output as large as a fault's. The check therefore runs vLLM's
MoE once more, on the kernels' own gate input, and holds the kernels' output to that, on all rows together and
on each row (``moe_bounds``: ``_SAME_DB``, ``_ROW_DB``, lower on Kimi-K3 at 10 rows); against vLLM's own step it
keeps a floor that only a gross error trips (``_FLOOR_DB``). The kernels' own gate input is the rows the layer kernel's
launch computed, read from where the launch leaves them in its rank's scratch (``_launch_rows``): the same
stream through vLLM's attention-residual op gives rows a bf16 step from them in some elements (another kernel's
sums and roundings), which is a rounding of the gate's input again. How far the op's rows are from the launch's
is in the line, without a bound.
Two correct routers may still take a row's last expert differently where vLLM's scores for the two candidates
all but tie; a layer whose MoE output misses its bound by such a row alone is not held against the kernels, and
the line names the row, the two scores and their gap (``_TIE_SCORE``).

A small eager step that the kernels do not take (real rows, outside a graph capture, fewer tokens than vLLM's
sequence-parallel prefill takes) is bound by the host, where being asked costs AKLR more than its kernels win:
its aiter provider at every aiter call, and every route of the vLLM plugin at every hooked call (some thousand a
step, each running the route and AKLR's dispatch to hand the call back). The route runs vLLM's own forward for
such a step with the provider declining and the routes standing aside inside it (``_why_not_aside``,
``aside.vllms_own``): a hooked call there is vLLM's own at the cost of one check, and nothing is traced
for it. A FULL graph's capture and the eager pass of its window are never such steps: the kernels a decode graph
records are chosen and warmed there. vLLM 0.34.0 has no sequence-parallel prefill and no such step: there every
step the kernels do not take goes back as it is.

With the image's recipe no served step with a prefill in it is eager, though: vLLM's breakable CUDA graphs and
capture sizes up to the largest step make it the replay of the PIECEWISE graph of the next size, where the
model's forward does not run and this route is not asked. A replay runs what the capture recorded, and vLLM's
attention functions between the recorded segments in Python (every KDA layer's recurrence, the DSA layers'
indexers), with the calls AKLR hooks inside them. So the decoder's PIECEWISE graphs under the sequence-parallel
size are AKLR-free as a whole (``_run_pw_graph``, a route on vLLM's run of a PIECEWISE graph): captured, and
replayed, with the provider declining and the routes standing aside, and the eager pass of such a graph's
capture window with them (``_prepare_inputs_to_capture`` notes which graph a window is for).

Each distinct thing the route does is logged once (``_once``): ``serves`` (by the step's rows and whether a graph
is being captured, with what ran in front of the layer launch at the KDA layers: the log of a served run says
which steps ran on which launches), ``runs vLLM's own forward for`` (the small eager steps),
``runs vLLM's own PIECEWISE graph for``
(those graphs, and the first served step that replayed one: its rows and requests), ``keeps AKLR in`` (why a
step under the sequence-parallel size was not run so, once a reason), ``leaves to vLLM`` (not its kind of step),
``waits`` (its kind, which it cannot serve yet), ``checked`` (what the check measured, whatever its verdict: the
layers apart, the first of them with every figure against its bound, its worst row and the two norms, each
thing's lowest figure over the layers, the rows excused, and aiter's tuned row for vLLM's MoE at those rows,
``aiter_moe_choice``; a line a count of rows it covers), ``keeps vLLM's own DSA heads in`` (the Kimi-K3.1
image's: a served step whose DSA layers' heads kimi_k3_dsa_pre was to run, by why not) and
``falls back`` (its kind, which it will not
serve): there, for a call the dispatcher declines, the op and layer, its reason, the rule of its key the call
breaks where it is out of the contract (``declined_rule``) and every operand as the key reads it (a tensor's
shape, strides, dtype and its first byte past the key's alignment).

The kernels keep their group's state in their own sources (``runtime.py``): the route sets it up through the
packages of the kernels the dispatcher serves the layers with, at the first step of its kind outside a graph
capture, tells the layer kernel's group where each step begins (``_step``: its launches' tags are the step's
epoch and their slot in it), and watches the kernels' FAILED words after every step from their first launch on
(``failstop``), until a failed check: a route that launches no kernel has no watch after a step.
``AKLR_DISABLE=kimi_k3_layer_post@1.0`` (or ``kimi_k3_kda_pre@1.0``, ``kimi_k3_kda_pre_fp8@1.0``) hands every step
to vLLM."""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import math
import os
import pkgutil
import sys
import threading
import weakref
from collections.abc import Mapping
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.contract.semantics import torch_dtypes
from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.aside import is_standing_aside, vllms_own
from aklr.plugins.vllm.hook import original, vllm_route, vllm_version
from aklr.plugins.vllm.models.kimi_k3.dsa_mid import api as dsa_mid
from aklr.plugins.vllm.models.kimi_k3.dsa_pre.api import kimi_k3_dsa_pre
from aklr.plugins.vllm.models.kimi_k3.dsa_pre.contract import KIMI_K3_DSA_PRE
from aklr.plugins.vllm.models.kimi_k3.dsa_prologue import api as dsa_prologue
from aklr.plugins.vllm.models.kimi_k3.kda_pre.api import kimi_k3_kda_pre, kimi_k3_kda_pre_fp8
from aklr.plugins.vllm.models.kimi_k3.kda_pre.contract import KIMI_K3_KDA_PRE, KIMI_K3_KDA_PRE_FP8
from aklr.plugins.vllm.models.kimi_k3.layer_post import failstop
from aklr.plugins.vllm.models.kimi_k3.layer_post.contract import KIMI_K3_LAYER_POST

__all__ = [
    "Plan",
    "aiter_moe_choice",
    "check_verdict",
    "declined_rule",
    "dsa_head",
    "dsa_head_rows",
    "dsa_head_verdict",
    "forget",
    "graph_route",
    "in_projection",
    "kimi_k3_layer_post",
    "layer_check",
    "moe_bounds",
    "pooled_states",
    "served_rows",
    "step_reason",
    "step_verdict",
]

_LOGGER = logging.getLogger(__name__)
# the Kimi-K3.1 image, and the vLLM release Kimi-K3's daily recipe runs
_VERSIONS = ("0.0.0+kk31.020490a.rocm100.rocm100", "0.34.0")
# the routes on vLLM's graph machinery: the Kimi-K3.1 image's sequence-parallel prefill, which vLLM 0.34.0 has not
_GRAPH_VERSIONS = _VERSIONS[:1]
_LINEAR = "vllm.models.kimi_k3.amd.linear"
_GRAPHS = "vllm.v1.worker.gpu.cudagraph_utils"
_TP = 8  # the launch's ranks: vLLM's TP group, which the decode context parallel group must be
_HEAD_DIM = 128
# the dispatcher declines an operand whose address is not a multiple of this (its fast key's MIN_PTR_ALIGN_BYTES)
_ALIGN = 16
# What the first step's check measures of each layer (``layer_check``), the kernels' against vLLM's own on the same
# inputs, and the bounds it holds them to. Behind an MLA or DSA layer the stream is sums of the same bf16 terms
# in another order; the MoE's output carries the experts' MXFP4 inputs, where a last bit of the latent moves a
# code (aiter's own kernels are 28 dB from the reference there) and a tie in the routing moves one expert of a
# row's 16. A missing or doubled reduction, a term left out or a scale off are under 12 dB, in every layer of
# their kind.
# Behind a KDA layer the stream carries the attention's output (alone at a block's first layer), o_proj of
# kimi_k3_kda_pre's core, which the op's contract holds to 35 dB of its reference; a KDA layer's states at the
# step's slots, which vLLM's own test of its launch holds to 60 dB of its ops': a recurrence from the wrong state
# or token, or a missed update, is under 10 dB. On a step of padding slots a KDA layer's attention is zero on
# both sides, and its states are as they were.
_STREAM, _BANK, _OUT, _DRAFT = (
    "the stream",
    "the bank",
    "the MoE's output",
    "the hidden states the draft reads",
)
# the kernels' MoE output against vLLM's MoE run on the gate input the kernels' own stream and bank give
_OUT_SAME = "the MoE's output on the kernels' own input"
# a KDA layer's two states, as vLLM binds them
_KDA_STATES = ("the convolution state", "the recurrent states")
# the rows vLLM's attention-residual op makes for the MoE of the kernels' stream and bank, against the rows the
# layer kernel's launch computed of them (``_launch_rows``): no bound, the op is not the kernels'
_GATE = "vLLM's op's MoE input against the launch's own"
# The launch's own rows are within a bf16 step an element of the op's, 42 dB and more: rows read further off
# than this are not the launch's gate input (a kernel that keeps them elsewhere), and vLLM's MoE runs on the
# op's rows instead
_ROWS_DB = 30.0
_MEASURED = (_STREAM, _BANK, _OUT_SAME, _OUT, _GATE, _DRAFT, *_KDA_STATES)
_PREFIX_DB, _OUT_DB, _ATTN_DB, _STATE_DB = 40.0, 15.0, 25.0, 30.0
# The MoE's output, against which input. The routed experts take their input (the latent: the gate input's
# down projection, rounded to bf16) and their intermediate as 4-bit codes (MXFP4 per 32 columns; the kernels and
# vLLM by the same conversion, to nearest with ties to the even code). A code that flips moves its value by a
# whole step, so a rounding before a quantizer comes out many times larger behind it, and there are two in a
# row. With the reference's arithmetic at Kimi-K3.1's widths (5 rows of 16 experts, synthetic weights) the routed
# sum of two right paths is 22 dB apart where every element of the gate's input is off at 60 dB of the row,
# 17.4 dB at 50 dB and 16.4 dB at 44 dB, which is where the kernels' own stream is from vLLM's behind a KDA
# layer: served starts read 15 to 17 dB against vLLM's own step at their least layer, at a clear gap of the
# router's. No bound on that figure tells a fault from the input's rounding.
#
# So the kernels' MoE is held to vLLM's MoE on the kernels' own gate input (vLLM's op on the kernels' stream and
# bank, then vLLM's MoE). What is left between two right paths there is the launch's own gate input against
# vLLM's op's of the same stream, and the summing order of the down projection: a bf16 step in an element or a
# few of a row. Over 60 such steps the reference's arithmetic gives, with one element of the gate's input and 4
# of the latent a step off in every row, 24.8 dB at least on all rows together and 20.7 dB on a row (30 dB the
# median); with 4 and 16 elements 23.3 and 20.0 dB; with 8 and 32, 22.0 and 19.4 dB. Wrong kernels on top of
# that: an output a tenth large is 19.7 dB at most (20.0 dB alone); one row's least-weighted expert another one
# is 15.4 dB at most on that row, and 18.9 to 21.7 dB on all rows, which is why a row has a bound of its own; a
# lost row is 0 dB; a quantizer that rounds toward zero 6 dB, one at the MX specification's scale (floor,
# saturating) 14 dB, and one that breaks ties the other way 16 dB (a bf16 latent value in ninety is at a tie:
# to nearest still, but as far from vLLM's as a wrong expert, so no bound admits the one and not the other).
# _SAME_DB on all rows together and _ROW_DB on each row lie between the two. Against vLLM's own step the output
# keeps a floor that a gross error alone trips (_FLOOR_DB: 5 dB under the least a right kernel showed, over a
# lost row's and a toward-zero quantizer's); without vLLM's MoE on the kernels' input it is held to _OUT_DB as
# before.
_SAME_DB, _ROW_DB, _FLOOR_DB = 21.0, 17.0, 10.0
# Kimi-K3's (MLA) reference, vLLM 0.34.0's MoE through aiter's tuned table (block_m 16, a bf16 atomic second
# stage at both 8 and 16 tokens, as the check's line reports), sits further from the layer kernel at 10 rows than
# at 5: 19.4 to 20.2 dB on all rows and 18.1 dB on the worst row, with the same experts and weights within 6e-8
# of vLLM's, against 40.9 dB at 5 rows; a right kernel's worst row has been seen at 15.0 dB there (against 43 dB
# for vLLM's own step's rows), so that bound decides by noise. Why the 10-row reference moves is not settled: a
# two-request step's check of 10 rows and more has bounds of 18 and 15 dB; Kimi-K3's check of such steps made of
# a one-request step's rows (``_repeated_step``) holds them to vLLM's MoE on the rows they repeat, repeated, with
# the bounds of that many rows (``_against_vllm``); fewer rows and Kimi-K3.1's (DSA) have _SAME_DB and _ROW_DB
# (``moe_bounds``).
_MLA_SAME_DB, _MLA_ROW_DB, _MLA_ROWS = 18.0, 15.0, 10
# what has a bound on each row beside its bound on all rows together (the check's ``row_db``)
_ROW_BOUNDED = frozenset({_OUT_SAME})
# A row at a routing near-tie. A row's experts are the 16 highest of sigmoid(x . w) + bias over the 896, x the
# gate's input. A logit x . w is a float32 sum of 7168 products of bf16 values, each exact, whose additions an
# implementation rounds in an order of its own, each by at most 2**-24 of its partial sum: with partial sums of a
# logit's size (a few units) that is about sqrt(7168 / 3) * 2**-24 * a few, 1e-5 of the logit and, by the
# sigmoid's slope, at most a quarter of that of the score; and the launch's own x may be a bf16 step from the
# one vLLM's op makes of the same stream in an element or two (about 1e-4 of a logit each). Two correct routers
# therefore rank a row's 16th and 17th experts either way where their scores all but tie: the row's MoE output
# is then one expert of sixteen apart (about 9 dB of the row), which no bound on the output can tell from a
# fault. The check tells it by the cause. Where a row of the MoE's output is under the bound it is held to, it
# reads vLLM's 16th and 17th scores for that row from the gate's input (the one that output's reference was run
# on) and weights, in exact sums. Within _TIE_SCORE of each other the row is at a near-tie (2**-13, some thirty
# times the summing above). What is excused is bounded, so that kernels that are wrong cannot pass by it: the
# layer's worst row alone, and only off by less than itself (a lost, doubled or negated row is not); the layer's
# other rows must meet the bounds, together and each, as all of them had to; nothing else may be under its bound
# in the layer; and _TIE_LAYERS layers of a step at most, 4 of its 460 rows of layers.
_TOPK, _TIE_SCORE, _TIE_LAYERS = 16, 2.0**-13, 4
# What a line of the route says it does with a step (``_once``). A one-request verify step it will not serve: it
# falls back. One it cannot serve yet, and will once vLLM's start gets there: it waits. A step of the committed
# rows that is not its kind (vLLM captures a PIECEWISE graph of that many rows on a dummy batch of one-row
# requests, which no one-request verify step replays): it leaves it to vLLM. The steps it serves, by whether a
# graph is being captured: a served capture is the graph vLLM replays for every later step of that kind. The
# first step's check: what it measured, whatever its verdict. The steps it runs as vLLM's own forward with AKLR's
# aiter provider declining and the vLLM plugin's routes standing aside, and the PIECEWISE graphs it has vLLM
# capture and replay so. A step under vLLM's sequence-parallel size that keeps the provider and the routes, by why.
# A served step whose DSA layers keep vLLM's own head where kimi_k3_dsa_pre was to run it, by why.
_FALLS_BACK, _WAITS, _LEAVES, _SERVES, _CHECKED_STEP, _OWN, _OWN_GRAPH, _KEEPS, _HEADS = (
    "falls back",
    "waits",
    "leaves to vLLM",
    "serves",
    "checked",
    "runs vLLM's own forward for",
    "runs vLLM's own PIECEWISE graph for",
    "keeps AKLR in",
    "keeps vLLM's own DSA heads in",
)
# Two limits of the server's environment besides the most rows of a verify step the route takes
# (``served_rows``, ``dsa_head_rows``): the most rows of one whose KDA layers run their attention on
# kimi_k3_kda_pre, and of one whose DSA layers run their head on kimi_k3_dsa_pre
_KDA_MAX_ROWS, _DSA_MAX_ROWS = "AKLR_KIMI_K3_KDA_PRE_MAX_ROWS", "AKLR_KIMI_K3_DSA_PRE_MAX_ROWS"
_SEEN: set[str] = set()
# the graph whose capture window vLLM last prepared on this thread: ``piecewise`` is its tokens where it is a
# PIECEWISE graph (``_prepare_inputs_to_capture``)
_WINDOW = threading.local()
# the routes on vLLM's graph machinery that are declared (``graph_route``), by name
_GRAPH_ROUTES: set[str] = set()
# the kinds of step served so far, (rows, whether in a graph capture): each logged once
_SERVED: set[tuple[int, bool]] = set()
# each model's layers as the route runs them, or why it runs none (by id: a process holds its model for good)
_PLANS: dict[int, Plan | str] = {}
# each model's marked expert weights by layer
_EXPERTS: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
# the agreed verdict on a model's step by its rows, whether its KDA layers run kimi_k3_kda_pre, whether its DSA
# layers' heads may run on kimi_k3_dsa_pre and whether a graph is being captured: the state tensor it was agreed
# for (a weak reference: a re-bound cache is another tensor on every rank at once) and the verdict
_VERDICTS: dict[tuple[int, int, bool, bool, bool], tuple[Any, _Verdict]] = {}
# vLLM 0.34.0's fp8_per_channel linear method (per-token fp8 rows, the weight's scale a row) and the GEMM it runs on
# with aiter where aiter's table has the shape, which holds the weight in shuffle_weight's 16 x 16 tiles: the
# in-projection kimi_k3_kda_pre_fp8 takes (``in_projection``)
_FP8_METHOD, _FP8_GEMM = "Fp8PtpcOnlineLinearMethod", "AiterPreshuffledPerTokenFp8ScaledMMLinearKernel"
# each fp8 in-projection's operands by its linear: (the weight and scales they are of, the operands: a view of the
# weight marked shuffled, and the scales)
_FP8_IN: dict[int, tuple[torch.Tensor, torch.Tensor, dict]] = {}
# the kernels' group state by (device, kernel package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the first-step check's agreed verdict by device
_CHECKED: dict[torch.device, bool] = {}
# its agreed verdict on the steps of each count of rows it covered: the checked step's own, and the taken counts
# that are multiples of it (``_repeated_step``)
_ROWS_CHECKED: dict[tuple[torch.device, int], bool] = {}
# the kernels whose fail-stop is watched, (device, kernel package)
_WATCHED: set[tuple[torch.device, str]] = set()


@api(KIMI_K3_LAYER_POST)
def kimi_k3_layer_post(
    core,
    prefix,  # the attention's output folded in, in place
    bank,
    o_weight,
    res_proj_weight,
    res_norm_weight,
    post_norm_weight,
    router_weight,
    correction_bias,
    latent_down_weight,
    shared_gate_up_weight,
    shared_down_weight,
    w1,
    w1_scale,
    w2,
    w2_scale,
    latent_norm_weight,
    latent_up_weight,
    topk=16,
    tp_size=8,
    n_blocks=8,
    new_block=False,
    eps=1e-5,
    out=None,
): ...


class Plan(NamedTuple):
    """A model's layers as the route runs them: the KDA layers the KDA launch runs at the steps that run it
    (kimi_k3_kda_pre, or kimi_k3_kda_pre_fp8 on an fp8 in-projection; every other layer runs vLLM's attention
    ops), the one epsilon of every norm, the gate's floor, the first KDA layer's name (its metadata is the step's),
    what the layers that are not KDA have for attention (Kimi-K3.1's DSA, Kimi-K3's MLA), and the KDA layers whose
    attention is vLLM's own at every step with what of their in-projection neither KDA op takes."""

    kda: frozenset[int]
    eps: float
    lower_bound: float
    kda_prefix: str
    other: str = "DSA"
    own_kda: frozenset[int] = frozenset()
    own_kda_why: str = ""


class _Verdict(NamedTuple):
    """The ranks' agreed verdict on a step: the reason it goes back to vLLM, else the packages of the kernels the
    dispatcher serves its layers with (``step_verdict``), and whether its DSA layers' heads run on
    kimi_k3_dsa_pre (``dsa_head_verdict``), whose kernel's package is then among them."""

    reason: FallbackReason | None
    packages: tuple[str, ...]
    dsa_pre: bool = False


def _once(reason: str, what: str = _FALLS_BACK, key: str | None = None) -> None:
    """Log each distinct line of the route once per process: ``what`` the route does (``_FALLS_BACK``, ``_WAITS``,
    ``_LEAVES``, ``_SERVES``, ``_CHECKED_STEP``, ``_OWN``, ``_OWN_GRAPH``, ``_KEEPS``, ``_HEADS``) and why. A line
    that names the step it was first said of is one line by its ``key``, whichever step that was."""
    line = f"{what}: {reason}"
    if not _said(what, reason if key is None else key):
        _SEEN.add(f"{what}: {reason if key is None else key}")
        _LOGGER.warning("aklr layer kernels route %s", line)


def _said(what: str, key: str) -> bool:
    """Whether ``_once`` has logged the line of this kind and key (or reason)."""
    return f"{what}: {key}" in _SEEN


def forget() -> None:
    """Forget the lines the route has logged and the capture window vLLM last prepared on this thread: the route
    says each thing again, as in a new process. For a start that failed and for tests, never under a running
    model."""
    _SEEN.clear()
    _WINDOW.piecewise = None


@functools.cache
def _schema_rows(op_package: str) -> frozenset[int]:
    """The rows of the workloads of an op's committed schemas."""
    paths = committed_schema_paths(op_dir(op_package))
    return frozenset(
        w["axes"]["n_tokens"] for path in paths for w in json.loads(path.read_text())["workloads"]
    )


def served_rows(*, k31: bool = False) -> tuple[frozenset[int], frozenset[int]] | str:
    """(The rows of the verify steps the route takes, the rows of those whose KDA layers run their attention on
    kimi_k3_kda_pre), or why it takes none.

    The route takes the rows kimi_k3_layer_post's committed schemas hold: a one-request step's and a two-request
    step's. A KDA layer's attention is kimi_k3_kda_pre's launch at a one-request step alone (the least rows):
    the two launches grow by more from one request's rows to two requests' than vLLM's own ops do, and at more
    rows the layer runs vLLM's own KDA attention up to o_proj's input, then kimi_k3_layer_post, as an MLA or DSA
    layer does. On the Kimi-K3.1 image (``k31``) it is kimi_k3_kda_pre's launch at every step the route takes:
    served there at two requests, the launch is ahead of vLLM's own KDA attention up to o_proj's input by about
    0.1 ms a step. Two variables of the server's environment (every rank's is the server's) move the limits, so
    that served arms of one build tell what each launch is worth at a count of rows:
    ``AKLR_KIMI_K3_LAYER_POST_MAX_ROWS``, the most rows of a step the route takes (unset: every committed
    count), and ``AKLR_KIMI_K3_KDA_PRE_MAX_ROWS``, the most rows of a step whose KDA layers run on
    kimi_k3_kda_pre (unset: a one-request step's, on the Kimi-K3.1 image every step the route takes; 0: none). A
    value that is no count of rows is the reason."""
    post, kda = _schema_rows(KIMI_K3_LAYER_POST.op_package), _schema_rows(KIMI_K3_KDA_PRE.op_package)
    limits = []
    for name, default in (
        ("AKLR_KIMI_K3_LAYER_POST_MAX_ROWS", max(post, default=0)),
        (_KDA_MAX_ROWS, (max if k31 else min)(post, default=0)),
    ):
        value = getattr(env, name)
        if value and not value.isdecimal():
            return f"{name}={value!r} is not a count of rows"
        limits.append(int(value) if value else default)
    taken = frozenset(r for r in post if r <= limits[0])
    return taken, frozenset(r for r in taken & kda if r <= limits[1])


def dsa_head_rows(taken: frozenset[int], environ: Mapping[str, str] = os.environ) -> frozenset[int] | str:
    """The rows of the steps the route takes (``taken``, ``served_rows``' first) whose DSA layers run their head
    on kimi_k3_dsa_pre, or why none: the Kimi-K3.1 image's, where that op's own routes are. A DSA layer's head
    (its attention-residual read, its two projections and its prologue, four launches of vLLM's) is
    kimi_k3_dsa_pre's launch at the taken steps that op's schemas hold. A third variable of the server's
    environment moves the limit: ``AKLR_KIMI_K3_DSA_PRE_MAX_ROWS``, the most rows of a step whose DSA layers'
    heads run on kimi_k3_dsa_pre (unset: every step the route takes; 0: none). A value that is no count of rows
    is the reason."""
    value = environ.get(_DSA_MAX_ROWS, "")
    if value and not value.isdecimal():
        return f"{_DSA_MAX_ROWS}={value!r} is not a count of rows"
    limit = int(value) if value else max(taken, default=0)
    return frozenset(r for r in taken & _schema_rows(KIMI_K3_DSA_PRE.op_package) if r <= limit)


@functools.cache
def _k31_image() -> bool:
    """Whether the installed vLLM is the Kimi-K3.1 image (``_VERSIONS``' first): what was measured on that image
    alone (kimi_k3_kda_pre at a two-request step) and the hand-overs to the ops whose own routes are that image's
    (kimi_k3_dsa_pre, kimi_k3_dsa_mid) are behind it, and vLLM 0.34.0's steps are as without them."""
    try:
        return vllm_version() == _VERSIONS[0]
    except importlib.metadata.PackageNotFoundError:  # no vLLM at all: nothing is the image's
        return False


@functools.cache
def _rows() -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """``served_rows`` of this server and, on the Kimi-K3.1 image, ``dsa_head_rows`` of the steps it takes, read
    once: no rows where a limit is no count (said once)."""
    image = _k31_image()
    rows = served_rows(k31=image)
    heads = dsa_head_rows(rows[0]) if image and not isinstance(rows, str) else frozenset()
    for said in (rows, heads):
        if isinstance(said, str):
            _once(said)
            return frozenset(), frozenset(), frozenset()
    return (*rows, heads)


def _committed_rows() -> frozenset[int]:
    """The rows of the steps the route takes: a step of any other count goes back to vLLM before anything is
    agreed."""
    return _rows()[0]


def _kda_pre_runs(rows: int) -> bool:
    """Whether a taken step of ``rows`` rows runs its KDA layers' attention on kimi_k3_kda_pre (else vLLM's own
    KDA attention, then kimi_k3_layer_post)."""
    return rows in _rows()[1]


def _dsa_pre_runs(rows: int) -> bool:
    """Whether a taken step of ``rows`` rows may run its DSA layers' heads on kimi_k3_dsa_pre (else vLLM's own
    four launches there), where the ranks' dispatchers serve them (``dsa_head_verdict``)."""
    return rows in _rows()[2]


def step_reason(metadata: Any, rows: int) -> str | None:
    """None if a step's KDA metadata (vLLM's ``GDNAttentionMetadata``, the same on every TP rank) is a speculative
    verify step of whole requests of one length filling ``rows`` rows, else why not: vLLM's own test of the steps
    its layer kernels serve (``specialized_decode/runtime/decode.py``, ``step_reason``)."""
    if metadata is None or metadata.spec_sequence_masks is None:
        return "not a speculative verify step"
    if metadata.num_prefills or metadata.num_decodes or metadata.num_spec_decodes < 1:
        return "not a pure verify step"
    window = metadata.spec_state_indices_tensor.size(-1)
    if metadata.uniform_spec_sequence_length != window or metadata.num_spec_decodes * window != rows:
        return "requests of different lengths"
    return None


def _plan(model) -> Plan | str:
    """``model``'s plan, or why the route runs none of its steps: what the kernels are built for that the ops'
    contracts do not see, read from vLLM's config and the loaded layers (the same on every rank)."""
    from vllm import envs
    from vllm.distributed import get_dcp_group, get_pp_group, get_tp_group
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    tp, dcp, config = get_tp_group(), get_dcp_group(), model.config
    if get_pp_group().world_size != 1 or model.start_layer != 0:
        return "pipeline parallel"
    if tp.world_size != _TP or dcp.world_size != _TP or dcp.rank_in_group != tp.rank_in_group:
        return f"TP{tp.world_size} with DCP{dcp.world_size}: the kernels are built for TP{_TP} with DCP{_TP} over it"
    if config.attn_res_block_size is None:
        return "not Kimi-K3 or Kimi-K3.1 (no attention residuals)"
    if is_conv_state_dim_first():
        return "the convolution state is stored channels first"
    kda, own_kda, quantized, eps, bounds = set(), set(), set(), set(), set()
    for i in range(1, model.end_layer):
        layer = model.layers[i]
        mlp, attn = layer.mlp, layer.self_attn
        experts = getattr(getattr(mlp, "experts", None), "routed_experts", getattr(mlp, "experts", None))
        method = getattr(experts, "quant_method", None)
        if not getattr(mlp, "use_latent_moe", False) or getattr(mlp, "shared_experts", None) is None:
            return f"layer {i}: no latent MoE with shared experts"
        if mlp.routed_scaling_factor != 1.0 or getattr(mlp.routed_expert_norm, "weight", None) is None:
            return f"layer {i}: a routed scaling factor, or no latent norm"
        if getattr(getattr(method, "mxfp4_backend", None), "name", None) != "AITER_MXFP4_BF16" or not getattr(
            method, "is_k3_situ_aiter", False
        ):
            return f"layer {i}: the experts are not aiter's MXFP4 SiTU (AITER_MXFP4_BF16)"
        eps |= {
            float(norm.variance_epsilon)
            for norm in (
                layer.self_attention_res_norm,
                layer.input_layernorm,
                layer.mlp_res_norm,
                layer.post_attention_layernorm,
                mlp.routed_expert_norm,
            )
        }
        if config.is_kda_layer(i):
            if layer.is_block_write_layer and layer.block_write_idx != layer.prev_valid_blocks:
                return (
                    f"layer {i}: writes bank row {layer.block_write_idx} of {layer.prev_valid_blocks} written"
                )
            operands = in_projection(attn)
            if not isinstance(operands, str) and "in_scale" in operands and envs.VLLM_BATCH_INVARIANT:
                # vLLM's batch-invariant mode runs the fp8 linear on its dequantized weight in bf16
                operands = "float8_e4m3fn in VLLM_BATCH_INVARIANT's bf16 product"
            if isinstance(operands, str):
                # an in-projection neither KDA op computes: the attention stays vLLM's
                own_kda.add(i)
                quantized.add(operands)
                continue
            if attn.conv_size != 4 or attn.head_dim != _HEAD_DIM or attn.gate_lower_bound is None:
                return f"layer {i}: KDA of another convolution width or head, or without the gate's floor"
            kda.add(i)
            eps.add(float(attn.o_norm.eps))
            bounds.add(float(attn.gate_lower_bound))
        elif layer.is_block_write_layer or not hasattr(attn, "mla_attn"):
            return f"layer {i}: an attention the route does not run"
    if not (kda or own_kda) or len(eps) != 1 or len(bounds) > 1:
        return f"no KDA layer, or norms of different epsilons {sorted(eps)} or gate floors {sorted(bounds)}"
    other = "MLA" if getattr(config, "dsa_config", None) is None else "DSA"
    return Plan(
        frozenset(kda),
        eps.pop(),
        bounds.pop() if bounds else 0.0,
        model.layers[min(kda | own_kda)].self_attn.prefix,
        other,
        frozenset(own_kda),
        "; ".join(sorted(quantized)),
    )


def _first_kda(model, plan: Plan):
    """The first KDA layer's attention: its metadata is the step's, its state cache the model's."""
    return model.layers[min(plan.kda | plan.own_kda)].self_attn


def _experts(model, i: int) -> tuple[torch.Tensor, ...]:
    """Layer ``i``'s routed experts (w1, w1_scale, w2, w2_scale) as the op tells their layout: vLLM's SiTU quant
    method holds them shuffled for aiter's a4w4 (the plan checked the method), which the dispatcher reads from
    ``is_shuffled``; the scales' bytes as e8m0. Views of the parameters, made once."""
    key = (id(model), i)
    if key not in _EXPERTS:
        mlp = model.layers[i].mlp
        experts = getattr(mlp.experts, "routed_experts", mlp.experts)
        w1, w2 = experts.w13_weight.data, experts.w2_weight.data
        w1.is_shuffled = w2.is_shuffled = True
        scales = [
            s.view(torch.float8_e8m0fnu) if s.dtype == torch.uint8 else s
            for s in (experts.w13_weight_scale.data, experts.w2_weight_scale.data)
        ]
        _EXPERTS[key] = (w1, scales[0], w2, scales[1])
    return _EXPERTS[key]


def _aligned(tensor: torch.Tensor, memo: dict) -> torch.Tensor:
    """``tensor`` dense and on the dispatcher's alignment: itself, else a copy (one a step's tensor)."""
    if tensor.is_contiguous() and tensor.data_ptr() % _ALIGN == 0:
        return tensor
    key = (tensor.data_ptr(), tuple(tensor.shape), tensor.stride())
    if key not in memo:
        memo[key] = torch.empty_like(tensor, memory_format=torch.contiguous_format).copy_(tensor)
    return memo[key]


def pooled_states(conv_state: torch.Tensor, recurrent: torch.Tensor) -> torch.Tensor | str:
    """vLLM's two views of a KDA layer's states as the one tensor kimi_k3_kda_pre takes them in: the pool's rows
    from a slot's convolution state to the end of its recurrent states, in rows of 128 bf16 words at the slots'
    pitch (nothing is copied). Else what is in the way: the two are not such rows of one pool."""
    slots, state_len, channels = conv_state.shape if conv_state.dim() == 3 else (0, 0, 0)
    if conv_state.dtype != torch.bfloat16 or channels % _HEAD_DIM or conv_state.stride()[1:] != (channels, 1):
        return (
            f"the convolution state is {tuple(conv_state.shape)}/{conv_state.stride()} {_dtype_name(conv_state)}, "
            "not dense bf16 rows of whole heads' channels"
        )
    heads = recurrent.shape[1] if recurrent.dim() == 4 else 0
    if recurrent.dtype != torch.float32 or tuple(recurrent.shape[2:]) != (_HEAD_DIM, _HEAD_DIM):
        return (
            f"the recurrent states are {tuple(recurrent.shape)} {_dtype_name(recurrent)}, not float32 states of "
            f"{_HEAD_DIM} by {_HEAD_DIM} a head"
        )
    if recurrent.shape[0] != slots or recurrent.stride()[1:] != (_HEAD_DIM * _HEAD_DIM, _HEAD_DIM, 1):
        return f"the recurrent states are {tuple(recurrent.shape)}/{recurrent.stride()}: not {slots} slots' dense rows"
    conv_bytes, apart = 2 * state_len * channels, recurrent.data_ptr() - conv_state.data_ptr()
    if apart != conv_bytes:
        return (
            f"the recurrent states lie {apart} bytes after the convolution state's first, not at its end "
            f"({conv_bytes})"
        )
    if 4 * recurrent.stride(0) != 2 * conv_state.stride(0):
        return (
            f"the recurrent states' slots are {4 * recurrent.stride(0)} bytes apart, the convolution state's "
            f"{2 * conv_state.stride(0)}"
        )
    if conv_state.untyped_storage().data_ptr() != recurrent.untyped_storage().data_ptr():
        return "the two states are views of different storages"
    slot_rows = (conv_bytes + 4 * heads * _HEAD_DIM * _HEAD_DIM) // (2 * _HEAD_DIM)
    return conv_state.as_strided(
        (slots, slot_rows, _HEAD_DIM), (conv_state.stride(0), _HEAD_DIM, 1), conv_state.storage_offset()
    )


def _dtype_name(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def in_projection(attn) -> dict | str:
    """The in-projection operands of a KDA layer's attention ``attn`` (vLLM's ``in_proj_qkvgfab``), else why neither
    KDA op takes it: kimi_k3_kda_pre's ``in_weight``, the bf16 weight vLLM holds; or kimi_k3_kda_pre_fp8's, vLLM's
    fp8_per_channel linear on aiter's preshuffled per-token GEMM (Kimi-K3's daily recipe): ``in_weight``, a view
    of the float8_e4m3fn weight vLLM holds for that GEMM in shuffle_weight's 16 x 16 tiles, marked so
    (``is_shuffled``, which vLLM's own tensor does not say), and ``in_scale``, its float32 scale a row. Nothing is
    copied, and vLLM's tensors are left as they are."""
    linear = attn.in_proj_qkvgfab
    weight = getattr(linear, "weight", None)
    if getattr(weight, "dtype", None) == torch.bfloat16:
        return {"in_weight": weight}
    kind = _dtype_name(weight) if isinstance(weight, torch.Tensor) else "no weight"
    method = getattr(linear, "quant_method", None)
    gemm = type(getattr(method, "fp8_linear", None)).__name__
    if kind != "float8_e4m3fn" or type(method).__name__ != _FP8_METHOD or gemm != _FP8_GEMM:
        return (
            f"{kind} by {type(method).__name__} on {gemm}, not fp8_per_channel's {_FP8_METHOD} on {_FP8_GEMM}"
        )
    scale = getattr(linear, "weight_scale", None)
    rows = weight.shape[0]
    if (
        not isinstance(scale, torch.Tensor)
        or scale.dtype != torch.float32
        or tuple(scale.shape) != (rows, 1)
        or getattr(linear, "input_scale", None) is not None
    ):
        shape = tuple(scale.shape) if isinstance(scale, torch.Tensor) else None
        return f"float8_e4m3fn with scales {shape}, not a float32 one a row and no input scale"
    kept = _FP8_IN.get(id(linear))
    if kept is None or kept[0] is not weight or kept[1] is not scale:
        view = weight.detach()
        view.is_shuffled = True
        kept = _FP8_IN[id(linear)] = (weight, scale, {"in_weight": view, "in_scale": scale})
    return kept[2]


def _kda_op(call: dict) -> tuple:
    """The KDA op of a call (``_kda_call``) and its contract: kimi_k3_kda_pre_fp8's on an fp8 in-projection."""
    if "in_scale" in call:
        return kimi_k3_kda_pre_fp8, KIMI_K3_KDA_PRE_FP8
    return kimi_k3_kda_pre, KIMI_K3_KDA_PRE


def _kda_call(layer, plan: Plan, metadata, prefix, delta, bank, core, memo: dict) -> dict:
    """The KDA op's arguments for KDA layer ``layer`` in a step of metadata ``metadata`` (``_kda_op``: on an fp8
    in-projection kimi_k3_kda_pre_fp8's): the layer's weights as views, its in-projection's operands
    (``in_projection``, which the plan found it to have), its two states as the pool's rows vLLM binds them in
    (``pooled_states``, which the step's verdict found them to be), the requests' slots dense."""
    attn = layer.self_attn
    requests = metadata.num_spec_decodes
    window = metadata.spec_state_indices_tensor.size(-1)
    hidden = prefix.shape[-1]
    return dict(
        prefix=prefix,
        delta=delta,
        bank=bank,
        res_proj_weight=layer.self_attention_res_proj.weight.view(hidden),
        res_norm_weight=layer.self_attention_res_norm.weight,
        in_norm_weight=layer.input_layernorm.weight,
        **in_projection(attn),
        fb_weight=attn.f_b_proj.weight,
        conv_weight=attn.conv1d.weight.view(-1, 4),
        states=pooled_states(*attn.kv_cache),
        a_log=attn.A_log,
        dt_bias=attn.dt_bias.view(-1, _HEAD_DIM),
        onorm_weight=attn.o_norm.weight,
        state_indices=_aligned(metadata.spec_state_indices_tensor[:requests, :window], memo).reshape(-1),
        num_accepted_tokens=_aligned(metadata.num_accepted_tokens[:requests], memo),
        n_blocks=layer.prev_valid_blocks,
        write_bank=bool(layer.is_block_write_layer),
        storage="strided_rows",
        eps=plan.eps,
        lower_bound=plan.lower_bound,
        core=core,
    )


def _post_call(model, i: int, plan: Plan, rank: int, core, prefix, bank, out) -> dict:
    """``kimi_k3_layer_post``'s arguments for layer ``i``: its weights as views, this rank's rows of the
    up-projection."""
    layer = model.layers[i]
    mlp, hidden = layer.mlp, prefix.shape[-1]
    up = mlp.routed_expert_up_proj.weight
    if not getattr(mlp.routed_output_transform, "row_sharded", False):
        up = up.narrow(0, rank * (hidden // _TP), hidden // _TP)
    w1, w1_scale, w2, w2_scale = _experts(model, i)
    new_block = bool(layer.is_block_write_layer)
    return dict(
        core=core,
        prefix=prefix,
        bank=bank,
        o_weight=layer.self_attn.o_proj.weight,
        res_proj_weight=layer.mlp_res_proj.weight.view(hidden),
        res_norm_weight=layer.mlp_res_norm.weight,
        post_norm_weight=layer.post_attention_layernorm.weight,
        router_weight=mlp.gate.weight,
        correction_bias=mlp.gate.e_score_correction_bias,
        latent_down_weight=mlp.routed_expert_down_proj.weight,
        shared_gate_up_weight=mlp.shared_experts.gate_up_proj.weight,
        shared_down_weight=mlp.shared_experts.down_proj.weight,
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        latent_norm_weight=mlp.routed_expert_norm.weight,
        latent_up_weight=up,
        topk=16,
        tp_size=_TP,
        n_blocks=layer.prev_valid_blocks + new_block,
        new_block=new_block,
        eps=plan.eps,
        out=out,
    )


def _dsa_step(wrapper, plan: Plan, rows: int):
    """A DSA layer's step as vLLM's multi-stream decode sees it where it forks (``_ms_fork``, ``models/kimi_k3/
    amd/dsa.py``): the operands it asks amd_kernels' prologue about, (the index block table's keys, the KV cache,
    the KV slots, the index cache, the index slots). Or why vLLM's forward of the layer would not take the
    prologue path a hand-over goes through (``dsa_head``): the wrapper is not the multi-stream one with that
    path on, a norm's epsilon is not the one the op takes, AKLR's routes stand aside, or vLLM's decode of this
    step is not multi-stream (its ``_ms_active``, the same on every rank)."""
    if is_standing_aside():
        return "AKLR's routes stand aside"
    if not getattr(wrapper, "akr_pro", False) or getattr(wrapper, "ms_state", None) is None:
        return "its attention is not vLLM's multi-stream DSA wrapper with the prologue path on"
    norms = (wrapper.q_a_layernorm.variance_epsilon, wrapper.kv_a_layernorm.variance_epsilon)
    if any(float(eps) != plan.eps for eps in (*norms, wrapper.indexer.k_index_norm.eps)):
        return f"its q, kv or key norm's epsilon is not the layer's norms' ({plan.eps:g})"
    from vllm.models.kimi_k3.amd import dsa

    is_active, operands = getattr(dsa, "_ms_active", None), getattr(dsa, "_akr_prologue_ctx", None)
    if is_active is None or operands is None:
        return "this vLLM has no multi-stream DSA decode to ask"
    if not is_active(wrapper):
        return "vLLM's multi-stream decode does not take the step"
    return tuple(operands(wrapper, rows)[1:])


def _dsa_call(layer, plan: Plan, step: tuple, prefix, delta, bank, memo: dict) -> dict:
    """``kimi_k3_dsa_pre``'s arguments for DSA layer ``layer`` in a step vLLM's fork sees as ``step``
    (``_dsa_step``): the layer's weights as views, the wrapper's extended qkv_a weight and g_proj's, its norms',
    vLLM's own KV cache of the layer and the step's slot mapping, dense and aligned. The outputs are the
    dispatcher's to allocate."""
    wrapper = layer.self_attn.mla_attn
    norm = wrapper.indexer.k_index_norm
    _, kv_cache, kv_slots, _, _ = step
    hidden = prefix.shape[-1]
    return dict(
        prefix=prefix,
        delta=delta,
        bank=bank,
        res_proj_weight=layer.self_attention_res_proj.weight.view(hidden),
        res_norm_weight=layer.self_attention_res_norm.weight,
        in_norm_weight=layer.input_layernorm.weight,
        qkv_weight=wrapper.fused_qkv_a_proj.weight,
        gate_weight=wrapper.g_proj.weight,
        q_norm_weight=wrapper.q_a_layernorm.weight.data,
        kv_norm_weight=wrapper.kv_a_layernorm.weight.data,
        key_norm_weight=norm.weight_bf16,
        key_norm_bias=norm.bias_bf16,
        kv_cache=kv_cache,
        kv_slots=kv_slots if kv_slots is None else _aligned(kv_slots, memo),
        n_blocks=layer.prev_valid_blocks,
        write_bank=bool(layer.is_block_write_layer),
        storage="strided_rows",
        eps=plan.eps,
        q_c=None,
        kv_c=None,
        index_key=None,
        index_weights=None,
        gate=None,
    )


def dsa_head_verdict(model, plan: Plan, rows: int, device, dtype) -> tuple[str, str]:
    """This rank's verdict on kimi_k3_dsa_pre at the heads of the step's DSA layers: ("", the package of the
    kernel its dispatcher serves every one of them with), or (why the step's DSA layers keep vLLM's own head,
    ""). Asked inside the step, on vLLM's own operands of each layer (``_dsa_step``: its KV cache and slot
    mapping; the stream, the pending output and the bank stand in at their shapes).

    The op runs before vLLM's forward of the layer, which then has to take its tensors in place of its own four
    launches: through the DSA prologue route's hand-over (``dsa_prologue.hand_over``), so the step must be one
    that route answers but for its own op's verdict (``dsa_prologue.handed_reason``: vLLM's prologue path takes
    it, and kimi_k3_fp4_indexer_decode_prep serves the index's preparation). A head that cannot run costs the
    step nothing but the launches it would have saved: the layer kernels' own verdict is ``step_verdict``'s."""
    hidden = model.config.hidden_size
    blocks = -(-model.end_layer // model.config.attn_res_block_size)
    prefix, delta = (torch.empty((rows, hidden), dtype=dtype, device=device) for _ in range(2))
    bank = torch.empty((rows, blocks, hidden), dtype=dtype, device=device)
    packages, memo = set(), {}
    for i in range(1, model.end_layer):
        if i in plan.kda | plan.own_kda:
            continue
        layer = model.layers[i]
        wrapper = getattr(layer.self_attn, "mla_attn", None)
        step = _dsa_step(wrapper, plan, rows)
        if isinstance(step, str):
            return f"layer {i}: {step}", ""
        call = _dsa_call(layer, plan, step, prefix, delta, bank, memo)
        served = kimi_k3_dsa_pre.serving(**call)
        if isinstance(served, FallbackReason):
            return _would_not_serve(kimi_k3_dsa_pre, KIMI_K3_DSA_PRE, i, call, served), ""
        reason = dsa_prologue.handed_reason(wrapper, rows, *step)
        if reason is not None:
            return (
                f"layer {i}: its prologue is not one the DSA prologue route answers ({reason.value}; that route "
                "says why)",
                "",
            )
        packages.add(served.misc["module_name"].rpartition(".")[0])
    if len(packages) != 1:
        return f"its DSA layers' heads are served by {len(packages)} kernels", ""
    return "", packages.pop()


def _fact_holds(fact, call: dict) -> bool:
    """Whether ``call`` shows the layout fact ``fact``, read as the dispatch key reads it."""
    if fact.location == "arg":
        return call.get(fact.name) == fact.expected_value
    tensor, _, attribute = fact.name.partition(".")
    return getattr(call.get(tensor), attribute, False) == fact.expected_value


def declined_rule(contract, call: dict) -> str:
    """Which rule of AKLR's dispatch key a call of ``contract`` breaks, of its rules about a tensor by itself or two
    tensors together: the layout variant its facts name, a tensor's dtype, its first byte on the key's alignment,
    its strides in the variant's layout, and a tensor the op writes (a mutable input, an output the caller passes)
    sharing its bytes' range [first byte, first byte + nbytes) with another tensor: two views of one buffer do,
    even where their strides keep their elements apart. A call that breaks none of these is out of the contract by
    its shapes, attrs, scalars or constraints."""
    variants = [
        v
        for v in contract.layout_variants.by_name.values()
        if all(_fact_holds(f, call) for f in v.detect_facts)
    ]
    if len(variants) != 1:
        return f"its layout facts name {len(variants)} of the contract's layout variants"
    tensors = {n: t for n in contract.tensors() if hasattr(t := call.get(n), "data_ptr")}
    for name, tensor in tensors.items():
        allowed = {t for d in contract.dtypes_of(name) for t in torch_dtypes(d)}
        if tensor.dtype not in allowed:
            return f"{name} is {str(tensor.dtype).removeprefix('torch.')}"
        if tensor.data_ptr() % _ALIGN:
            return f"{name}'s first byte is {tensor.data_ptr() % _ALIGN} past a multiple of {_ALIGN}"
        shape, stride, kind = tuple(tensor.shape), tuple(tensor.stride()), variants[0].layout_of(name).kind
        if kind == "strided_rows":
            is_stored = len(shape) == 3 and stride[1:] == (shape[2], 1) and stride[0] >= shape[1] * shape[2]
        else:
            is_stored = tensor.is_contiguous()
        if not is_stored:
            return f"{name}'s strides {stride} at shape {shape} are not {kind}'s"
    for name in (*contract.mutable_inputs, *contract.outputs):
        if name not in tensors:
            continue
        first, size = tensors[name].data_ptr(), tensors[name].nbytes
        for other, tensor in tensors.items():
            if (
                other != name
                and first < tensor.data_ptr() + tensor.nbytes
                and tensor.data_ptr() < first + size
            ):
                return (
                    f"{name}, which the op writes, shares its bytes' range with {other}: {size} bytes from its "
                    f"first, {other}'s {tensor.nbytes} from {tensor.data_ptr() - first} bytes on"
                )
    return "its shapes, attrs, scalars or constraints: no dtype, alignment, stride or shared-range rule"


def _layout(call: dict) -> str:
    """``call`` as the dispatch key reads it: each tensor's shape, strides, dtype and how far its first byte is past
    a multiple of the key's alignment, each other operand's value."""
    operands = []
    for name, value in call.items():
        if hasattr(value, "data_ptr"):
            dtype = str(value.dtype).removeprefix("torch.")
            shuffled = " shuffled" if getattr(value, "is_shuffled", False) else ""
            operands.append(
                f"{name} {tuple(value.shape)}/{tuple(value.stride())} {dtype} +{value.data_ptr() % _ALIGN}{shuffled}"
            )
        else:
            operands.append(f"{name}={value!r}")
    return ", ".join(operands)


def _would_not_serve(op, contract, i: int, call: dict, reason: FallbackReason) -> str:
    """The fallback line of ``op`` declining layer ``i``'s ``call``: the dispatcher's reason, the rule of its key
    the call breaks where it is out of the contract, and the call's layout."""
    rule = f" ({declined_rule(contract, call)})" if reason is FallbackReason.OUT_OF_CONTRACT else ""
    return f"{op.__name__} would not serve layer {i}: {reason.value}{rule}: {_layout(call)}"


def step_verdict(
    model, plan: Plan, metadata_by_layer, rows: int, rank: int, device, dtype, kda_pre: bool = True
):
    """This rank's verdict on the step's calls: (the reason against any layer's call, None where the dispatcher
    serves them all; the fallback line of the declined call, else ""; the packages of the kernels it serves them
    with). The calls are the step's own but for the tensors the loop makes (the stream, the bank, the launches'
    outputs), which stand in at their shapes: the dispatcher reads no value. Without ``kda_pre`` (a step whose
    KDA layers run vLLM's own attention) the calls are kimi_k3_layer_post's alone: no call of a KDA op
    (kimi_k3_kda_pre, kimi_k3_kda_pre_fp8 on an fp8 in-projection: ``_kda_op``) is asked about, and the layers'
    states are vLLM's to read. So at any step for a KDA layer whose attention is vLLM's own at every step
    (``Plan.own_kda``).

    vLLM binds a KDA layer its two states as views of one pool, a slot's convolution state right before its
    recurrent states, and AKLR's dispatch key declines a call whose written tensor shares its bytes' range with
    another tensor, whatever their strides: kimi_k3_kda_pre takes the pool's rows as one tensor
    (``pooled_states``). Where a layer's two states are not such rows the step is vLLM's."""
    hidden = model.config.hidden_size
    blocks = -(-model.end_layer // model.config.attn_res_block_size)
    prefix, delta, out = (torch.empty((rows, hidden), dtype=dtype, device=device) for _ in range(3))
    bank = torch.empty((rows, blocks, hidden), dtype=dtype, device=device)
    packages, memo = set(), {}
    for i in range(1, model.end_layer):
        layer = model.layers[i]
        core = torch.empty((rows, layer.self_attn.o_proj.weight.shape[1]), dtype=dtype, device=device)
        call = _post_call(model, i, plan, rank, core, prefix, bank, out)
        asked = [(kimi_k3_layer_post, KIMI_K3_LAYER_POST, call, kimi_k3_layer_post.serving(**call))]
        if i in plan.kda and kda_pre:
            metadata = metadata_by_layer.get(layer.self_attn.prefix)
            if metadata is None or step_reason(metadata, rows) is not None:
                return FallbackReason.OUT_OF_CONTRACT, f"layer {i}: no metadata of the step", ()
            pooled = pooled_states(*layer.self_attn.kv_cache)
            if isinstance(pooled, str):
                op = _kda_op(in_projection(layer.self_attn))[0]
                return (
                    FallbackReason.OUT_OF_CONTRACT,
                    f"{op.__name__} would not serve layer {i}: its two states are not the rows of one pool: "
                    f"{pooled}",
                    (),
                )
            call = _kda_call(layer, plan, metadata, prefix, delta, bank, core, memo)
            op, contract = _kda_op(call)
            asked.append((op, contract, call, op.serving(**call)))
        for op, contract, call, served in asked:
            if isinstance(served, FallbackReason):
                return served, _would_not_serve(op, contract, i, call, served), ()
            # the kernel's module (aklr's Python builders' metadata): its package holds the kernel's other sources
            packages.add(served.misc["module_name"].rpartition(".")[0])
    return None, "", tuple(sorted(packages))


def _agreed(
    model,
    plan: Plan,
    metadata_by_layer,
    rows: int,
    device,
    dtype,
    capturing: bool,
    kda_pre: bool = True,
    dsa_pre: bool = False,
) -> _Verdict:
    """The ranks' verdict on the step: agreed when the step's kind is new (the model's first of its rows, of its
    KDA layers' attention and of its DSA layers' heads, the first inside a graph capture, the first on a newly
    bound state cache: every rank's at the same point), and kept for its later steps but where a graph capture
    found a Point unwarmed (it warms at its first eager call).

    With ``dsa_pre`` the ranks also agree on kimi_k3_dsa_pre at the DSA layers' heads (``dsa_head_verdict``): it
    runs where every rank's dispatcher serves every head with one kernel, whose state was set up outside a
    capture; else every rank keeps vLLM's own heads in the step, said once with the first rank's reason. The
    launch is each rank's own, but its builds are compiled by the ranks together, and vLLM's forward behind it
    has to take the same path on every rank."""
    from vllm.distributed import get_tp_group

    bound = _first_kda(model, plan).kv_cache[1]
    key = (id(model), rows, kda_pre, dsa_pre, capturing)
    kept = _VERDICTS.get(key)
    if kept is not None and kept[0]() is bound:
        return kept[1]
    tp = get_tp_group()
    local = step_verdict(model, plan, metadata_by_layer, rows, tp.rank_in_group, device, dtype, kda_pre)
    head = ("", "")
    if dsa_pre and local[0] is None:
        head = dsa_head_verdict(model, plan, rows, device, dtype)
        if head[1] and capturing and (device, head[1]) not in _GROUPS:
            head = (
                "kimi_k3_dsa_pre is first reached inside a graph capture: its state is set up outside one",
                "",
            )
    locals_ = [(local, head)]
    if tp.cpu_group is not None:
        locals_ = [None] * dist.get_world_size(tp.cpu_group)
        dist.all_gather_object(locals_, (local, head), group=tp.cpu_group)
    declined = next(((reason, why) for (reason, why, _), _ in locals_ if reason is not None), None)
    if declined is not None:
        _once(declined[1])
        verdict = _Verdict(declined[0], ())
    elif len({packages for (_, _, packages), _ in locals_}) != 1:
        _once("the ranks' dispatchers serve the layers with different kernels")
        verdict = _Verdict(FallbackReason.OUT_OF_CONTRACT, ())
    else:
        heads = {package for _, (_, package) in locals_}
        is_head_served = dsa_pre and len(heads) == 1 and "" not in heads
        if dsa_pre and not is_head_served:
            why = next((why for _, (why, _) in locals_ if why), "the ranks serve them with different kernels")
            _once(
                f"a step of {rows} rows {'in a graph capture' if capturing else 'eagerly'}, its four launches a "
                f"layer where kimi_k3_dsa_pre was to run ({_DSA_MAX_ROWS}): {why}",
                _HEADS,
            )
        packages = tuple(sorted({*local[2], *heads})) if is_head_served else local[2]
        verdict = _Verdict(None, packages, is_head_served)
    if verdict.reason is not FallbackReason.NOT_WARMED:
        _VERDICTS[key] = (weakref.ref(bound), verdict)
    return verdict


def _set_up(device: torch.device, packages: tuple[str, ...]) -> bool:
    """The group state on ``device`` of the kernels in ``packages``, set up through each kernel's runtime over
    vLLM's TP group by the first step that gets here (every rank's, outside a capture); False where the ranks
    agreed one cannot be."""
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    for package in packages:
        if (device, package) not in _GROUPS:
            runtime = importlib.import_module(f"{package}.runtime")
            _GROUPS[(device, package)] = runtime.setup(tp.cpu_group, tp.rank_in_group, tp.world_size, device)
    return all(_GROUPS[(device, package)] is not None for package in packages)


def _watch(device: torch.device, packages: tuple[str, ...]) -> None:
    """Watch the fail-stop of the kernels in ``packages`` after every step from now on: called by every rank at
    the step that first launches them, so that a process whose route launches no kernel has no watch among the
    plugin's."""
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    for package in packages:
        if (device, package) not in _WATCHED:
            _WATCHED.add((device, package))
            failstop.watch(_GROUPS[(device, package)], tp.cpu_group, tp.rank_in_group, tp.world_size)


@contextlib.contextmanager
def _step(device: torch.device, packages: tuple[str, ...], launches: int):
    """One step of the layer kernels on this rank, ``launches`` launches of kimi_k3_layer_post: the kernels'
    groups that keep a step are told where it begins and ends (``LayerGroup.step_begin``, ``step_end`` of the
    kernel's runtime; a kernel of other sources that keeps none is left alone).

    The layer kernel tags what its launches hand on, across the ranks too, with its group's step epoch and the
    launch's slot in the step, and nothing is zeroed between steps: a word of an earlier step passes no wait
    only because its tag is another. Upstream's runner moves the epoch on once a forward, before the step's
    first launch, by a device operation, so that the graph that holds the step's launches holds the move and
    every replay is a new step; an AKLR op is called once a launch and cannot know where a step begins, so the
    route says so: here, before the first layer's launch, inside the capture where a graph is being captured.
    Every rank's route does at the same point, so the ranks' epochs and slots agree. Called on its own (a
    validation, the bench) the op moves its epoch on before every launch."""
    groups = [group for package in packages if hasattr(group := _GROUPS[(device, package)], "step_begin")]
    for group in groups:
        group.step_begin(launches)
    try:
        yield
    finally:
        for group in groups:
            group.step_end()


def _reduces(like: torch.Tensor) -> bool:
    """Whether vLLM's TP all-reduce reduces a tensor like ``like`` on this pass: ones from rank 0 and zeros from
    the others come back as ones (every rank calls it at the same point). Inside a graph capture's window vLLM
    runs every graph size once eagerly before it captures it, and on that pass its custom all-reduce only stands
    in for the allocation: it returns zeros (aiter's) or unwritten memory (vLLM's own) without reducing. The
    all-reduce is the one vLLM reduces a layer's output with: the Kimi-K3.1 image's amd_kernels one, vLLM's op on
    vLLM 0.34.0, which has none."""
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce

    try:
        reduce = importlib.import_module("vllm.models.kimi_k3.amd.akr_attnres").reduce
    except ImportError:  # vLLM 0.34.0
        reduce = tensor_model_parallel_all_reduce
    probe = torch.ones_like(like) if get_tp_group().rank_in_group == 0 else torch.zeros_like(like)
    return bool((reduce(probe) == 1).all())


def _reduced(layer, output: torch.Tensor) -> torch.Tensor:
    """A layer's MoE output reduced over the TP group: vLLM's own, or where the layer leaves a TP partial for the
    next layer's fused all-reduce (the Kimi-K3.1 image's amd_kernels route, ``_akr_mlp_deferred``) its
    all-reduce by amd_kernels' op. vLLM 0.34.0's layers leave none."""
    if not getattr(layer, "_akr_mlp_deferred", False):
        return output
    from vllm.models.kimi_k3.amd import akr_attnres

    return akr_attnres.reduce(output)


def _served(op, contract, i: int, call: dict) -> torch.Tensor:
    """``op``'s output on layer ``i``'s call, which every rank's dispatcher agreed to serve: this rank declining it
    now would leave the others waiting in the kernel, and the step's earlier launches have written their states,
    so it raises, with the fallback line of the call (``_would_not_serve``)."""
    out = op(**call)
    if isinstance(out, FallbackReason):
        raise RuntimeError(
            "aklr layer kernels: this rank's dispatcher declines a call every TP rank's agreed to serve, in a step "
            "whose other launches have run (AKLR_DISABLE=kimi_k3_layer_post@1.0 runs vLLM's layers): "
            f"{_would_not_serve(op, contract, i, call, out)}"
        )
    return out


class _Gap(NamedTuple):
    """How far a tensor of the kernels' is from vLLM's own: its SQNR in dB (inf: equal; -inf: vLLM's is all zeros
    and the kernels' is not; nan: either holds a value that is not finite), the row furthest off with its SQNR,
    the two norms, and of the rows other than that one their SQNR together and the furthest off's."""

    db: float
    row: int
    row_db: float
    ours: float
    theirs: float
    others_db: float = math.inf
    others_row_db: float = math.inf
    # (the worst row's elements that differ, the row's elements), where they are counted
    apart: tuple[int, int] | None = None

    def text(self, bound: float | None = None, row_bound: float | None = None) -> str:
        """The figure against ``bound``, with the worst row (against ``row_bound``) and the norms where the two
        differ."""
        of = "" if bound is None else f" of {bound:.0f}"
        of_row = "" if row_bound is None else f" of {row_bound:.0f}"
        if self.db == math.inf:
            return "equal"
        if math.isnan(self.db):
            return f"not finite (row {self.row}; norm {self.ours:.4g}, vLLM's {self.theirs:.4g})"
        return (
            f"{self.db:.1f} dB{of} (worst row {self.row}: {self.row_db:.1f} dB{of_row}; norm {self.ours:.4g}, "
            f"vLLM's {self.theirs:.4g})"
        )


class _Tie(NamedTuple):
    """vLLM's router at the end of a row's choice: its 16th and 17th ranked experts and their scores; and what the
    launch chose in that row against it (``_picks``, "" where there was no launch to read), which follows
    whatever sentence of the line tells the row's tie."""

    experts: tuple[int, int]
    scores: tuple[float, float]
    picks: str = ""

    @property
    def is_near(self) -> bool:
        return self.scores[0] - self.scores[1] <= _TIE_SCORE

    def text(self) -> str:
        (a, b), (score_a, score_b) = self.experts, self.scores
        return (
            f"vLLM's {_TOPK}th and {_TOPK + 1}th scores {score_a:.6f} (expert {a}) and {score_b:.6f} (expert {b}) "
            f"are {score_a - score_b:.1e} apart"
        )


class _LayerCheck(NamedTuple):
    """The first step's check of one layer: each thing measured (of ``_MEASURED``), its bound in dB (None: it has
    none) and how far the kernels' is from vLLM's; where the MoE's output misses its bound, vLLM's router's
    choice for its worst row; whether vLLM's MoE ran on the rows vLLM's op makes of the kernels' stream, the
    launch's own not read; and the bound on each row of what has one (``_ROW_BOUNDED``)."""

    layer: int
    gaps: tuple[tuple[str, float | None, _Gap], ...]
    tie: _Tie | None = None
    on_ops_rows: bool = False
    row_db: float = _ROW_DB


def _row_bound(check: _LayerCheck, what: str) -> float | None:
    """The bound ``check`` holds each row of ``what`` to, None where it has none of its own."""
    return check.row_db if what in _ROW_BOUNDED else None


def moe_bounds(plan: Plan, rows: int) -> tuple[float, float]:
    """The bounds the MoE's output of ``rows`` rows is held to against vLLM's MoE on the kernels' own input, on all
    rows together and on each row, for the model of ``plan``: Kimi-K3's (MLA) at 10 rows and more lower than
    Kimi-K3.1's (``_MLA_SAME_DB``), at fewer rows the same."""
    return (_MLA_SAME_DB, _MLA_ROW_DB) if plan.other == "MLA" and rows >= _MLA_ROWS else (_SAME_DB, _ROW_DB)


def _sqnr_db(signal: float, error: float) -> float:
    if not (math.isfinite(signal) and math.isfinite(error)):
        return math.nan
    if error == 0.0:
        return math.inf
    return 10.0 * math.log10(signal / error) if signal > 0.0 else -math.inf


def _least(db: float) -> float:
    """``db`` as a sort key: a figure that is not finite is under every other."""
    return -math.inf if math.isnan(db) else db


def _gap(ours: torch.Tensor, theirs: torch.Tensor, is_counted: bool = False, unique: int = 0) -> _Gap:
    """The kernels' ``ours`` against vLLM's ``theirs`` (rows first), from each row's sums of squares; with
    ``is_counted`` the worst row's elements that differ too. ``unique``: the rows are their first ``unique`` rows
    over and over, and a row's copies are that row: the other rows' figures leave out every copy of the worst."""
    a, b = ours.float().flatten(1), theirs.float().flatten(1)
    errors, signals, own = (
        torch.stack([(a - b).square().sum(1), b.square().sum(1), a.square().sum(1)]).double().tolist()
    )
    rows = [_sqnr_db(signal, error) for signal, error in zip(signals, errors)]
    worst, *others = sorted(range(len(rows)), key=lambda row: _least(rows[row]))
    if unique:
        others = [row for row in others if (row - worst) % unique]
    return _Gap(
        _sqnr_db(sum(signals), sum(errors)),
        worst,
        rows[worst],
        math.sqrt(sum(own)),
        math.sqrt(sum(signals)),
        _sqnr_db(sum(signals[row] for row in others), sum(errors[row] for row in others)),
        rows[others[0]] if others else math.inf,
        (int((a[worst] != b[worst]).sum()), a.shape[1]) if is_counted else None,
    )


def _router_end(router, row: int, routes=None) -> _Tie:
    """vLLM's router's choice for ``row`` from ``router``, the gate's input, weight and bias: the experts ranked
    ``_TOPK``th and next by sigmoid(x . w) + bias, the score vLLM's top-k ranks, here in exact float64 sums on
    the host (the check's step is no place for a device allocation of the weight's size). It is vLLM's rule,
    not what vLLM's kernels picked. ``routes``: what the launch chose (``_launch_route``), held against it."""
    x, weight, bias = router
    sigmoids = torch.sigmoid(weight.cpu().double() @ x[row].cpu().double())
    scores = sigmoids + bias.cpu().double()
    top = torch.topk(scores, _TOPK + 1)
    experts, values = top.indices.tolist(), top.values.tolist()
    picks = "" if routes is None else _picks(routes, row, experts[:_TOPK], sigmoids, scores)
    return _Tie((experts[_TOPK - 1], experts[_TOPK]), (values[_TOPK - 1], values[_TOPK]), picks)


def _picks(routes, row: int, ruled: list[int], sigmoids: torch.Tensor, scores: torch.Tensor) -> str:
    """The launch's experts for ``row`` (``routes``: every row's ``_TOPK`` experts and their weights, or () where
    they were not read) against ``ruled``, vLLM's rule's ``_TOPK``: whether they are the same experts, and how
    far the launch's weights are from the rule's; else the experts of the rule the launch left out, each with
    its score, and the ones it took instead, each with its score by the rule and the score the launch's own
    weight for it stands for. A launch's weight is its sigmoid over the sum of its ``_TOPK`` sigmoids: the
    experts both chose give that sum (the median of theirs), hence the launch's sigmoid, and its score with the
    bias."""
    if not routes:
        return "; the launch's choice of experts there was not read"
    ids, weights = (tensor[row].cpu() for tensor in routes)
    chosen = ids.tolist()
    own = dict(zip(chosen, weights.double().tolist()))
    shared = [expert for expert in ruled if expert in own]
    twice = "" if len(own) == _TOPK else f" (its {_TOPK} picks are {len(own)} experts)"
    if len(shared) == _TOPK:
        total = float(sigmoids[ruled].sum())
        off = max(abs(own[expert] - float(sigmoids[expert]) / total) for expert in ruled)
        return f"; the launch chose the same {_TOPK} experts there, its weights within {off:.1e} of vLLM's rule's"
    sums = sorted(float(sigmoids[expert]) / own[expert] for expert in shared if own[expert] > 0.0)
    total = sums[len(sums) // 2] if sums else math.nan
    left = ", ".join(f"{expert} ({float(scores[expert]):.6f})" for expert in ruled if expert not in own)
    took = ", ".join(
        f"{expert} ({float(scores[expert]):.6f} by vLLM's rule, "
        f"{own[expert] * total + float(scores[expert] - sigmoids[expert]):.6f} by the launch's own weight for it)"
        for expert in own
        if expert not in ruled
    )
    plural = "" if len(shared) == _TOPK - 1 else "s"
    return (
        f"; the launch chose {len(shared)} of vLLM's {_TOPK} experts there{twice}: not expert{plural} {left} but "
        f"expert{plural} {took}"
    )


@contextlib.contextmanager
def _no_row_padding():
    """vLLM's forward context with no row marked as padding while the block runs. vLLM marks every row of a graph
    capture's dummy batch, and its stock MoE routers give a marked row no expert (``VLLM_MOE_SKIP_PADDING``, the
    default): the layer's output is then without the routed experts, which the kernel computes for every row."""
    from vllm.forward_context import get_forward_context

    context = get_forward_context()
    marked = getattr(context, "is_padding", None)
    if marked is None:
        yield
        return
    context.is_padding = None
    try:
        yield
    finally:
        context.is_padding = marked


def _slot_states(layer, slots: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """A KDA layer's two states (``_KDA_STATES``) at ``slots``, copies."""
    return tuple(state.index_select(0, slots) for state in layer.self_attn.kv_cache)


def layer_check(
    layer: int,
    ours,
    theirs,
    is_kda: bool = False,
    reads_draft: bool = False,
    states=(),
    router=None,
    same_input=None,
    gate_inputs=None,
    is_on_ops_rows: bool | None = None,
    routes=None,
    same_db: float | None = None,
    row_db: float | None = None,
    unique: int = 0,
) -> _LayerCheck:
    """The first step's check of layer ``layer``: the kernels' (the stream, the bank's written blocks, the MoE's
    output) against vLLM's own on the same inputs; their sum against vLLM's where the draft reads this layer's
    hidden states (``reads_draft``, no bound); and a KDA layer's ``states`` at the step's slots, (the kernels',
    vLLM's) of each of ``_KDA_STATES``. The stream after a layer carries the layer's attention output: where that
    is kimi_k3_kda_pre's (``is_kda``) the stream is held to the attention's bound.

    ``same_input``: vLLM's MoE output on the kernels' own gate input. The kernels' MoE output is then held to it
    (``same_db`` on all rows together, ``row_db`` on each: ``moe_bounds`` of the model's plan at the rows,
    Kimi-K3.1's ``_SAME_DB`` and ``_ROW_DB`` where None), and to vLLM's own step's by a floor alone
    (``_FLOOR_DB``). ``gate_inputs``: (the rows vLLM's attention-residual op makes of the kernels' stream and
    bank, the rows read as the launch's own); how far the op's are from them is measured, without a bound.
    None: the launch's rows were not read. ``is_on_ops_rows``: vLLM's MoE ran on the op's rows (None: it did
    where the launch's were not read). ``router``: the gate's input the MoE's bound is taken on (the kernels' own
    with ``same_input``, else vLLM's own), the gate's weight and its bias, read where a row of that output is
    under the bound (``_router_end``). ``routes``: every row's experts and weights as the launch chose them
    (``_launch_route``; () where they were not read, None where there is no launch): the worst row's are then
    held against vLLM's rule's (``_picks``). ``unique``: the rows are their first ``unique`` rows over and over (a
    step of the checked step's rows, ``_repeated_layer``), and the MoE's output holds a row's copies as that row."""
    same_db = _SAME_DB if same_db is None else same_db
    row_db = _ROW_DB if row_db is None else row_db
    bounds = (
        _ATTN_DB if is_kda else _PREFIX_DB,
        _PREFIX_DB,
        _OUT_DB if same_input is None else _FLOOR_DB,
    )
    gaps = [
        (what, bound, _gap(a, b, unique=unique if what == _OUT else 0))
        for what, bound, a, b in zip((_STREAM, _BANK, _OUT), bounds, ours, theirs, strict=True)
    ]
    if same_input is not None:
        gaps.insert(2, (_OUT_SAME, same_db, _gap(ours[2], same_input, unique=unique)))
    _, bound, held = gaps[2]
    tie = None if router is None or held.row_db >= bound else _router_end(router, held.row, routes)
    if gate_inputs is not None:
        gaps.append((_GATE, None, _gap(*gate_inputs, is_counted=True)))
    if reads_draft:
        gaps.append((_DRAFT, None, _gap(ours[0] + ours[2], theirs[0] + theirs[2])))
    gaps += [(what, _STATE_DB, _gap(a, b)) for what, (a, b) in zip(_KDA_STATES, states)]
    if is_on_ops_rows is None:
        is_on_ops_rows = same_input is not None and gate_inputs is None
    return _LayerCheck(layer, tuple(gaps), tie, is_on_ops_rows, row_db)


def _missed(check: _LayerCheck) -> list[str]:
    """What of ``check`` is under its bound, on all rows together or (``_row_bound``) on a row."""
    return [
        what
        for what, bound, gap in check.gaps
        if bound is not None and not (gap.db >= bound and gap.row_db >= _least_bound(check, what))
    ]


def _least_bound(check: _LayerCheck, what: str) -> float:
    """``_row_bound``, every figure within it where there is none."""
    row_bound = _row_bound(check, what)
    return -math.inf if row_bound is None else row_bound


def _held(check: _LayerCheck) -> tuple[str, float, _Gap]:
    """The MoE's output as ``check`` holds it to its bound: against vLLM's MoE on the kernels' own input where
    that was run, else against vLLM's own step's."""
    by_name = {what: (what, bound, gap) for what, bound, gap in check.gaps}
    return by_name.get(_OUT_SAME, by_name[_OUT])


def _tie_row(check: _LayerCheck) -> str | None:
    """None where the MoE output of ``check``, alone under its bound, is so by a row at a routing near-tie that
    may be excused (``_TIE_SCORE``); else what stands against it."""
    what, bound, out = _held(check)
    row_bound = _least_bound(check, what)
    if check.tie is None:
        return ""
    picks = check.tie.picks
    if not check.tie.is_near:
        return f"no routing near-tie: {check.tie.text()}, not within {_TIE_SCORE:.1e}{picks}"
    if not out.row_db > 0.0:
        how = "not finite" if math.isnan(out.row_db) else "off by as much as the row itself"
        return f"at a routing near-tie ({check.tie.text()}) but {how}{picks}"
    if not out.others_db >= bound:
        others = "not finite" if math.isnan(out.others_db) else f"{out.others_db:.1f} dB of {bound:.0f}"
        return f"at a routing near-tie ({check.tie.text()}), the other rows {others}{picks}"
    if not out.others_row_db >= row_bound:
        return (
            f"at a routing near-tie ({check.tie.text()}), the next row {_figure(out.others_row_db)} of "
            f"{row_bound:.0f}{picks}"
        )
    return None


def _figure(db: float) -> str:
    return "equal" if db == math.inf else "not finite" if math.isnan(db) else f"{db:.1f} dB"


def check_verdict(checks: list[_LayerCheck], plan: Plan) -> tuple[bool, str]:
    """(whether the kernels pass the first step's check, what it measured): how many layers have something under
    its bound of vLLM's own, the first of them with every bounded figure, and the lowest figure over the layers of
    each thing measured, with its worst row; the MoE's output with both of its figures at that layer, against
    vLLM's MoE on the kernels' own input (and the least row of all layers, which has a bound of its own) and
    against vLLM's own step. Passed: no layer apart, a value that is not finite being apart.

    A layer whose MoE output alone misses the bound it is held to by a row at a routing near-tie is not apart
    (``_TIE_SCORE``: the worst row, off by less than itself, the other rows within the bounds,
    ``_TIE_LAYERS`` layers a step): each is named with its row, vLLM's two scores and their gap. The excuse is
    that figure's alone: a layer under its floor against vLLM's own step is apart, near-tie or not. Every layer
    is measured on vLLM's own inputs, so the expert such a row takes otherwise reaches no later layer's figures."""
    others = {_OUT_SAME: (_OUT, "against vLLM's own step"), _OUT: (_OUT_SAME, "on the kernels' own input")}

    def lowest(what: str) -> str | None:
        gaps = [(c, bound, gap) for c in checks for name, bound, gap in c.gaps if name == what]
        if not gaps:
            return None
        c, bound, gap = min(gaps, key=lambda at: _least(at[2].db))
        if gap.db == math.inf:
            return f"{what} equal"
        if math.isnan(gap.db):
            return f"{what} not finite (layer {c.layer})"
        of = "" if bound is None else f" of {bound:.0f}"
        where = f" of {c.row_db:.0f}" if what in _ROW_BOUNDED else ""
        where += f", where {c.tie.text()}{c.tie.picks}" if c.tie is not None and what == _held(c)[0] else ""
        if what in others:
            other = next((g for name, _, g in c.gaps if name == others[what][0]), None)
            where += "" if other is None else f"; {others[what][1]} {_figure(other.db)}"
        if gap.apart is not None:
            where += f", {gap.apart[0]} of its {gap.apart[1]} elements apart"
        if what in _ROW_BOUNDED:
            # the row a bound of its own holds may be another layer's than the least figure's
            at, _, least = min(gaps, key=lambda at: _least(at[2].row_db))
            if at is not c:
                where += f"; the layers' least row {_figure(least.row_db)}, layer {at.layer} row {least.row}"
        return (
            f"{what} {gap.db:.1f} dB{of} (layer {c.layer}, worst row {gap.row}: {gap.row_db:.1f} dB{where})"
        )

    missed = [c for c in checks if _missed(c)]
    tied = [c for c in missed if _missed(c) == [_held(c)[0]] and _tie_row(c) is None]
    excused = tied if len(tied) <= _TIE_LAYERS else []
    apart = [c for c in missed if c not in excused]
    text = f"every one of {len(checks)} layers within its bounds of vLLM's own on the same inputs"
    if excused and not apart:
        text += f", {len(excused)} of them with a row at a routing near-tie excused"
    if apart:
        first = apart[0]
        all_kda = plan.kda | plan.own_kda
        kda = sum(c.layer in all_kda for c in apart)
        text = (
            f"{len(apart)} of {len(checks)} layers ({kda} KDA, {len(apart) - kda} {plan.other}) apart from vLLM's "
            f"own on the same inputs, the first layer {first.layer} "
            f"({'KDA' if first.layer in all_kda else plan.other}): "
            + ", ".join(
                f"{what} {gap.text(bound, _row_bound(first, what))}"
                for what, bound, gap in first.gaps
                if bound is not None
            )
        )
        if first in tied:
            text += (
                f", its worst row at a routing near-tie ({first.tie.text()}), as {len(tied)} layers' are, more "
                f"than the {_TIE_LAYERS} a step may hold{first.tie.picks}"
            )
        elif _held(first)[0] in _missed(first):
            against = _tie_row(first)
            if against is None:
                against = f"at a routing near-tie ({first.tie.text()}), which excuses no other figure{first.tie.picks}"
            text += f", its worst row {against}" if against else ""
    text += f"; the least over the layers: {', '.join(filter(None, map(lowest, _MEASURED)))}"
    for c in excused:
        out = _held(c)[2]
        text += (
            f"; excused: layer {c.layer} row {out.row}, a routing near-tie: {c.tie.text()}, within "
            f"{_TIE_SCORE:.1e}{c.tie.picks}; the row {out.row_db:.1f} dB, the other rows {_figure(out.others_db)}"
        )
    on_ops_rows = sum(c.on_ops_rows for c in checks)
    if on_ops_rows:
        text += (
            f"; the launch's own MoE input was not read, or is not within {_ROWS_DB:.0f} dB of vLLM's op's rows, "
            f"at {on_ops_rows} of {len(checks)} layers: vLLM's MoE ran on the rows vLLM's op makes of the kernels' "
            "stream there"
        )
    return not apart, text


def aiter_moe_choice(moe, rows: int) -> str:
    """What aiter has for vLLM's MoE (``moe``, a layer's MoE module) at ``rows`` tokens, the check's reference:
    the block_m and the two stage kernels of aiter's tuned row, as the check's line says them ("" where there is
    none to read). aiter's fused MoE keys its tuned table on the tokens rounded up (its ``get_padded_M``), the
    experts' latent and intermediate widths, the local experts and the top-k (then the activation, the dtypes and
    the quantization); this reads the tables it has loaded, on the host, and imports or launches nothing. Every
    such row of the shape is said, with its activation dtype where they differ. Best effort: anything not as read
    here says nothing."""
    try:
        fused = sys.modules.get("aiter.fused_moe")
        if fused is None or moe is None:
            return ""
        config = moe.experts.moe_config
        bucket = int(fused.get_padded_M(rows))
        shape = (
            bucket,
            int(config.hidden_dim),
            int(config.intermediate_size_per_partition),
            int(config.num_local_experts),
            int(config.experts_per_token),
        )
        try:
            units = int(fused.get_cu_num())
        except Exception:
            units = None
        tables = [fused.cfg_2stages, *getattr(fused, "cfg_2stages_by_file", {}).values()]
        found: dict[tuple[int, str, str], str] = {}
        # aiter's lookup: a row of its activation first, else one that disables the activation
        for part in (0, 1):
            for table in tables:
                for key, row in (table[part] if table else {}).items():
                    if tuple(key[2:7]) == shape and (units is None or key[1] == units):
                        choice = (int(row["block_m"]), str(row["kernelName1"]), str(row["kernelName2"]))
                        found.setdefault(choice, str(key[9]))
            if found:
                break
        text = " or ".join(
            f"block_m {block_m}, stage 1 {first}, stage 2 {second}"
            + (f" ({dtype} in)" if len(found) > 1 else "")
            for (block_m, first, second), dtype in found.items()
        )
    except Exception:
        return ""
    return f"; aiter's tuned row for vLLM's MoE at {rows} rows ({bucket} tokens): {text}" if found else ""


def _all_ranks(ok: bool, cpu_group) -> bool:
    """Whether every rank of ``cpu_group`` (None: this rank alone) passed ``ok``; every rank calls it at the same
    point."""
    if cpu_group is None:
        return ok
    flags = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(flags, ok, group=cpu_group)
    return all(flags)


class _HandsBack(torch.nn.Module):
    """A module that hands its input back as a linear layer's result: where o_proj is while vLLM's KDA attention
    runs up to it (``_to_o_proj``)."""

    def forward(self, x):
        return (x,)


_HANDS_BACK = _HandsBack()


def _to_o_proj(attn, positions, mixed) -> torch.Tensor:
    """vLLM's attention of a layer kimi_k3_kda_pre does not run in this step, from the layer's mixed rows to
    o_proj's input on this rank. An MLA or DSA layer's wrapper has the switch for it (``skip_o_proj``, what
    vLLM's own layer kernels use). vLLM's KDA attention has none, and its forward ends in
    ``self.o_proj(core)[0]``: it runs as it is, with ``_HANDS_BACK`` where its o_proj is for the length of the
    call, so every op vLLM runs there (the in-projection, the convolution and the recurrence on the layer's
    states, the gated norm) is vLLM's own, AKLR's routes inside them as in any step."""
    if hasattr(attn, "mla_attn"):
        return attn.mla_attn.forward(positions, mixed, skip_o_proj=True)
    o_proj = attn.o_proj
    attn.o_proj = _HANDS_BACK
    try:
        return attn(hidden_states=mixed, positions=positions)
    finally:
        attn.o_proj = o_proj


class _HandsOver(torch.nn.Module):
    """A module that hands back, as a linear layer's result, a tensor made before it is called, whatever its
    input: where a DSA layer's fused_qkv_a_proj and g_proj are while vLLM's forward of the layer runs behind
    kimi_k3_dsa_pre (``dsa_head``), and its indexer's wq_index where kimi_k3_dsa_mid ran the layer's index."""

    def __init__(self, result):
        super().__init__()
        self.result = (result,)

    def forward(self, x):
        return self.result


def dsa_head(layer, plan: Plan, i: int, positions, prefix, bank, delta, memo: dict):
    """DSA layer ``i``'s attention side with kimi_k3_dsa_pre at its head, from the stream, the bank (both written
    in place) and the layer before's reduced output: o_proj's input on this rank. Or None, nothing run or
    written, where vLLM's forward of the layer would not take the hand-over after all (``_dsa_step``,
    ``dsa_prologue.handed_reason``; said once): the caller then runs the layer's attention side as before.

    The op is vLLM's first four launches of the layer in one: the attention-residual read (the pending output
    folded into the stream, the layer's input x), fused_qkv_a_proj(x), the prologue (the q and kv norms, the KV
    records, the index key's LayerNorm) and g_proj(x). vLLM's own forward of the layer (``_ms_fork`` to
    ``_ms_join``, ``models/kimi_k3/amd/dsa.py``) then runs what is left (the query gather, the index's query
    projection and preparation, the scores and their merge, the sparse attention, the combine) and must not
    compute those four again:

    - its prologue is handed over to the DSA prologue route (``dsa_prologue.hand_over``): the fork is answered
      yes, ``_ms_prologue`` gets the op's q_c and kv_c with no launch, marks the KV insert done and records the
      event its auxiliary stream waits for, and that stream's index preparation takes the op's index key and
      head weights;
    - for the length of the call fused_qkv_a_proj and g_proj hand back tensors made before it
      (``_HandsOver``): the first a row of the projection's shape that is never written, of which vLLM's forward
      reads nothing in a decode step (the handed prologue stands for its q, kv and index columns; its k_pe
      columns go to the KV insert the prologue did), the second the op's gate, whose sigmoid vLLM's combine takes;
    - the layer's input is likewise a tensor of the stream's shape that nothing reads: x went into the two
      projections inside the launch.

    With the head's tensors in hand before vLLM's forward starts, the layer's query gather, index query
    projection and indexer are asked of ``kimi_k3_dsa_mid`` (``dsa_mid.api.hand_over``): where that op takes the
    step (inside a graph capture) it is launched right behind the head's, on this stream, and vLLM's forward is
    handed its results at the calls it would have launched (the query gather, the index's preparation and the
    indexer, through their routes); its indexer's wq_index, for the length of the call, hands back the tensor
    that op gave, which nothing reads. A forward that left those results untaken stops the step as one that left
    the prologue untaken.

    The ranks agreed that the op serves the call (``_agreed``), so a dispatcher that declines it now raises
    (``_served``). And once the op has run, the stream holds the pending output and the records are stored: a
    forward of vLLM's that did not take the hand-over ran its own launches on the tensors nothing wrote, so the
    step stops there (``AKLR_DISABLE=kimi_k3_dsa_pre@1.0`` keeps vLLM's own heads)."""
    wrapper = layer.self_attn.mla_attn
    rows = prefix.size(0)
    step = _dsa_step(wrapper, plan, rows)
    if not isinstance(step, str):
        reason = dsa_prologue.handed_reason(wrapper, rows, *step)
        if reason is not None:
            step = f"its prologue is not one the DSA prologue route answers ({reason.value}; that route says why)"
    if isinstance(step, str):
        _once(
            f"a step of {rows} rows, at layer {i} first, whose head the ranks agreed kimi_k3_dsa_pre runs: {step}",
            _HEADS,
            key=f"{rows} rows after the agreement: {step}",
        )
        return None
    call = _dsa_call(layer, plan, step, prefix, delta, bank, memo)
    q_c, kv_c, index_key, index_weights, gate = _served(kimi_k3_dsa_pre, KIMI_K3_DSA_PRE, i, call)
    mixed = prefix.new_empty(prefix.shape)
    qkv = prefix.new_empty(rows, call["qkv_weight"].shape[0])
    qkv_proj, g_proj, wq_index = wrapper.fused_qkv_a_proj, wrapper.g_proj, wrapper.indexer.wq_index
    is_untaken = is_index_untaken = False
    try:
        dsa_prologue.hand_over(wrapper, q_c, kv_c, index_key, index_weights)
        index_q = dsa_mid.hand_over(wrapper, q_c, index_key, index_weights, lambda t: _aligned(t, memo))
        wrapper.fused_qkv_a_proj, wrapper.g_proj = _HandsOver(qkv), _HandsOver(gate)
        if index_q is not None:
            wrapper.indexer.wq_index = _HandsOver(index_q)
        core = wrapper.forward(positions, mixed, skip_o_proj=True)
    finally:
        wrapper.fused_qkv_a_proj, wrapper.g_proj, wrapper.indexer.wq_index = qkv_proj, g_proj, wq_index
        is_untaken = dsa_prologue.withdraw(wrapper)
        is_index_untaken = dsa_mid.withdraw(wrapper)
    if is_untaken:
        raise RuntimeError(
            f"aklr layer kernels: vLLM's forward of DSA layer {i} did not take the prologue handed over to it "
            "after kimi_k3_dsa_pre ran the layer's head (its fork asked amd_kernels' prologue nothing, or its "
            "prologue was not asked for): its own launches read tensors nothing wrote "
            "(AKLR_DISABLE=kimi_k3_dsa_pre@1.0 keeps vLLM's own heads)"
        )
    if is_index_untaken:
        raise RuntimeError(
            f"aklr layer kernels: vLLM's forward of DSA layer {i} did not take the index kimi_k3_dsa_mid ran "
            "for it behind the layer's head (its indexer was not called with that op's query): its own index "
            "read a query nothing wrote (AKLR_DISABLE=kimi_k3_dsa_mid@1.0 keeps vLLM's query gather and index)"
        )
    return core


def _attention(
    model,
    plan: Plan,
    metadata_by_layer,
    positions,
    i: int,
    prefix,
    bank,
    delta,
    memo,
    kda_pre: bool = True,
    dsa_pre: bool = False,
):
    """Layer ``i``'s attention side, from the stream, the bank (both written in place) and the layer before's
    reduced output: (o_proj's input on this rank, the stream kimi_k3_layer_post writes: a new tensor where the
    layer restarts it). A KDA layer's is kimi_k3_kda_pre's launch with ``kda_pre`` where the plan has the layer
    on it (``Plan.kda``). A DSA layer's with ``dsa_pre`` is kimi_k3_dsa_pre's launch and vLLM's own attention
    behind it (``dsa_head``). Else, and where that head hands the layer back, vLLM's own ops, as an MLA layer's
    always: vLLM's attention-residual op (which banks the stream where the layer starts a block), then its
    attention up to o_proj's input (``_to_o_proj``). Either reads and writes a KDA layer's states in vLLM's pool."""
    from vllm.models.kimi_k3.amd.linear import _apply_attn_res

    layer = model.layers[i]
    if i in plan.kda and kda_pre:
        core = prefix.new_empty(prefix.size(0), layer.self_attn.o_proj.weight.shape[1])
        metadata = metadata_by_layer[layer.self_attn.prefix]
        call = _kda_call(layer, plan, metadata, prefix, delta, bank, core, memo)
        _served(*_kda_op(call), i, call)
    else:
        core = None
        if dsa_pre and i not in plan.kda | plan.own_kda:
            core = dsa_head(layer, plan, i, positions, prefix, bank, delta, memo)
        if core is None:
            # vLLM's attention side of the layer (``forward_attn_residual``), up to o_proj's input
            mixed = _apply_attn_res(
                prefix,
                bank,
                layer.self_attention_res_proj,
                layer.self_attention_res_norm,
                layer.prev_valid_blocks,
                delta=delta,
                output_norm=layer.input_layernorm,
                block_write_idx=layer.block_write_idx if layer.is_block_write_layer else -1,
                quant_key=layer.self_attn.get_input_quant_key(),
            )
            core = _to_o_proj(layer.self_attn, positions, mixed)
    if layer.is_block_write_layer:
        # the prefix restarts at the attention's output
        prefix = torch.empty_like(prefix)
    return core, prefix


def _kernel_layer(
    model,
    plan: Plan,
    metadata_by_layer,
    positions,
    i: int,
    prefix,
    bank,
    delta,
    memo,
    launched=None,
    kda_pre: bool = True,
    dsa_pre: bool = False,
):
    """Layer ``i`` on the layer kernels, from the stream, the bank (both written in place) and the layer before's
    reduced output: (the stream after it, a new tensor where the layer restarts it; its reduced MoE output). Its
    attention side is ``_attention``'s, kimi_k3_kda_pre's launch at a KDA layer with ``kda_pre`` and
    kimi_k3_dsa_pre's at the head of a DSA layer with ``dsa_pre``. ``launched``: a list that takes
    kimi_k3_layer_post's call (the check reads what its launch left) and, before it, copies of what the launch
    was handed (o_proj's input, the stream, the bank)."""
    from vllm.distributed import get_tp_group

    core, prefix = _attention(
        model, plan, metadata_by_layer, positions, i, prefix, bank, delta, memo, kda_pre, dsa_pre
    )
    out = torch.empty_like(prefix)
    call = _post_call(model, i, plan, get_tp_group().rank_in_group, core, prefix, bank, out)
    if launched is not None:
        launched.append((core.clone(), prefix.clone(), bank.clone()))
    _served(kimi_k3_layer_post, KIMI_K3_LAYER_POST, i, call)
    if launched is not None:
        launched.append(call)
    return prefix, out


def _launch_region(call: dict, name: str) -> torch.Tensor | None:
    """Region ``name`` of the scratch of the kernel that serves kimi_k3_layer_post's ``call``, the bytes its
    launch left there on this rank (vLLM's K2: the kernel's scratch layout for the launch's rows and bank rows),
    where they stay until the kernel's next launch. None where the kernel that serves the call has no such
    region, or its package does not say where: a kernel of other sources."""
    served = kimi_k3_layer_post.serving(**call)
    if isinstance(served, FallbackReason):
        return None
    package = served.misc["module_name"].rpartition(".")[0]
    try:
        kernel = importlib.import_module(f"{package}.layer")
        build = kernel.K2Build(tokens=call["out"].shape[0], nblocks=call["n_blocks"])
        offset, size = kernel.scratch_layout(build)[name]
        scratch = _GROUPS[(call["out"].device, package)].scratch
    except (ImportError, AttributeError, KeyError, TypeError):
        return None
    if scratch.dtype != torch.uint8 or offset + size > scratch.numel():
        return None
    return scratch[offset : offset + size]


def _launch_rows(call: dict) -> torch.Tensor | None:
    """The MoE's input rows that kimi_k3_layer_post's launch of ``call`` computed, a copy: its mix stage writes
    them as plain bf16 rows into its rank's scratch for its later stages (the ``xrow`` region). None where the
    kernel keeps no such rows (``_launch_region``)."""
    region = _launch_region(call, "xrow")
    rows, hidden = call["out"].shape
    if region is None or region.numel() != 2 * rows * hidden or region.storage_offset() % 2:
        return None
    return region.view(torch.bfloat16).view(rows, hidden).clone()


def _launch_route(call: dict) -> tuple:
    """What kimi_k3_layer_post's launch of ``call`` chose for each row: (the row's ``_TOPK`` experts, their
    weights), copies, in the order the launch ranked them. Its route stage leaves them in its rank's scratch for
    the experts' stages (the ``route`` region: a row's experts as int32, then their weights as float32, each word
    beside the launch's tag). () where they are not read: a kernel that keeps no such region
    (``_launch_region``), or words that are not one launch's routing (more than one tag, an expert the router
    does not have, a weight that is no weight)."""
    region = _launch_region(call, "route")
    rows, experts = call["out"].shape[0], call["router_weight"].shape[0]
    if region is None or region.numel() != 16 * _TOPK * rows or region.storage_offset() % 4:
        return ()
    pairs = region.view(torch.int32).view(rows, 2, _TOPK, 2).clone()
    ids, tags = pairs[:, 0, :, 0], pairs[..., 1]
    weights = pairs[:, 1, :, 0].contiguous().view(torch.float32)
    is_one_launchs = int(tags[0, 0, 0]) != 0 and bool((tags == tags[0, 0, 0]).all())
    if (
        not is_one_launchs
        or bool(((ids < 0) | (ids >= experts)).any())
        or not bool((weights.isfinite() & (weights >= 0.0)).all())
    ):
        return ()
    return ids.long(), weights


def _checked_layer(
    model,
    plan: Plan,
    metadata_by_layer,
    positions,
    i: int,
    prefix,
    bank,
    delta,
    memo,
    kda_pre: bool = True,
    modes: frozenset = frozenset(),
    dsa_pre: bool = False,
):
    """Layer ``i`` of the step the kernels are checked on, as vLLM's own, with the kernels beside it: (the stream,
    the bank and the layer's reduced output, vLLM's; the layer's check; what the checks of this step's rows
    several times over need of the layer, ``_Repeat``, where ``modes`` names any: whether the KDA layers of
    those steps run kimi_k3_kda_pre).

    The kernels run first, on dense copies of the stream, the bank and the pending output (what a served step
    hands them) and on the layer's states. A KDA layer's attention advances the layer's states, kimi_k3_kda_pre's
    launch and vLLM's own ops alike (at a step that does not run the launch, or a layer whose in-projection the
    kernel does not take): its states at the step's slots are read before the kernels' side, measured after it
    and put back, so vLLM's layer starts from the states the kernels' side started from and the step's states
    are advanced once, by vLLM's layer. An MLA or DSA layer's attention is vLLM's op in both runs, a DSA layer's
    behind kimi_k3_dsa_pre's head in the first with ``dsa_pre`` (the stream behind the layer is held to the same
    bound either way), the second writing its cache's records and index keys over the first's. vLLM's layer
    takes the reduced output as rank 0's partial where it takes a partial, and no row of it is marked as padding
    (``_no_row_padding``). Every layer's kernels thus start
    from vLLM's own stream: what a layer is apart by, a row's other expert at a routing near-tie too, reaches no
    later layer's check. vLLM's MoE then runs once more, on the gate input the layer kernel's launch computed
    (``_launch_rows``; the rows vLLM's op makes of the kernels' own stream and bank where the launch's are not
    read, or what is read is not within ``_ROWS_DB`` of them): the kernels' MoE output is held to that
    (``layer_check``), and how far the op's rows are from the launch's is measured.

    Everything of vLLM's the kernels are held to runs as vLLM's own (``aside.vllms_own``): its layer, its
    attention-residual op on the kernels' stream and its MoE on the launch's rows, with AKLR's aiter provider
    declining and the vLLM plugin's routes standing aside. With them asked, parts of that side are whatever
    kernels of AKLR's serve those calls, and the kernels would be held to those. The kernels' own side keeps
    them, as a served step does (a full-attention layer's attention ops, a quantized KDA layer's).

    For a repeated step whose KDA layers run vLLM's own attention where this step's run kimi_k3_kda_pre, the
    route's own call of that attention (``_attention``) runs here as well, before the kernels, on copies of
    the same inputs: what it hands kimi_k3_layer_post is kept for the repeated step, the layer's states after it
    are measured against vLLM's own layer's, and are put back like the kernels'. A layer whose attention is
    vLLM's own at every step (``Plan.own_kda``) hands the repeated step what it hands this one, and its states
    after it are those."""
    from vllm.distributed import get_tp_group

    layer, is_kda = model.layers[i], i in plan.kda
    # a KDA layer's attention writes the layer's states, kimi_k3_kda_pre's launch or vLLM's own ops
    has_states = is_kda or i in plan.own_kda
    slots, before, ours_states, theirs_states, own_states = None, (), (), (), ()
    if has_states:
        metadata = metadata_by_layer[layer.self_attn.prefix]
        requests, window = metadata.num_spec_decodes, metadata.spec_state_indices_tensor.size(-1)
        slots = metadata.spec_state_indices_tensor[:requests, :window].reshape(-1).clamp(min=0).long()
        before = _slot_states(layer, slots)
    handed = {}
    if is_kda and kda_pre and False in modes:
        copies = [tensor.clone(memory_format=torch.contiguous_format) for tensor in (prefix, bank, delta)]
        core, stream = _attention(model, plan, metadata_by_layer, positions, i, *copies, memo, kda_pre=False)
        handed[False] = (core, stream, copies[1])
        own_states = _slot_states(layer, slots)
        for state, rows in zip(layer.self_attn.kv_cache, before):
            state.index_copy_(0, slots, rows)
    ours_prefix, ours_bank, given = (
        tensor.clone(memory_format=torch.contiguous_format) for tensor in (prefix, bank, delta)
    )
    launched: list = []
    ours_prefix, ours_delta = _kernel_layer(
        model,
        plan,
        metadata_by_layer,
        positions,
        i,
        ours_prefix,
        ours_bank,
        given,
        memo,
        launched,
        kda_pre,
        dsa_pre,
    )
    # the MoE's input as the launch computed it and the experts it chose, before the kernel's next launch writes
    # over them
    own_rows, routes = _launch_rows(launched[1]), _launch_route(launched[1])
    if has_states:
        ours_states = _slot_states(layer, slots)
        if not is_kda:
            own_states = ours_states
        for state, rows in zip(layer.self_attn.kv_cache, before):
            state.index_copy_(0, slots, rows)
    if getattr(layer, "_akr_prev_deferred", False) and get_tp_group().rank_in_group != 0:
        delta = torch.zeros_like(delta)
    # from here on the side the kernels are held to: vLLM's own, AKLR's provider and routes out of it
    with vllms_own(), _no_row_padding():
        prefix, bank, delta = layer(positions, prefix, bank, delta)
        # the step's own output, out of reach of the MoE's second run below
        reduced = _reduced(layer, delta)
        delta = delta.clone() if reduced is delta else reduced
    if has_states:
        theirs_states = _slot_states(layer, slots)
    written = layer.prev_valid_blocks + bool(layer.is_block_write_layer)
    theirs = (prefix, bank[:, :written], delta)
    check = _against_vllm(
        model,
        plan,
        i,
        (ours_prefix, ours_bank, ours_delta),
        theirs,
        own_rows,
        routes,
        is_kda=is_kda and kda_pre,
        states=tuple(zip(ours_states, theirs_states)),
    )
    record = None
    if modes:
        record = _Repeat(
            i,
            {mode: handed.get(mode, launched[0]) for mode in modes},
            tuple(tensor.clone() for tensor in theirs),
            tuple(
                (what, _STATE_DB, _gap(a, b)) for what, a, b in zip(_KDA_STATES, own_states, theirs_states)
            ),
        )
    return prefix, bank, delta, check, record


class _Repeat(NamedTuple):
    """What the check keeps of a layer of the checked step for the checks of that step's rows several times over
    (``_repeated_layer``): what kimi_k3_layer_post is handed there (o_proj's input, the stream, the bank) by
    whether the KDA layers run kimi_k3_kda_pre; vLLM's own (stream, written bank rows, output) after the layer;
    and, where the route ran vLLM's own KDA attention for it, the layer's states after that against vLLM's own
    layer's, as a check's gaps."""

    layer: int
    handed: dict
    theirs: tuple
    states: tuple


def repeats(rows: torch.Tensor, unique: int) -> int:
    """``unique`` where ``rows`` are their first ``unique`` rows over and over (their count a multiple of it, every
    copy those rows), else 0: rows of their own."""
    count = rows.shape[0]
    if not unique or count % unique:
        return 0
    copies = rows[:unique].repeat(count // unique, *([1] * (rows.dim() - 1)))
    return unique if torch.equal(rows, copies) else 0


def _against_vllm(
    model, plan: Plan, i: int, ours, theirs, own_rows, routes, is_kda: bool, states=(), unique: int = 0
) -> _LayerCheck:
    """Layer ``i``'s check of the kernels' (stream, bank, MoE output) after the layer against vLLM's own
    (``theirs``: the stream, the bank's written rows, the output), with vLLM's MoE run once more on the gate
    input the layer kernel's launch computed (``own_rows``, ``_launch_rows``; the rows vLLM's op makes of the
    kernels' own stream and bank where the launch's are not read, or what is read is not within ``_ROWS_DB``
    of them), all of it as vLLM's own (``aside.vllms_own``); the MoE's output to the bounds of the model of
    ``plan`` at the rows (``moe_bounds``). ``unique``: the rows are their first ``unique`` rows over and over (a
    step of the checked step's rows, ``_repeated_layer``); vLLM's MoE then runs on those rows alone, repeated, and
    the bounds are those of that many rows: a row's MoE output does not read the other rows, and vLLM's MoE at
    the checked step's rows is the reference the kernels' are known to match closely there. Every rank runs
    vLLM's MoE on the same rows (its sum over the TP group waits on every rank's call): the rows are taken as
    repeated where every rank's are (``repeats``), else as rows of their own on every rank."""
    from vllm.distributed import get_tp_group
    from vllm.models.kimi_k3.amd.linear import _apply_attn_res

    layer = model.layers[i]
    written = layer.prev_valid_blocks + bool(layer.is_block_write_layer)
    # the MLP side's read of the kernels' own stream and bank by vLLM's op: the launch's gate input but for the
    # op's own rounding, which the launch's rows are measured against
    with vllms_own():
        by_op = _apply_attn_res(
            ours[0].clone(),
            ours[1].clone(),
            layer.mlp_res_proj,
            layer.mlp_res_norm,
            written,
            delta=None,
            output_norm=layer.post_attention_layernorm,
        )
    # vLLM's MoE on the launch's own gate input (the op's where the launch's was not read, or what was read is
    # not it): what the kernels' MoE output is held to
    gate_inputs = None if own_rows is None else (by_op, own_rows)
    is_own = gate_inputs is not None and _gap(*gate_inputs).db >= _ROWS_DB
    gate_input = own_rows if is_own else by_op
    rows = ours[2].shape[0]
    if unique:
        unique = unique if _all_ranks(repeats(gate_input, unique) > 0, get_tp_group().cpu_group) else 0
    with vllms_own(), _no_row_padding():
        if unique:
            same = _reduced(layer, layer.mlp(gate_input[:unique])).repeat(rows // unique, 1)
        else:
            same = _reduced(layer, layer.mlp(gate_input))
    gate = layer.mlp.gate
    same_db, row_db = moe_bounds(plan, unique or rows)
    return layer_check(
        i,
        (ours[0], ours[1][:, :written], ours[2]),
        theirs,
        is_kda=is_kda,
        reads_draft=(i + 1) in model.aux_hidden_state_layers,
        states=states,
        router=(gate_input, gate.weight, gate.e_score_correction_bias),
        same_input=same,
        gate_inputs=gate_inputs,
        is_on_ops_rows=not is_own,
        routes=routes,
        same_db=same_db,
        row_db=row_db,
        unique=unique,
    )


def _repeated_layer(model, plan: Plan, record: _Repeat, times: int, kda_pre: bool) -> _LayerCheck:
    """kimi_k3_layer_post's launch of a step of the checked step's rows ``times`` times over, at the layer of
    ``record``: on what the layer's launch is handed in a step whose KDA layers run as that step's do
    (``kda_pre``), each row ``times`` times, held as the checked step's launch was (``_against_vllm``) to vLLM's own
    layer's rows as many times. The op's rows do not read one another, so every row of the launch has vLLM's own
    for its reference; with vLLM's own KDA attention in front, the states the route's call of it left are in
    the check too."""
    from vllm.distributed import get_tp_group

    def repeated(tensor):
        return tensor.repeat(times, *([1] * (tensor.dim() - 1)))

    i = record.layer
    core, prefix, bank = map(repeated, record.handed[kda_pre])
    out = torch.empty_like(prefix)
    call = _post_call(model, i, plan, get_tp_group().rank_in_group, core, prefix, bank, out)
    _served(kimi_k3_layer_post, KIMI_K3_LAYER_POST, i, call)
    check = _against_vllm(
        model,
        plan,
        i,
        (prefix, bank, out),
        tuple(map(repeated, record.theirs)),
        _launch_rows(call),
        _launch_route(call),
        is_kda=kda_pre and i in plan.kda,
        # Kimi-K3's (MLA): its 10-row reference sits further from the kernel than its 5-row one (_MLA_SAME_DB)
        unique=core.shape[0] // times if plan.other == "MLA" else 0,
    )
    # the states the route's call of vLLM's own KDA attention left, where it runs in front at these rows
    is_own = not kda_pre or i in plan.own_kda
    return check._replace(gaps=check.gaps + (record.states if is_own else ()))


def _layers(
    model,
    plan: Plan,
    metadata_by_layer,
    positions,
    hidden_states,
    check: bool,
    kda_pre: bool = True,
    modes: frozenset = frozenset(),
    dsa_pre: bool = False,
):
    """vLLM's layer loop (``KimiLinearModel.forward``, ``linear.py``): (the stream, the bank, the last layer's
    reduced output, the hidden states the draft reads, every layer's check, every layer's ``_Repeat``). A served
    step runs the MoE layers after the first on the layer kernels (``_kernel_layer``), a KDA layer's attention
    on kimi_k3_kda_pre with ``kda_pre`` and a DSA layer's head on kimi_k3_dsa_pre with ``dsa_pre``. With
    ``check`` the step is vLLM's own, layer by layer, each with the kernels beside it (``_checked_layer``): the
    kernels' outputs and states are measured and left behind."""
    blocks = -(-model.end_layer // model.config.attn_res_block_size)
    aux = model._maybe_add_hidden_state([], model.start_layer, hidden_states, None)
    bank = hidden_states.new_empty(hidden_states.size(0), blocks, hidden_states.size(1))
    first = model.layers[0]
    prefix, bank, delta = first(positions, hidden_states, bank, None)
    delta = _reduced(first, delta)
    if 1 in model.aux_hidden_state_layers:
        model._maybe_add_hidden_state(aux, 1, prefix + delta, bank)
    checks, records, memo = [], [], {}
    for i in range(1, model.end_layer):
        layer_args = (model, plan, metadata_by_layer, positions, i, prefix, bank, delta, memo)
        if check:
            prefix, bank, delta, checked, record = _checked_layer(*layer_args, kda_pre, modes, dsa_pre)
            checks.append(checked)
            records.append(record)
        else:
            prefix, delta = _kernel_layer(*layer_args, kda_pre=kda_pre, dsa_pre=dsa_pre)
        if (i + 1) in model.aux_hidden_state_layers:
            model._maybe_add_hidden_state(aux, i + 1, prefix + delta, bank)
    return prefix, bank, delta, aux, checks, records


def _final(model, prefix, bank, delta):
    """vLLM's read after the last layer, whose output is reduced here (``linear.py``, the branches without a
    partial; the Kimi-K3.1 image's fused final read where its amd_kernels route applies it)."""
    from vllm.models.kimi_k3.amd.linear import _apply_attn_res

    blocks = -(-model.end_layer // model.config.attn_res_block_size)
    args = (prefix, bank, model.output_attn_res_proj, model.output_attn_res_norm, blocks)
    try:
        akr_final = importlib.import_module("vllm.models.kimi_k3.amd.akr_final")
    except ImportError:  # vLLM 0.34.0
        return _apply_attn_res(*args, delta=delta)
    if akr_final.applied(model):
        return akr_final.final_hidden(
            model, lambda: _apply_attn_res(*args, delta=delta), prefix, bank, delta, blocks
        )
    return _apply_attn_res(*args, delta=delta)


def _sequence_parallel_size() -> int:
    """The tokens from which vLLM may run a prefill sequence-parallel: a step under it is bound by the host. 0 on a
    vLLM without it (vLLM 0.34.0): no step is under it, and every step the kernels leave goes back as it is."""
    from vllm import envs

    return getattr(envs, "VLLM_K3_SP_PREFILL_MIN_TOKENS", 0)


def _requests() -> str:
    """The step's requests as vLLM's KDA metadata counts them, for a line of the log."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    metadata = get_forward_context().attn_metadata if is_forward_context_available() else None
    for layer in metadata.values() if isinstance(metadata, dict) else ():
        if hasattr(layer, "num_spec_decodes"):
            return (
                f"{layer.num_prefills} prefilling, {layer.num_decodes} decoding, "
                f"{layer.num_spec_decodes} verifying drafts"
            )
    return "requests vLLM's metadata does not count"


def _why_not_aside(input_ids, positions, inputs_embeds) -> str | None:
    """None where a step the layer kernels leave is run as vLLM's own forward with AKLR out of it, else why it
    keeps AKLR's provider and routes ("" for a step of vLLM's sequence-parallel size or more, which is bound by
    the GPU: nothing to say).

    Run so: an eager step of real rows, which is bound by the host; and the eager pass of a small PIECEWISE
    graph's capture window (a dummy batch, every row marked as padding, of the size vLLM last prepared a PIECEWISE
    capture for), since that graph is captured with AKLR out of it (``_run_pw_graph``) and what it records is
    warmed on this pass. Not run so: a FULL graph's capture and the eager pass of its window, where the kernels
    the decode graphs record are chosen and warmed; any other dummy pass; and rows vLLM does not mark, which
    cannot be told from a dummy's."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    source = inputs_embeds if inputs_embeds is not None else input_ids
    tokens = 0 if source is None else source.shape[0]
    if not 0 < tokens < _sequence_parallel_size():
        return ""
    if positions.is_cuda and torch.cuda.is_current_stream_capturing():
        return "inside a graph capture (its steps replay the graph and do not come here)"
    marked = getattr(get_forward_context(), "is_padding", None) if is_forward_context_available() else None
    if marked is None:
        return "no padding marks in vLLM's forward context (not told from a capture window's dummy pass)"
    if not bool(marked[:tokens].all()):
        return None
    # only with the route that captures that graph so
    if getattr(_WINDOW, "piecewise", None) == tokens and "_run_pw_graph" in _GRAPH_ROUTES:
        return None
    return "every row is padding (a dummy pass: a FULL graph's capture window's eager pass, or a warm-up)"


@vllm_route(
    f"{_LINEAR}.KimiLinearForCausalLM.forward", f"{_LINEAR}.KimiLinearModel.forward", versions=_VERSIONS
)
def _forward(self, input_ids, positions, intermediate_tensors, inputs_embeds=None, step=None, **kwargs):
    """Kimi-K3's and Kimi-K3.1's decoder. A decode step of one request verifying its drafts (the committed
    schemas' rows) runs on the layer kernels (``_kernels_step``). Any other small eager step is vLLM's own
    forward with AKLR out of it (``_why_not_aside``): its aiter provider declining, and every route of the vLLM
    plugin standing aside (``aside.vllms_own``). The provider is asked at every aiter call and a route at every
    hooked call, some thousand a step, each running the route and AKLR's dispatch to hand the call back: on a
    step bound by the host that costs more than AKLR's kernels win there. Every other step goes back to vLLM as
    it is: a FULL graph's capture and the eager pass of its window, where the decode graphs' kernels are chosen
    and warmed, and the large prefills, which are bound by the GPU. Where such a step is under vLLM's
    sequence-parallel size the route says why it keeps AKLR, once a reason, with the first such step's rows and
    requests. vLLM 0.34.0 has no sequence-parallel prefill: there every step the kernels leave goes back as it
    is."""
    taken = _kernels_step(self, input_ids, positions, intermediate_tensors, inputs_embeds, step, kwargs)
    if not isinstance(taken, FallbackReason):
        return taken
    why = _why_not_aside(input_ids, positions, inputs_embeds)
    if why is not None:
        if why and not _said(_KEEPS, why):
            _once(
                f"a step under vLLM's sequence-parallel size ({_sequence_parallel_size()} tokens), with its "
                f"aiter provider asked and its vLLM routes entered: {why}; the first such step {positions.size(-1)} "
                f"rows, {_requests()}",
                _KEEPS,
                key=why,
            )
        return taken
    _once(
        "small eager steps the layer kernels do not take (outside a graph capture, fewer tokens than vLLM's "
        "sequence-parallel prefill takes; real rows, or the eager pass of a small PIECEWISE graph's capture "
        "window): AKLR's aiter provider declines and its vLLM routes stand aside inside it",
        _OWN,
    )
    with vllms_own():
        return original(_forward)(
            self, input_ids, positions, intermediate_tensors, inputs_embeds, step, **kwargs
        )


def _parameters(fn) -> list:
    """A function's parameters as the installer compares them: names and kinds."""
    return [(p.name, p.kind) for p in inspect.signature(fn).parameters.values()]


def graph_route(caller: str, callee: str):
    """Declare a route on vLLM's graph machinery (``vllm_route`` at ``_GRAPH_VERSIONS``) only where it will
    install.

    The plugin's installer refuses a route whose caller's source does not call the callee by its name, or whose
    parameters are not the callee's, and a refused route is the end of the worker. That is right for a route that
    serves an op; these two serve none, and vLLM without them is a working server. So what the installer will
    read is read here first, the same way (``inspect.getsource`` of the caller as ``pkgutil.resolve_name`` finds
    it, the callee's name with its opening parenthesis, the parameters' names and kinds): a route it would refuse
    is not declared, and a line says which and why. The caller is what the installer finds under that name when
    the worker starts: a function another package has replaced by then (a wrapper without ``functools.wraps``
    around ``GPUModelRunner.execute_model``) no longer shows vLLM's source, so the callers named here are
    functions of vLLM's graph manager itself. Where there is no vLLM at all nothing can be read, and the route is
    declared as any other: it installs on ``_GRAPH_VERSIONS`` alone."""

    def declare(route):
        if "vllm" not in sys.modules and importlib.util.find_spec("vllm") is None:
            _GRAPH_ROUTES.add(route.__name__)
            return vllm_route(caller, callee, versions=_GRAPH_VERSIONS)(route)
        try:
            source = inspect.getsource(pkgutil.resolve_name(caller))
            theirs = _parameters(pkgutil.resolve_name(callee))
        except Exception as error:  # noqa: BLE001 (whatever keeps the installer from reading it keeps the route out)
            why = f"{type(error).__name__}: {error}"
        else:
            ours, name = _parameters(route), callee.rsplit(".", 1)[-1]
            why = (
                f"{caller} does not call {name}"
                if f"{name}(" not in source
                else f"{callee} takes {[n for n, _ in theirs]}, not {[n for n, _ in ours]}"
                if ours != theirs
                else None
            )
            if why is None:
                _GRAPH_ROUTES.add(route.__name__)
                return vllm_route(caller, callee, versions=_GRAPH_VERSIONS)(route)
        _LOGGER.warning(
            "aklr layer kernels route %s is not declared on this vLLM (%s): its steps keep AKLR's provider and "
            "routes",
            route.__name__,
            why,
        )
        return route

    return declare


@graph_route(f"{_GRAPHS}.ModelCudaGraphManager.capture", f"{_GRAPHS}.prepare_inputs_to_capture")
def _prepare_inputs_to_capture(
    num_reqs,
    num_tokens,
    model_state,
    input_buffers,
    block_tables,
    attn_groups,
    kv_cache_config,
    full_cudagraph,
    max_query_len=None,
    pcp_manager=None,
):
    """vLLM prepares the dummy batch of a graph's capture window: before the window's eager pass, and again
    before the capture. The route serves nothing here: it notes which graph the passes that follow are for, a
    FULL one or a PIECEWISE one of ``num_tokens`` tokens, which the decoder's route cannot tell from its
    arguments (``_why_not_aside``), and hands the call back to vLLM."""
    _WINDOW.piecewise = None if full_cudagraph else num_tokens
    return FallbackReason.NO_WORKLOAD


def _is_decoder(model) -> bool:
    """Whether ``model`` is the model whose forward the layer kernels' route is on, or holds it as its language
    model: the worker's graph manager runs the model the engine loaded, which on the Kimi-K3.1 image is
    ``KimiK3ForConditionalGeneration`` around ``KimiLinearForCausalLM`` (its ``language_model``), with
    ``--language-model-only`` too. The worker's other graphs are its draft model's, which is neither."""
    for _ in range(3):
        kind = type(model)
        if f"{kind.__module__}.{kind.__qualname__}" == f"{_LINEAR}.KimiLinearForCausalLM":
            return True
        model = getattr(model, "language_model", None)
        if model is None:
            return False
    return False


@graph_route(f"{_GRAPHS}.ModelCudaGraphManager.capture", f"{_GRAPHS}.CudaGraphManager.run_pw_graph")
def _run_pw_graph(self, model, model_inputs):
    """vLLM's PIECEWISE graph of the decoder, where it has fewer tokens than vLLM's sequence-parallel prefill
    takes: captured and replayed with AKLR's aiter provider declining and its vLLM routes standing aside. The
    manager's capture calls it for a capture, and ``GPUModelRunner.execute_model`` for a replay or a first use;
    the route is declared on the first (``graph_route``) and hooked for both, being hooked on the callee.

    With vLLM's breakable CUDA graphs (``VLLM_USE_BREAKABLE_CUDAGRAPH``, as the image's recipe sets it) and
    capture sizes up to the largest step, a step with a prefill in it is no eager step: it replays the PIECEWISE
    graph of the next size, and the model's forward does not run, so the decoder's route is not asked. What runs
    is what the capture recorded (vLLM's forward of a dummy batch, AKLR's kernels wherever a route or the
    provider served there), and between the recorded segments vLLM's attention functions
    (``eager_break_during_capture``: every KDA layer's recurrence, the DSA layers' indexers), in Python at every
    replay, with the calls AKLR hooks inside them. A request's last tokens after a prefix-cache hit, scheduled
    with the running requests' verify rows, are such a step, and it is bound by the host. Capture and replay are
    decided alike, by the graph's size: the capture records vLLM's own kernels, the eager pass before it warms
    them (``_why_not_aside``), and a replay's Python is vLLM's own at the cost of one check a hooked call. The
    FULL graphs (the decode steps) do not come here, nor do the layer kernels take a PIECEWISE step. Another
    model's graphs (the draft's) are handed back as they are, and the route says once that it saw them."""
    positions = model_inputs.get("positions")
    if positions is None or not 0 < positions.size(-1) < _sequence_parallel_size():
        return FallbackReason.NO_WORKLOAD
    if not _is_decoder(model):
        model_name = type(model).__name__
        _once(
            f"a PIECEWISE graph under vLLM's sequence-parallel size of a model that neither is the decoder nor "
            f"holds it as its language model ({model_name}), with its aiter provider asked and its vLLM routes entered; the first such graph "
            f"{positions.size(-1)} tokens",
            _KEEPS,
            key=f"a PIECEWISE graph of {model_name}",
        )
        return FallbackReason.NO_WORKLOAD
    _once(
        "the decoder's graphs of fewer tokens than vLLM's sequence-parallel prefill takes: captured and replayed "
        "with AKLR's aiter provider declining and its vLLM routes standing aside (steps with a prefill in them "
        f"replay these; the first here {positions.size(-1)} tokens)",
        _OWN_GRAPH,
        key="captured and replayed",
    )
    _say_first_served_replay(positions.size(-1))
    with vllms_own():
        return original(_run_pw_graph)(self, model, model_inputs)


def _say_first_served_replay(tokens: int) -> None:
    """Say once which served step first replayed a small PIECEWISE graph: its real rows, its requests, the
    graph's size. A capture's dummy batch is none (every row marked as padding); the marks are read off the
    device only until the line is said."""
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if _said(_OWN_GRAPH, "a served step") or not is_forward_context_available():
        return
    marked = getattr(get_forward_context(), "is_padding", None)
    if marked is None or bool(marked[:tokens].all()):
        return
    _once(
        f"a served step, {int((~marked[:tokens]).sum())} real rows ({_requests()}) on the graph of {tokens} "
        "tokens: replayed with AKLR's aiter provider declining and its vLLM routes standing aside",
        _OWN_GRAPH,
        key="a served step",
    )


def _kernels_step(self, input_ids, positions, intermediate_tensors, inputs_embeds, step, kwargs):
    """The decoder on a decode step of whole requests verifying their drafts (the rows the route takes,
    ``served_rows``): the MoE layers after the first on the layer kernels, a KDA layer's attention on
    kimi_k3_kda_pre or vLLM's own by the step's rows and the layer's in-projection, the rest vLLM's. Returns
    what vLLM's forward does: the hidden states before the final norm, with the hidden states the draft reads
    where the model keeps any; or why the step is not the kernels'."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    rows = positions.size(-1)
    if step is not None or kwargs or intermediate_tensors is not None or rows not in _committed_rows():
        return FallbackReason.NO_WORKLOAD
    # from here on a step of the committed rows: each distinct thing the route does with one is logged once
    if (inputs_embeds if inputs_embeds is not None else input_ids).shape[0] != rows:
        _once(f"{rows} positions on inputs of another count", _LEAVES)
        return FallbackReason.OUT_OF_CONTRACT
    if not is_forward_context_available():
        _once(f"a step of {rows} rows without a forward context", _LEAVES)
        return FallbackReason.OUT_OF_CONTRACT
    context = get_forward_context()
    # a PIECEWISE graph is captured without the step's metadata, and a verify step of whole requests replays a
    # FULL graph (vLLM's uniform decode graphs, a graph a count of requests)
    if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE or not isinstance(
        context.attn_metadata, dict
    ):
        _once(
            f"a step of {rows} rows in graph mode {context.cudagraph_runtime_mode} with attention metadata in "
            f"a {type(context.attn_metadata).__name__}: not a FULL-graph or eager step with its layers' metadata",
            _LEAVES,
        )
        return FallbackReason.OUT_OF_CONTRACT
    plan = _PLANS.get(id(self))
    if plan is None:
        plan = _PLANS[id(self)] = _plan(self)
        if isinstance(plan, str):
            _once(plan)
    if isinstance(plan, str):
        return FallbackReason.OUT_OF_CONTRACT
    metadata = context.attn_metadata.get(plan.kda_prefix)
    why = step_reason(metadata, rows)
    if why is not None:
        _once(f"a step of {rows} rows: {why}", _LEAVES)
        return FallbackReason.OUT_OF_CONTRACT
    # from here on a verify step of whole requests: the route's own
    state = _first_kda(self, plan).kv_cache
    if not isinstance(state, (list, tuple)) or len(state) != 2 or state[1].numel() == 0:
        # before vLLM binds a state cache (its first profiling run)
        _once("the KDA layers' state cache is not bound yet", _WAITS)
        return FallbackReason.NOT_WARMED
    device, dtype = state[1].device, state[0].dtype
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    kda_pre = _kda_pre_runs(rows)
    verdict = _agreed(
        self, plan, context.attn_metadata, rows, device, dtype, capturing, kda_pre, _dsa_pre_runs(rows)
    )
    if verdict.reason is not None:
        return verdict.reason
    if capturing and any((device, package) not in _GROUPS for package in verdict.packages):
        _once("first reached inside a graph capture: the peer memory is set up outside one")
        return FallbackReason.NOT_WARMED
    if not _set_up(device, verdict.packages):
        _once("the kernels' group state could not be set up on every rank (their runtimes log why)")
        return FallbackReason.OUT_OF_CONTRACT
    # a count of rows is checked on its first whole eager step, or with a checked step it is a multiple of
    check = (device, rows) not in _ROWS_CHECKED
    if check and capturing:
        _once("a graph capture before any eager step to check the kernels on: they are unchecked")
        return FallbackReason.NOT_WARMED
    if not _ROWS_CHECKED.get((device, rows), True):
        _once(
            "the first step's check found the kernels apart from vLLM's layers on some TP rank (its line: checked)"
        )
        return FallbackReason.INACCURATE
    hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
    if check:
        from vllm.distributed import get_tp_group

        if not _all_ranks(_reduces(hidden_states), get_tp_group().cpu_group):
            # the eager pass of a graph capture's window: the check waits for a step vLLM's layers are whole on
            _once(
                "for an eager step outside a graph capture's window to check the kernels on: on this one vLLM's "
                "TP all-reduce does not reduce",
                _WAITS,
            )
            return FallbackReason.NOT_WARMED
    # the taken counts this step's check can cover too: its rows several times over
    more = [r for r in sorted(_committed_rows()) if check and r > rows and not r % rows]
    more = [r for r in more if (device, r) not in _ROWS_CHECKED]
    _watch(device, verdict.packages)
    with _step(device, verdict.packages, self.end_layer - 1):
        prefix, bank, delta, aux, checks, records = _layers(
            self,
            plan,
            context.attn_metadata,
            positions,
            hidden_states,
            check,
            kda_pre,
            frozenset(map(_kda_pre_runs, more)),
            verdict.dsa_pre,
        )
    hidden_states = _final(self, prefix, bank, delta)
    requests = metadata.num_spec_decodes
    step_text = (
        f"a step of {rows} rows ({requests} request{'' if requests == 1 else 's'}) "
        f"{'in a graph capture' if capturing else 'eagerly'}"
    )
    if check:
        marked = getattr(context, "is_padding", None)
        window = metadata.spec_state_indices_tensor.size(-1)
        slots = metadata.spec_state_indices_tensor[: metadata.num_spec_decodes, :window]
        ok, measured = check_verdict(checks, plan)
        measured += aiter_moe_choice(self.layers[checks[0].layer].mlp if checks else None, rows)
        _CHECKED[device] = _ROWS_CHECKED[(device, rows)] = _all_ranks(ok, get_tp_group().cpu_group)
        if not any(passed for (at, _), passed in _ROWS_CHECKED.items() if at == device):
            # no kernel is launched again, but by a check of another count of rows, which watches anew:
            # nothing is left to watch after a step
            failstop.unwatch()
            _WATCHED.clear()
        _once(
            f"{step_text}, vLLM's own (AKLR's aiter provider and vLLM routes out of it) with the kernels beside "
            f"it, {int((slots > 0).sum())} of its {slots.numel()} "
            "slots live"
            + ("" if marked is None else f", {int(marked[:rows].sum())} rows marked as padding by vLLM")
            + f": {measured}; "
            + (
                "the route serves from the next step on"
                if _CHECKED[device]
                else "every step stays with vLLM"
                if not ok
                else "another TP rank's check is apart: every step stays with vLLM"
            ),
            _CHECKED_STEP,
        )
        for rows_more in more if _CHECKED[device] else ():
            _repeated_step(self, plan, context.attn_metadata, records, rows, rows_more, device, dtype)
    elif (rows, capturing) not in _SERVED:
        _SERVED.add((rows, capturing))
        fronts = []
        if plan.kda or not plan.own_kda:
            # the KDA ops the plan's layers take (``_kda_op``), by their in-projections
            ops = sorted({_kda_op(in_projection(self.layers[i].self_attn))[0].__name__ for i in plan.kda})
            fronts.append(
                f"{len(plan.kda)} of them after "
                + (
                    " and ".join(ops) or "kimi_k3_kda_pre"
                    if kda_pre
                    else "vLLM's own KDA attention (the KDA launch runs in the steps of "
                    f"{sorted(_rows()[1]) or 'no count of'} rows: {_KDA_MAX_ROWS})"
                )
            )
        if plan.own_kda:
            fronts.append(
                f"{len(plan.own_kda)} {'after' if fronts else 'of them after'} vLLM's own KDA attention (an "
                f"in-projection neither KDA op takes: {plan.own_kda_why})"
            )
        if _k31_image():
            fronts.append(
                f"the other {self.end_layer - 1 - len(plan.kda | plan.own_kda)} after vLLM's own {plan.other} "
                "attention"
                + (
                    " with kimi_k3_dsa_pre at its head"
                    if verdict.dsa_pre
                    else " (kimi_k3_dsa_pre runs its head in the steps of "
                    f"{sorted(_rows()[2]) or 'no count of'} rows where the ranks' dispatchers serve it: "
                    f"{_DSA_MAX_ROWS})"
                )
            )
        _once(
            f"{step_text}: {self.end_layer - 1} layers on kimi_k3_layer_post, {', '.join(fronts)}",
            _SERVES,
        )
    return (hidden_states, aux) if aux else hidden_states


def _repeated_step(
    model, plan: Plan, metadata_by_layer, records, rows: int, more: int, device, dtype
) -> None:
    """The check of the steps of ``more`` rows, a multiple of the checked step's ``rows``, made of that step:
    kimi_k3_layer_post's launches of such a step, every layer's in turn as a served step has them, each on
    what the checked step's layer hands it with every row as many times over (``_repeated_layer``), and the
    ranks' agreed verdict on them (``_ROWS_CHECKED``).

    vLLM's warm-up runs one request through a verify step and all of its requests through another, no count
    between, and the eager pass of a capture window is no reference (``_reduces``): a two-request step has no
    step of vLLM's own to be checked on before its graph is captured. The layer kernel's rows do not read one
    another, so its launch at the larger count is held, row by row, to what the checked step's rows give
    in vLLM's own layers; with vLLM's own KDA attention in front, the route's call of that attention ran on the
    checked step and its states are in the check. kimi_k3_kda_pre does read a request's rows together and
    keeps a request's states: where the larger step runs it, its launch at that count is held to its schemas'
    validation alone, and the line says so."""
    from vllm.distributed import get_tp_group

    times, kda_pre = more // rows, _kda_pre_runs(more)
    # kimi_k3_layer_post's calls alone: the checked step's metadata is not a step of these rows
    verdict = _agreed(model, plan, metadata_by_layer, more, device, dtype, False, kda_pre=False)
    if verdict.reason is not None or not _set_up(device, verdict.packages):
        return
    _watch(device, verdict.packages)
    with _step(device, verdict.packages, model.end_layer - 1):
        checks = [_repeated_layer(model, plan, record, times, kda_pre) for record in records]
    ok, measured = check_verdict(checks, plan)
    measured += aiter_moe_choice(model.layers[checks[0].layer].mlp if checks else None, more)
    _ROWS_CHECKED[(device, more)] = _all_ranks(ok, get_tp_group().cpu_group)
    front = (
        "kimi_k3_kda_pre in front, whose launch at these rows is not in this check (its schemas' validation alone)"
        if kda_pre
        else "vLLM's own KDA attention in front, as the route calls it"
    )
    _once(
        f"a step of {more} rows made of the checked step's {rows} rows {times} times over, kimi_k3_layer_post's "
        f"launches of it with {front}: {measured}; "
        + (
            f"the route serves the steps of {more} rows"
            if _ROWS_CHECKED[(device, more)]
            else f"the steps of {more} rows stay with vLLM"
        ),
        _CHECKED_STEP,
        key=f"{more} rows",
    )
