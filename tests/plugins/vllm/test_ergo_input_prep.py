# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's target input preparation in one copy and one launch (CPU): vLLM's prepare_inputs / prepare_attn copy the
batch's slots, cu_num_logits and query_start_loc to the GPU one by one and launch five kernels; the routes keep what
reaches the GPU while vLLM's code runs and, at the end of prepare_attn, make it one copy and one launch into the same
tensors, or vLLM's own calls in order where what was kept is not a decode step's. The launch is checked bit for bit
against vLLM's five kernels as stand-ins written from their source (Triton's interpreter, in a process of its own);
the routes' bookkeeping against stand-ins of vLLM's two methods."""

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import input_prep

MR = "vllm.v1.worker.gpu.model_runner"
RUNNER = f"{MR}.GPUModelRunner"
TABLES = "vllm.v1.worker.gpu.block_table.BlockTables"
DECLARED = {r.callee: r for r in hook.routes() if r.group == input_prep.ROUTE_ID}


def test_the_routes_are_declared_on_the_ergo_nightly_as_one_group():
    callers = {callee: r.caller for callee, r in DECLARED.items()}
    assert callers == {
        f"{RUNNER}.prepare_inputs": f"{RUNNER}.execute_model",
        f"{RUNNER}.prepare_attn": f"{RUNNER}.execute_model",
        f"{MR}.async_tensor_h2d": f"{RUNNER}.prepare_inputs",
        f"{MR}.expand_idx_mapping": f"{RUNNER}.prepare_inputs",
        f"{MR}.prepare_pos_seq_lens": f"{RUNNER}.prepare_inputs",
        f"{MR}.combine_sampled_and_draft_tokens": f"{RUNNER}.prepare_inputs",
        f"{TABLES}.gather_block_tables": f"{RUNNER}.prepare_attn",
        f"{TABLES}.compute_slot_mappings": f"{RUNNER}.prepare_attn",
    }
    assert {r.versions for r in DECLARED.values()} == {("0.35.0rc1.dev928",)}


ROUTE = {callee.rsplit(".", 1)[-1]: r.route for callee, r in DECLARED.items()}


def runner(**overrides):
    tables = SimpleNamespace(num_kv_cache_groups=3, cp_size=1)
    fields = dict(pcp_manager=None, fast_prefill=None, adaptive_verification=None, block_tables=tables,
                  model_config=SimpleNamespace(rswa_window=None))  # fmt: skip
    fields.update(overrides)
    return SimpleNamespace(**fields)


def scheduled(drafts=True):
    return SimpleNamespace(scheduled_spec_decode_tokens={"r": [1, 2]} if drafts else {})


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's prepare_inputs / prepare_attn as stand-ins that make a decode step's calls through the routes (as the
    hooks hand vLLM's own calls to them), and the launch and the replay recorded."""
    seen = SimpleNamespace(launched=[], replayed=[], launch_ok=True, extra_copy=False)
    batch = object()

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        idx = ROUTE["async_tensor_h2d"](np.array([3], dtype=np.int64), device="cpu", dtype=torch.int64)
        cu = ROUTE["async_tensor_h2d"](np.array([0, 7], dtype=np.int32), device="cpu")
        qsl = torch.zeros(5, dtype=torch.int32)
        ROUTE["async_tensor_h2d"](np.array([0, 7, 7, 7, 7], dtype=np.int32), out=qsl)
        if seen.extra_copy:
            ROUTE["async_tensor_h2d"](np.array([1], dtype=np.int32), device="cpu")
        ROUTE["expand_idx_mapping"](idx, 7, cu, 7)
        ROUTE["prepare_pos_seq_lens"](idx, qsl, None, None, None)
        ROUTE["combine_sampled_and_draft_tokens"](torch.zeros(8, dtype=torch.int32), idx, None, qsl, None, None,
                                                  torch.zeros(4, 6, dtype=torch.int64), cu, 7)  # fmt: skip
        return batch

    def prepare_attn(self, input_batch):
        tables = SimpleNamespace(num_kv_cache_groups=1, has_sliding_window_groups=False, sliding_window_reach=None,
                                 _num_dirty_rows=2, input_block_tables=[torch.zeros(4, 3)],
                                 slot_mappings=torch.zeros(1, 9))  # fmt: skip
        ROUTE["gather_block_tables"](tables, torch.zeros(1, dtype=torch.int64), 1)
        ROUTE["compute_slot_mappings"](tables, torch.zeros(1, dtype=torch.int64), None, torch.zeros(7), 7)
        return "tables", "slots"

    originals = {ROUTE["prepare_inputs"]: prepare_inputs, ROUTE["prepare_attn"]: prepare_attn}
    monkeypatch.setattr(input_prep, "original", lambda route, callee=None: originals[route])
    monkeypatch.setattr(input_prep, "_launch", lambda kept: seen.launched.append(kept) or seen.launch_ok)
    monkeypatch.setattr(input_prep, "_replay", lambda kept: seen.replayed.append(kept))
    seen.batch = batch
    yield seen
    input_prep._LOCAL.kept = None
    env.reset_cache("AKLR_DISABLE")


def test_a_decode_step_is_one_copy_and_one_launch(vllm):
    run = runner()
    batch = ROUTE["prepare_inputs"](run, scheduled(), SimpleNamespace(has_prefill=False), None, 0)
    assert batch is vllm.batch and not vllm.launched
    assert ROUTE["prepare_attn"](run, batch) == ("tables", "slots")
    (kept,) = vllm.launched
    assert [name for name, _ in kept.calls] == ["expand", "pos", "combine", "gather", "slot"]
    assert len(kept.copies) == 3 and not vllm.replayed and input_prep._LOCAL.kept is None
    # gather_block_tables' bookkeeping, as vLLM's: the rows past the batch cleared up to the last step's
    assert kept.calls[3][1][2] == 2


@pytest.mark.parametrize(
    "run, sched, prefill",
    [
        (runner(pcp_manager=object()), scheduled(), False),
        (runner(fast_prefill=object()), scheduled(), False),
        (runner(adaptive_verification=object()), scheduled(), False),
        (runner(model_config=SimpleNamespace(rswa_window=512)), scheduled(), False),
        (runner(block_tables=SimpleNamespace(num_kv_cache_groups=3, cp_size=2)), scheduled(), False),
        (runner(), scheduled(drafts=False), False),
        (runner(), scheduled(), True),
    ],
)
def test_any_other_step_is_vllms(vllm, run, sched, prefill):
    assert (
        ROUTE["prepare_inputs"](run, sched, SimpleNamespace(has_prefill=prefill), None, 0)
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert ROUTE["prepare_attn"](run, vllm.batch) is FallbackReason.OUT_OF_CONTRACT
    assert not vllm.launched and not vllm.replayed


def test_disabled(vllm, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", input_prep.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    assert (
        ROUTE["prepare_inputs"](runner(), scheduled(), SimpleNamespace(has_prefill=False), None, 0)
        is FallbackReason.DISABLED
    )


def test_calls_outside_a_kept_step_are_vllms():
    assert (
        ROUTE["async_tensor_h2d"](np.zeros(2, dtype=np.int32), device="cpu") is FallbackReason.OUT_OF_CONTRACT
    )
    assert ROUTE["prepare_pos_seq_lens"](None, None, None, None, None) is FallbackReason.OUT_OF_CONTRACT
    tables = SimpleNamespace(num_kv_cache_groups=1)
    assert ROUTE["gather_block_tables"](tables, None, 1) is FallbackReason.OUT_OF_CONTRACT


def test_a_step_unlike_a_decode_steps_is_replayed_as_vllms(vllm):
    vllm.extra_copy = True  # a fourth copy: prepare_inputs took another branch than the routes know
    run = runner()
    batch = ROUTE["prepare_inputs"](run, scheduled(), SimpleNamespace(has_prefill=False), None, 0)
    (kept,) = vllm.replayed
    assert len(kept.copies) == 4 and input_prep._LOCAL.kept is None
    assert ROUTE["prepare_attn"](run, batch) is FallbackReason.OUT_OF_CONTRACT and not vllm.launched


def test_a_launch_that_declines_replays(vllm):
    vllm.launch_ok = False
    run = runner()
    batch = ROUTE["prepare_inputs"](run, scheduled(), SimpleNamespace(has_prefill=False), None, 0)
    assert ROUTE["prepare_attn"](run, batch) == ("tables", "slots")
    assert len(vllm.launched) == 1 and vllm.replayed == vllm.launched


def test_a_kept_step_whose_prepare_attn_never_came_is_settled_first(vllm):
    run = runner()
    ROUTE["prepare_inputs"](run, scheduled(), SimpleNamespace(has_prefill=False), None, 0)
    batch = ROUTE["prepare_inputs"](run, scheduled(), SimpleNamespace(has_prefill=False), None, 0)
    assert len(vllm.replayed) == 1  # the first step's, before the second's
    ROUTE["prepare_attn"](run, batch)
    assert len(vllm.launched) == 1


def test_the_launch_is_vllms_five_kernels_bit_for_bit():
    # the interpreter is chosen when the kernels are defined, so in a process of its own
    done = subprocess.run(
        [sys.executable, "-c", _LAUNCH_CHECK],
        env=dict(os.environ, TRITON_INTERPRET="1"),
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0 and "LAUNCH_OK" in done.stdout, (done.stdout[-2000:], done.stderr[-3000:])


# vLLM's modules _launch and _replay import, its five kernels as torch stand-ins written from their source (vLLM's
# input_batch.py / block_table.py at the nightly), reading the pointer tables through the buffers they point at
_LAUNCH_CHECK = textwrap.dedent(
    """
    import copy, sys, types
    import numpy as np
    import torch
    import triton

    PAD = -1
    BUFS = {}  # data_ptr -> tensor, for the stand-ins' pointer tables

    def reg(t):
        BUFS[t.data_ptr()] = t
        return t

    def table(ptrs, g):
        return BUFS[int(ptrs[g].item())]

    class Kernel:
        def __init__(self, fn):
            self.fn = fn
        def __getitem__(self, grid):
            return lambda *a, **k: self.fn(grid, *a, **k)

    def expand(grid, idx, e_idx, e_pos, cu, BLOCK_SIZE):
        for r in range(grid[0]):
            s, n = int(cu[r]), min(int(cu[r + 1] - cu[r]), BLOCK_SIZE)
            e_idx[s:s + n] = idx[r]
            e_pos[s:s + n] = torch.arange(n, dtype=torch.int32)

    def combine(grid, ids, idx, last, qsl, seq_lens, prefill, drafts, stride, cu, logits, NUM_NEW_SAMPLED_TOKENS,
                BLOCK_SIZE):
        for r in range(grid[0]):
            req = int(idx[r])
            s, nl = int(cu[r]), int(cu[r + 1] - cu[r])
            nd, qe = nl - NUM_NEW_SAMPLED_TOKENS, int(qsl[r + 1])
            ls, n = qe - nl, min(nl, BLOCK_SIZE)
            logits[s:s + n] = ls + torch.arange(n)
            sl, pl = int(seq_lens[r]), int(prefill[req])
            if sl <= pl:
                continue
            if NUM_NEW_SAMPLED_TOKENS > 0 and sl - nl >= pl:
                ids[ls] = last.view(-1)[req]
            if nd > 0:
                m = min(nd, BLOCK_SIZE)
                ids[qe - nd:qe - nd + m] = drafts.view(-1)[req * stride:req * stride + m].to(ids.dtype)

    def prepare_pos_seq_lens(idx, qsl, computed, pos, seq_lens):
        R = idx.shape[0]
        for r in range(R):
            nc, s, e = int(computed[int(idx[r])]), int(qsl[r]), int(qsl[r + 1])
            seq_lens[r] = nc + e - s
            pos[s:e] = nc + torch.arange(e - s)
        seq_lens[R:] = 0

    def gather(grid, idx, src_ptrs, dst_ptrs, strides, num_blocks, nb_stride, num_reqs, computed, reach, sizes,
               MASK_SLIDING_WINDOW, BLOCK_SIZE):
        for g in range(grid[0]):
            src, dst = table(src_ptrs, g), table(dst_ptrs, g)
            for row in range(grid[1]):
                if row >= num_reqs:
                    dst[row] = 0
                    continue
                req = int(idx[row])
                nb = int(num_blocks[g, req])
                null = 0
                if MASK_SLIDING_WINDOW and int(reach[g]) > 0:
                    null = max(int(computed[req]) - int(reach[g]), 0) // int(sizes[g])
                keep = torch.arange(nb) >= null
                dst[row, :nb] = torch.where(keep, src[req, :nb], torch.zeros_like(src[req, :nb]))

    def compute_slot_mappings(self, idx, qsl, positions, num_tokens_padded, out=None):
        R = idx.shape[0]
        for g in range(self.num_kv_cache_groups):
            src = table(self.block_table_ptrs, g)
            bs, on = int(self.block_sizes_tensor[g]), bool(self.slot_mapping_enabled[g])
            for r in range(R):
                req, s, e = int(idx[r]), int(qsl[r]), int(qsl[r + 1])
                p = positions[s:e]
                bi = p // bs if on else torch.zeros_like(p)
                bn = src[req, bi].long() if req >= 0 else torch.zeros_like(p)
                slot = bn * bs + p % bs
                self.slot_mappings[g, s:e] = slot if on and req >= 0 else torch.full_like(slot, PAD)
            self.slot_mappings[g, int(qsl[R]):] = PAD
        return self.slot_mappings[:, :num_tokens_padded]

    def async_tensor_h2d(data, device=None, dtype=None, out=None):
        dtype = dtype or (out.dtype if out is not None else None)
        t = torch.from_numpy(data)
        t = t.to(dtype) if dtype is not None else t
        return out.copy_(t) if out is not None else t.clone()

    for name in ("vllm", "vllm.utils", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.backends", "vllm.v1.worker",
                 "vllm.v1.worker.gpu"):
        sys.modules.setdefault(name, types.ModuleType(name))
    mods = {
        "vllm.utils.torch_utils": dict(async_tensor_h2d=async_tensor_h2d),
        "vllm.v1.attention.backends.utils": dict(PAD_SLOT_ID=PAD),
        "vllm.v1.worker.gpu.input_batch": dict(_expand_idx_mapping_kernel=Kernel(expand),
                                              _combine_sampled_and_draft_tokens_kernel=Kernel(combine)),
        "vllm.v1.worker.gpu.block_table": dict(_gather_block_tables_kernel=Kernel(gather)),
    }
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        setattr(sys.modules[name.rsplit(".", 1)[0]], name.rsplit(".", 1)[1], m)

    from aklr.plugins.vllm.models.ergo import input_prep as ip

    ORIG = {ip.prepare_pos_seq_lens: prepare_pos_seq_lens, ip.compute_slot_mappings: compute_slot_mappings}
    ip.original = lambda route, callee=None: ORIG[route]
    MAXR, MAXT, STEPS = 16, 512, 6

    class Tables:
        def __init__(self, rng, sizes, reach, widths):
            G = len(sizes)
            self.num_kv_cache_groups, self.cp_size = G, 1
            self.src = [reg(torch.from_numpy(rng.integers(0, 1 << 20, (MAXR, w), dtype=np.int32))) for w in widths]
            self.input_block_tables = [reg(torch.from_numpy(rng.integers(-5, 5, (MAXR, w), dtype=np.int32)))
                                       for w in widths]
            self.block_table_ptrs = torch.tensor([t.data_ptr() for t in self.src], dtype=torch.uint64)
            self.input_block_table_ptrs = torch.tensor([t.data_ptr() for t in self.input_block_tables],
                                                       dtype=torch.uint64)
            self.block_table_strides = torch.tensor([t.stride(0) for t in self.src], dtype=torch.int64)
            nb = np.stack([rng.integers(0, w + 1, MAXR, dtype=np.int32) for w in widths])  # within a row's width
            self.num_blocks = types.SimpleNamespace(gpu=torch.from_numpy(nb))
            self.sliding_window_reach = torch.tensor(reach, dtype=torch.int32)
            self.has_sliding_window_groups = any(r > 0 for r in reach)
            self.block_sizes_tensor = torch.tensor(sizes, dtype=torch.int32)
            self.slot_mapping_enabled = torch.tensor([True] * (G - 1) + [bool(rng.integers(0, 2))])
            self.slot_mappings = torch.from_numpy(rng.integers(-9, 9, (G, MAXT), dtype=np.int64))
            self._num_dirty_rows = int(rng.integers(0, 6))

    def twin(tables):
        t = copy.copy(tables)
        t.input_block_tables = [reg(x.clone()) for x in tables.input_block_tables]
        t.input_block_table_ptrs = torch.tensor([x.data_ptr() for x in t.input_block_tables], dtype=torch.uint64)
        t.slot_mappings = tables.slot_mappings.clone()
        return t

    def step(rng, R, drafts, tables, bufs, mask_sw, num_new):
        idx_np = rng.permutation(MAXR)[:R].astype(np.int64)
        cu_np = np.zeros(R + 1, dtype=np.int32)
        np.cumsum(np.full(R, drafts + num_new, dtype=np.int32), out=cu_np[1:])
        qsl_np = np.empty(MAXR + 1, dtype=np.int32)
        qsl_np[0] = 0
        np.cumsum(np.full(R, drafts + 1, dtype=np.int32), out=qsl_np[1:R + 1])
        qsl_np[R + 1:] = qsl_np[R]
        kept = ip._Kept(runner=None)
        ip._LOCAL.kept = kept
        idx = ip._async_tensor_h2d(idx_np, device="cpu", dtype=torch.int64)
        cu = ip._async_tensor_h2d(cu_np, device="cpu")
        ip._async_tensor_h2d(qsl_np, out=bufs["qsl"])
        ip.expand_idx_mapping(idx, int(cu_np[-1]), cu, drafts + 1)
        qsl = bufs["qsl"][: R + 1]
        ip.prepare_pos_seq_lens(idx, qsl, bufs["computed"], bufs["pos"], bufs["seq_lens"])
        ip.combine_sampled_and_draft_tokens(bufs["ids"], idx, bufs["last"], qsl, bufs["seq_lens"][:R],
                                            bufs["prefill"], bufs["drafts"], cu, int(cu_np[-1]), num_new)
        kept.phase = "attn"
        ip.gather_block_tables(tables, idx, R + int(rng.integers(0, 3)),
                               num_computed_tokens=bufs["computed"] if mask_sw else None)
        ip.compute_slot_mappings(tables, idx, qsl, bufs["pos"][: int(qsl_np[R])], int(qsl_np[R]))
        ip._LOCAL.kept = None
        return kept

    def outputs(kept, bufs, tables):
        e, c = kept.calls[0][1], kept.calls[2][1]
        out = {"idx": kept.copies[0].dest, "cu": kept.copies[1].dest, "exp_idx": e[3], "exp_pos": e[4],
               "logits": c[8], "slots": tables.slot_mappings}
        out.update({k: bufs[k] for k in ("qsl", "pos", "seq_lens", "ids")})
        out.update({f"bt{g}": t for g, t in enumerate(tables.input_block_tables)})
        return out

    for seed in range(12):
        rng = np.random.default_rng(seed)
        R, drafts, G = int(rng.choice([1, 2, 5])), int(rng.choice([0, 1, 6])), int(rng.choice([1, 3, 4]))
        sizes = [int(x) for x in rng.choice([16, 64, 256], G)]
        reach = [int(x) for x in rng.choice([0, 0, 511], G)]
        mask_sw, num_new = bool(rng.integers(0, 2)), int(rng.choice([0, 1, 1]))
        tables = Tables(rng, sizes, reach, [-(-2100 // b) + 2 + int(rng.integers(0, 3)) for b in sizes])
        bufs = {
            "qsl": torch.from_numpy(rng.integers(-3, 3, MAXR + 1, dtype=np.int32)),
            "computed": torch.from_numpy(rng.integers(0, 2000, MAXR, dtype=np.int32)),
            "pos": torch.from_numpy(rng.integers(-3, 3, MAXT, dtype=np.int64)),
            "seq_lens": torch.from_numpy(rng.integers(-3, 3, MAXR, dtype=np.int32)),
            "ids": torch.from_numpy(rng.integers(-3, 3, MAXT, dtype=np.int32)),
            "last": torch.from_numpy(rng.integers(0, 262144, (MAXR, 1), dtype=np.int64)),
            "drafts": torch.from_numpy(rng.integers(0, 262144, (MAXR, STEPS), dtype=np.int64)),
        }
        # prompts ending before this step's logit rows, among them, or past the step (vLLM writes no token then)
        bufs["prefill"] = bufs["computed"] + torch.from_numpy(rng.integers(-10, 9, MAXR, dtype=np.int32))
        theirs_tables, theirs_bufs = twin(tables), {k: v.clone() for k, v in bufs.items()}
        ours = step(np.random.default_rng(100 + seed), R, drafts, tables, bufs, mask_sw, num_new)
        theirs = step(np.random.default_rng(100 + seed), R, drafts, theirs_tables, theirs_bufs, mask_sw, num_new)
        assert ip._launch(ours)
        ip._replay(theirs)
        a, b = outputs(ours, bufs, tables), outputs(theirs, theirs_bufs, theirs_tables)
        for k in a:
            assert a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]), (seed, k, a[k], b[k])
    print("LAUNCH_OK")
    """
)


@pytest.mark.parametrize("groups, mask", [(3, False), (4, True)])
def test_the_launch_compiles_for_gfx950(groups, mask):
    """Triton's front end types a kernel's branches as the interpreter does not (a name each branch gives another
    type fails only here): the kernel through it for MI355X, as the launch types its arguments."""
    import inspect

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    fn = input_prep._prep_kernel
    names = list(inspect.signature(fn.fn).parameters)
    i64 = {"words_ptr", "idx_ptr", "pos_ptr", "last_sampled_ptr", "draft_tokens_ptr", "logits_indices_ptr",
           "expanded_idx_ptr", "table_strides_ptr", "slot_ptr"}  # fmt: skip
    consts = dict(GROUPS=groups, NUM_NEW=1, COMBINE_BLOCK=8, EXPAND_BLOCK=8, MASK_SLIDING_WINDOW=mask, PAD_ID=-1,
                  BLOCK=1024)  # fmt: skip
    sig = {}
    for n in names:
        if n in consts:
            sig[n] = "constexpr"
        elif n in ("src_tables_ptr", "dst_tables_ptr"):
            sig[n] = "*u64"
        elif n == "mapping_enabled_ptr":
            sig[n] = "*i1"
        elif n.endswith("_ptr"):
            sig[n] = "*i64" if n in i64 else "*i32"
        else:
            sig[n] = "i32"
    src = ASTSource(fn=fn, signature=sig, constexprs={(names.index(k),): v for k, v in consts.items()})
    try:
        compiled = triton.compile(src, target=GPUTarget("hip", "gfx950", 64))
    except Exception as e:
        if "CompilationError" in type(e).__name__:
            raise
        pytest.skip(f"no HIP backend to compile with here: {type(e).__name__}")
    assert "ttir" in compiled.asm
