"""Shared arms for the checks of moe/grouped_sorted_tokens.md section 2.

The kernel under test is the delivered Kimi-K3 fused MoE (SiTUv2, fp8 activations x MXFP4 weights, 896 experts,
top-16, model dim 3584) on aiter's FlyDSL two-stage path, unpacked from its AKLR definition at run time. Its
``forward`` is re-stated here step by step so that stage 1 and stage 2 can be called alone on the buffers of one
sort, with the knobs the statements are about: stage-1 ``xcd_swizzle`` (the XCD remap), stage-2 ``persist``, the
experts the sort is sized for. A variant of the package is made by a text patch of one of its files.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

DELIVERED = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_situv2_act_quant8_gate_up_interleaved_"
             "model_dim3584_n_experts896_topk16_inter_dim384/cd34c815d08c302d.json")

# aiter's own stage-1 XCD remap (the installed aiter's mixed_moe_gemm_2stage_common.py): a split of the padded
# bound grid_x * grid_y into num_workgroups // 8 per XCD, before the validity test. The delivered package instead
# deals a bijection over the M-blocks the sort filled (num_valid_ids). This patch puts aiter's form back.
_BIJECTION = """                nwv = grid_x * valid_y
                num_xcds_idx = arith.constant(num_xcds, index=True)
                q_x = nwv // num_xcds_idx
                r_x = nwv % num_xcds_idx
                xcd_i = linear_id % num_xcds_idx
                loc_i = linear_id // num_xcds_idx
                min_xr = arith.select(
                    arith.cmpi(CmpIPredicate.ult, xcd_i, r_x), xcd_i, r_x
                )
                workgroup_id = xcd_i * q_x + min_xr + loc_i
                in_valid = arith.cmpi(CmpIPredicate.ult, linear_id, nwv)
"""
_PADDED = """                valid_y = grid_y
                nwv = grid_x * grid_y
                num_xcds_idx = arith.constant(num_xcds, index=True)
                q_x = nwv // num_xcds_idx
                xcd_i = linear_id % num_xcds_idx
                loc_i = linear_id // num_xcds_idx
                workgroup_id = xcd_i * q_x + loc_i
                in_valid = arith.cmpi(CmpIPredicate.ult, linear_id, nwv)
"""
_STAGE1_TAG = 'xcd_tag = f"_xcd{xcd_swizzle}" if xcd_swizzle > 0 else ""'


def _package(patches=None):
    folder = Path(tempfile.mkdtemp(prefix="kb_moe_"))
    kb.unpack_impl(DELIVERED, folder)
    for name, pairs in (patches or {}).items():
        text = (folder / name).read_text()
        for old, new, count in pairs:
            assert text.count(old) == count, (name, old[:60], text.count(old))
            text = text.replace(old, new)
        (folder / name).write_text(text)
    kernel = kb.load_dir(folder)
    pkg = kernel.__name__.rsplit(".", 1)[0]
    return {"kernel": kernel, "mk": sys.modules[pkg + ".moe_kernels"],
            "disp": sys.modules[pkg + ".mxmoe_dispatcher"], "sorting": sys.modules[pkg + ".moe_sorting"]}


def delivered():
    return _package()


def padded_remap():
    """The delivered package with aiter's stage-1 XCD remap over the padded bound (its own symbol name, so no
    build cache is shared with the delivered one)."""
    return _package({"mixed_moe_gemm_2stage_common.py": [
        (_BIJECTION, _PADDED, 1),
        (_STAGE1_TAG, 'xcd_tag = f"_xcdpad{xcd_swizzle}" if xcd_swizzle > 0 else ""', 2),
    ]})


def _schema(raw, tokens):
    """kb.schema_text with the workloads' SiTUv2 scalars kept (kb.schema_text drops them)."""
    raw = json.loads(json.dumps(raw))
    raw["workloads"] = [{"axes": {"n_tokens": t}, "scalars": {"beta": 4.0, "linear_beta": 25.0}} for t in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def tp_task(tokens):
    """The delivered schema (896 local experts, inter 384, no mask) at these token counts."""
    return _schema(json.loads(Path(DELIVERED).read_text()), tokens)


def ep_task(tokens, local=112, global_experts=896, inter=3072):
    """The same op under expert parallelism: ``local`` of ``global_experts`` experts on this rank, inter 3072 (EP
    without TP, the shape of the evidence), a mask of global_experts + 1 (aiter's extra slot)."""
    raw = json.loads(Path(DELIVERED).read_text())
    raw["axes"]["global_experts"] = {"type": "const", "value": global_experts + 1, "description": "EP group"}
    raw["axes"]["n_experts"]["value"] = local
    raw["axes"]["inter_dim"]["value"] = inter
    raw["axes"]["gate_up_rows"]["value"] = 2 * inter
    raw["axes"]["inter_blocks"]["value"] = inter // 32
    raw["attrs"]["has_expert_mask"] = True
    raw["inputs"]["expert_mask"] = {"shape": ["global_experts"], "dtype": "int32",
                                    "distribution": {"kind": "expert_mask", "local_experts": local},
                                    "description": "1 for the experts this rank holds"}
    return _schema(raw, tokens)


def localize(call):
    """The call with topk_ids remapped to the local experts (outside any timed window) and a mask of local + 1
    (the last slot is the discard for routes to other ranks): the sort is then sized by the local experts."""
    import torch

    mask = call["expert_mask"]
    local = int(mask.sum())
    table = torch.full((mask.numel(),), local, dtype=torch.int32, device=mask.device)
    on = mask.nonzero().flatten()
    table[on] = torch.arange(on.numel(), dtype=torch.int32, device=mask.device)
    out = dict(call)
    out["topk_ids"] = table[call["topk_ids"].long()].to(torch.int32)
    m = torch.zeros(local + 1, dtype=torch.int32, device=mask.device)
    m[:local] = 1
    out["expert_mask"] = m
    return out


class Staged:
    """One call of the delivered forward cut into its launches: the sort and quantization run once here, then
    ``stage1(**knobs)`` and ``stage2(persist=...)`` re-run one stage alone on those buffers."""

    def __init__(self, pkg, call, plan=None, run_stage1=True):
        import torch

        self.pkg, self.torch = pkg, torch
        k = pkg["kernel"]
        x, w1, w2 = call["hidden_states"], call["w1"], call["w2"]
        self.call = call
        tokens, dim = x.shape
        inter = w1.shape[1] // 2
        topk = call["topk_ids"].shape[1]
        mask = call.get("expert_mask")
        n_experts = mask.shape[0] if mask is not None else w1.shape[0]
        self.plan = plan or k._plan(tokens, inter)
        block_m, s1, s2 = self.plan
        dev = x.device
        padded = call["topk_ids"].numel() + n_experts * block_m - topk
        self.padded = padded
        self.sorted_ids = torch.empty(padded, dtype=torch.int32, device=dev)
        self.sorted_weights = torch.empty(padded, dtype=torch.float32, device=dev)
        self.sorted_expert_ids = torch.empty(-(-padded // block_m), dtype=torch.int32, device=dev)
        self.num_valid_ids = torch.empty(2, dtype=torch.int32, device=dev)
        self.out = call["out"]
        q, token_scale = k._token_quant_buffers(x)
        a1_scale_u8 = k._sorted_scale_buffer(x, padded)
        quantized = pkg["sorting"].flydsl_moe_sorting_fwd(
            call["topk_ids"], call["topk_weights"], self.sorted_ids, self.sorted_weights, self.sorted_expert_ids,
            self.num_valid_ids, self.out, n_experts, block_m, mask, None,
            quant=(x, q, token_scale, a1_scale_u8))
        a1, a1_scale = k._quantize_tokens(x, q, token_scale, a1_scale_u8, quantized, self.sorted_ids,
                                          self.num_valid_ids)
        self.common1 = dict(
            a=a1, w1=w1, sorted_token_ids=self.sorted_ids, sorted_expert_ids=self.sorted_expert_ids,
            num_valid_ids=self.num_valid_ids, topk=topk, a_dtype="fp8", b_dtype="fp4", act="situv2",
            situ_beta=float(call["beta"]), situ_linear_beta=float(call["linear_beta"]), w1_scale=call["w1_scale"],
            a1_scale=a1_scale, sorted_weights=None, use_async_copy=True, k_batch=1, gate_mode="interleave",
            topk_ids=call["topk_ids"])
        self.s1 = dict(s1)
        self.tokens, self.dim, self.inter, self.topk = tokens, dim, inter, topk
        if run_stage1:
            self.inter_q, self.inter_scale = self.stage1()
        torch.cuda.synchronize()

    def stage1(self, **knobs):
        s1 = {**self.s1, **knobs}
        return self.pkg["mk"].flydsl_moe_stage1(out=None, out_dtype="fp8", v2_output_layout=True,
                                                **self.common1, **s1)

    def stage2(self, persist=False, out=None):
        _, _, s2 = self.plan
        assert s2["epilog"] == "atomic", s2
        out = self.out if out is None else out
        self.pkg["disp"].mxfp4_moe_gemm2(
            inter_sorted_quant=self.inter_q.view(self.torch.uint8),
            inter_sorted_shuffled_scale=self.inter_scale.view(self.torch.uint8),
            w2_u8=self.call["w2"].view(self.torch.uint8), w2_scale_u8=self.call["w2_scale"].view(self.torch.uint8),
            sorted_expert_ids=self.sorted_expert_ids, cumsum_tensor=self.num_valid_ids,
            sorted_token_ids=self.sorted_ids, sorted_weights=self.sorted_weights, out=out,
            M_logical=self.tokens, max_sorted=self.inter_q.shape[0], NE=self.call["w2"].shape[0],
            D_HIDDEN=self.dim, D_INTER=self.inter, topk=self.topk, BM=s2["BM"], BN=s2["BN"], BK=s2["BK"],
            use_nt=s2["use_nt"], a_dtype="fp8", b_dtype="fp4", epilog="atomic", SBM=s2["SBM"], persist=persist,
            g2_spart=s2["spart"], out_dtype="bf16")
        return out


def same(a, b):
    """Largest absolute difference and SNR (dB) of b against a."""
    import math

    a, b = a.double().flatten(), b.double().flatten()
    d = (a - b)
    noise, signal = float((d * d).sum()), float((a * a).sum())
    return {"max_abs_diff": float(d.abs().max()), "snr_db": math.inf if noise == 0 else 10 * math.log10(signal / noise)}


# M-fastest stage-1 dispatch (order 09_verify): xcd_swizzle == -2 re-reads the dispatch id L = m * grid_x + n (the
# hardware order, N-fastest) as L = n * grid_y + m, so consecutive workgroups walk the M-blocks of one N tile.
_STAGE1_XCD = """            by = gpu.block_id("x")
            bx_persist = gpu.block_id("y")

            if const_expr(xcd_swizzle > 0):
                num_xcds = 8
"""
_MFAST = """            if const_expr(xcd_swizzle == -2):
                one = arith.constant(1, index=True)
                tile_n_idx = arith.constant(tile_n, index=True)
                inter_pad_idx = arith.constant(2 * inter_dim_pad, index=True)
                if const_expr(mock_gate_only or gate_up_interleave):
                    grid_x = (n_in - inter_pad_idx + tile_n_idx - one) // tile_n_idx
                else:
                    two = arith.constant(2, index=True)
                    grid_x = (
                        (n_in - inter_pad_idx + two * tile_n_idx - one)
                        // tile_n_idx
                        // two
                    )
                persist_m_idx = arith.constant(persist_m, index=True)
                grid_y = (size_expert_ids_in + persist_m_idx - one) // persist_m_idx
                linear_id = bx_persist * grid_x + by
                bx_persist = linear_id % grid_y
                by = linear_id // grid_y

"""


def mfast():
    """The delivered package with an M-fastest stage-1 dispatch at xcd_swizzle -2 (own symbol name)."""
    return _package({"mixed_moe_gemm_2stage_common.py": [
        (_STAGE1_XCD, _STAGE1_XCD.split("\n\n")[0] + "\n\n" + _MFAST + _STAGE1_XCD.split("\n\n")[1], 1),
        (_STAGE1_TAG, 'xcd_tag = f"_xcd{xcd_swizzle}" if xcd_swizzle > 0 else ("_mfast" if xcd_swizzle == -2 '
                      'else "")', 2),
    ]})
