"""aiter's fused_moe as the baseline runs it, its mixed fp4 stage 2 (``flydsl_moe2_a*_wfp4_*`` rows, built by
``compile_mixed_moe_gemm2_common``) compiled from a copy that honours ``b_nt`` (see make_patched.py).

``make(shipped=True)`` runs aiter's own builder (``b_nt`` dropped: w2 loaded cached whatever the row says).
``make(**force)`` builds stage 2 from the copy with the row's compile arguments overridden by ``force``:
``b_nt`` (cache modifier of the w2 loads: 0 cached, 1 sc0/GLC, 2 non-temporal), ``bscale_cache`` (the w2-scale
loads), ``persist_m`` (M-blocks one workgroup walks), ``xcd_swizzle`` (aiter's grouped XCD remap, group size), ``block_policy`` (1: w2 cached on M-blocks with a
same-expert neighbour, ``b_nt`` on the others; 2: a timing probe that skips those blocks; make_patched.py).
``rows={padded_tokens: (block_m, kernelName1, kernelName2)}`` replaces aiter's tuned row at those token counts
(a one-row config file handed to ``get_2stage_cfgs``), to run the mixed stage 2 at a shape whose own rows use
another stage 2. ``last_compile`` holds the stage-2 compile arguments of the last call.
"""

import functools
import importlib.util
import sys
import tempfile
from pathlib import Path

_NAME = "aiter.ops.flydsl.kernels._kb_mixed_moe_gemm_2stage_common"
last_compile = {}


@functools.cache
def _patched():
    import aiter.ops.flydsl.kernels  # noqa: F401  the package the copy's relative imports resolve in

    spec = importlib.util.spec_from_file_location(_NAME, Path(__file__).with_name("mixed_moe_gemm_2stage_common_kb.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[_NAME] = module
    spec.loader.exec_module(module)
    return module


@functools.cache
def _compile_patched(**kwargs):
    return _patched().compile_mixed_moe_gemm2_common(**kwargs)


_HEADER = ("gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,"
           "doweight_stage1,shared_expert_id,hidden_pad,intermediate_pad,gate_mode,block_m,ksplit,us1,kernelName1,"
           "err1,us2,kernelName2,err2,us,run_1stage,xbf16,flat,tflops,bw,_tag")


@functools.cache
def _config_file(key, block_m, kn1, kn2):
    # with a config file aiter keys a row by four more columns (its dedicated-file form)
    path = Path(tempfile.mkdtemp(prefix="kb_fmoe_cfg_")) / "tuned_fmoe.csv"
    path.write_text(_HEADER + "\n" + ",".join(map(str, key)) + f",{block_m},0,0,{kn1},0%,0,{kn2},0%,0,0,0,0,0,0,\n")
    return str(path)


def _with_rows(original, rows):
    import inspect

    from aiter.fused_moe import GateMode
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    signature = inspect.signature(original.__wrapped__)

    def get_2stage_cfgs(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        if a["token"] in rows and a["config_file"] is None:
            block_m, kn1, kn2 = rows[a["token"]]
            key = (get_gfx_runtime(), get_cu_num(), a["token"], a["model_dim"], a["inter_dim"], a["expert"], a["topk"],
                   a["activation"], a["dtype"], a["q_dtype_a"], a["q_dtype_w"], a["q_type"], int(a["use_g1u1"]),
                   int(a["doweight_stage1"]), a["expert"] - 1, a["hidden_pad"], a["intermediate_pad"],
                   GateMode(a["gate_mode"]))
            kwargs = dict(a)
            kwargs["config_file"] = _config_file(key, block_m, kn1, kn2)
            return original(**kwargs)
        return original(*args, **kwargs)

    return get_2stage_cfgs


def make(shipped=False, rows=None, **force):
    def run(*, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale=None, w2_scale=None, activation="silu",
            quant_type="no", doweight_stage1=False, gate_mode="separated", expert_mask=None, beta=None,
            linear_beta=None, swiglu_limit=None, out_dtype=None, out=None, **_):
        from aiter import ActivationType, QuantType
        import aiter.fused_moe as fm
        import aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage as mixed

        original = mixed.compile_mixed_moe_gemm2

        def compile_stage2(**kwargs):
            last_compile.clear()
            if shipped:
                last_compile.update(kwargs, builder="aiter")
                return original(**kwargs)
            kwargs = {**kwargs, **force}
            last_compile.update(kwargs, builder="kb copy")
            return _compile_patched(**kwargs)

        act = {m.name.lower(): m for m in ActivationType.__members__.values()}[activation]
        qt = {m.name.lower(): m for m in QuantType.__members__.values()}[quant_type]
        mixed.compile_mixed_moe_gemm2 = compile_stage2
        cfgs = fm.get_2stage_cfgs
        if rows:
            fm.get_2stage_cfgs = _with_rows(cfgs, rows)
        try:
            fm.fused_moe(
                hidden_states, w1, w2, topk_weights, topk_ids, expert_mask=expert_mask, activation=act,
                quant_type=qt, doweight_stage1=doweight_stage1, w1_scale=w1_scale, w2_scale=w2_scale,
                dtype=out_dtype, swiglu_limit=swiglu_limit, beta=beta, linear_beta=linear_beta,
                gate_mode=gate_mode, output=out,
            )
        finally:
            mixed.compile_mixed_moe_gemm2 = original
            fm.get_2stage_cfgs = cfgs
        return out

    return run
