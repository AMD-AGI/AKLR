"""aiter's fused_moe as the baseline runs it, with the cache policy of each stage's weight loads forced.

``make(w2_nt=..., w1_nt=...)`` returns a ``run`` for kbcheck: the tuned row aiter picks for the call is kept, and
only the non-temporal flag in its kernel names is set or cleared (None keeps the row's own choice):
  - stage 2, a ``flydsl_moe2_layout_*`` row (aiter's v2 GEMM2, ``mxmoe_gemm_v2.py``): the ``_nt`` token, which
    that builder turns into ``BufferCopy128b(2 if use_nt else 0)`` on the w2 loads;
  - stage 1, a ``flydsl_mxmoe_g1_*`` row: its ``_nt`` token; a ``flydsl_moe1_*`` row: ``_bnt0`` (cached) or no
    token (b_nt 2, non-temporal).
``last_names`` records the kernel names the last call ran, so a check can say what it measured.
"""

import dataclasses
import functools
import re

_S2 = re.compile(r"(_(?:atomic|reduce|scatter)(?:_persist)?)(_nt)?")

last_names = {}


def _w2(name, nt):
    if nt is None or not name.startswith("flydsl_moe2_layout_"):
        return name
    return _S2.sub(lambda m: m.group(1) + ("_nt" if nt else ""), name, count=1)


def _w1(name, nt):
    if nt is None:
        return name
    if name.startswith("flydsl_mxmoe_g1_"):
        toks = [t for t in name.split("_") if t.lower() != "nt"]
        if nt:
            # after the tile token, where aiter's own names put it
            i = next(i for i, t in enumerate(toks) if re.fullmatch(r"\d+x\d+x\d+", t))
            toks.insert(i + 1 + (toks[i + 1] == "f16in"), "nt")
        return "_".join(toks)
    if name.startswith("flydsl_moe1_"):
        toks = [t for t in name.split("_") if not re.fullmatch(r"bnt\d", t)]
        if not nt:
            i = max(i for i, t in enumerate(toks) if re.fullmatch(r"t\d+x\d+x\d+|w\d|kb\d+", t))
            toks.insert(i + 1, "bnt0")
        return "_".join(toks)
    return name


def _swap(meta, w1_nt, w2_nt):
    out = meta
    for stage, fix in (("stage1", lambda n: _w1(n, w1_nt)), ("stage2", lambda n: _w2(n, w2_nt))):
        part = getattr(out, stage)
        if not isinstance(part, functools.partial):
            continue
        kw = dict(part.keywords)
        for key in ("kernelName1", "kernelName2", "kernelName"):
            if key in kw and isinstance(kw[key], str):
                kw[key] = fix(kw[key])
                last_names[stage] = kw[key]
        out = dataclasses.replace(out, **{stage: functools.partial(part.func, *part.args, **kw)})
    return out


def make(w2_nt=None, w1_nt=None):
    def run(*, hidden_states, w1, w2, topk_weights, topk_ids, w1_scale=None, w2_scale=None, activation="silu",
            quant_type="no", doweight_stage1=False, gate_mode="separated", expert_mask=None, beta=None,
            linear_beta=None, swiglu_limit=None, out_dtype=None, out=None, **_):
        from aiter import ActivationType, QuantType
        import aiter.fused_moe as fm

        act = {m.name.lower(): m for m in ActivationType.__members__.values()}[activation]
        qt = {m.name.lower(): m for m in QuantType.__members__.values()}[quant_type]
        # fused_moe_ is a torch custom op (no Python callable passes through it): its metadata lookup, a module
        # global, is wrapped for the duration of the call instead
        original = fm.get_2stage_cfgs
        fm.get_2stage_cfgs = lambda *a, **k: _swap(original(*a, **k), w1_nt, w2_nt)
        try:
            fm.fused_moe(
                hidden_states, w1, w2, topk_weights, topk_ids, expert_mask=expert_mask, activation=act,
                quant_type=qt, doweight_stage1=doweight_stage1, w1_scale=w1_scale, w2_scale=w2_scale,
                dtype=out_dtype, swiglu_limit=swiglu_limit, beta=beta, linear_beta=linear_beta,
                gate_mode=gate_mode, output=out,
            )
        finally:
            fm.get_2stage_cfgs = original
        return out

    return run
