"""A probe of list scheduling, not the op: the v3group kernel (below) with a tent of key walks. Group ``j`` of
``n`` reads only the last ``128 * min(j + 1, n - j)`` keys up to its block's end, causal aligned at the end, so
the walks run 1 tile at the ends and n/2 in the middle, the unimodal profile of a rectangular causal cell with a
finite window. Every order computes the same groups (bit-identical outputs).

Causal attention of one sequence on aiter's gfx950 assembly forward (``fmha_v3_varlen_fwd``) in group mode,
one group per 128-row Q block, as the delivered ``mla_prefill_varlen`` kernel's middle path does (without its
pairing of short blocks): group ``g`` holds block ``j``'s queries over keys ``[0, end of block)``, causal aligned
at the end. Each group is one workgroup per head, and the group is the grid's slowest axis, so the order of the
groups is the dispatch order. ``make_run(order)``:

- ``"desc"``: longest walk first (LPT), the delivered order;
- ``"asc"``: shortest first, the sequence's natural block order;
- ``"mid"``: middle-out, ``i -> mid +- i/2``.

Every order computes the same groups, so the outputs are bit-identical.
"""

import functools

import torch

_BLOCK = 128


def _order(n, order):
    idx = list(range(n))
    if order == "desc":
        return idx[::-1]
    if order == "asc":
        return idx
    if order == "mid":
        return _midout(n)
    raise ValueError(order)


def _midout(n):
    mid, out = (n - 1) // 2, []
    for i in range(n):
        j = mid + ((i + 1) // 2 if i % 2 else -(i // 2))
        out.append(j)
    seen = set(out)
    assert len(seen) == n and min(out) >= 0 and max(out) < n, (n, out)
    return out


@functools.lru_cache(maxsize=64)
def _plan(n_q, order, device):
    n_blocks = -(-n_q // _BLOCK)
    bounds = [min(_BLOCK * i, n_q) for i in range(n_blocks + 1)]
    walks = [_BLOCK * min(j + 1, n_blocks - j) for j in range(n_blocks)]
    groups = [(bounds[j], bounds[j + 1]) for j in _order(n_blocks, order)]
    starts = [bounds[j + 1] - min(walks[j], bounds[j + 1]) for j in _order(n_blocks, order)]
    seqstart_q, seqstart_k = [0], [0]
    for (r0, r1), k0 in zip(groups, starts):
        seqstart_q.append(seqstart_q[-1] + r1 - r0)
        seqstart_k.append(seqstart_k[-1] + r1 - k0)
    as_tensor = functools.partial(torch.tensor, dtype=torch.int32, device=device)
    return (
        as_tensor(seqstart_q),
        as_tensor(seqstart_k),
        as_tensor([r0 for r0, _ in groups] + [n_q]),
        as_tensor(starts + [n_q]),
        max(r1 - r0 for r0, r1 in groups),
    )


def walks(n_q):
    """Each 128-row block's (first key, end key) under the tent."""
    n_blocks = -(-n_q // _BLOCK)
    ends = [min(_BLOCK * (j + 1), n_q) for j in range(n_blocks)]
    return [(e - min(_BLOCK * min(j + 1, n_blocks - j), e), e) for j, e in enumerate(ends)]


def make_run(order):
    def run(*, q, k, v, cu_seqlens_q, qkv_fp8, cu_seqlens_k, sm_scale, output):
        from aiter.ops.mha import fmha_v3_varlen_fwd

        n_q = q.shape[0]
        assert cu_seqlens_k is None and cu_seqlens_q.shape[0] == 2
        seqstart_q, seqstart_k, pad_q, pad_k, max_q = _plan(n_q, order, q.device)
        fmha_v3_varlen_fwd(
            q, k, v, seqstart_q, seqstart_k, max_q, n_q, 0, 0.0, float(sm_scale), 0.0, False, True, -1, 0,
            False, False, 1, out=output, cu_seqlens_q_padded=pad_q, cu_seqlens_k_padded=pad_k,
        )  # fmt: skip

    return run


run = make_run("desc")
