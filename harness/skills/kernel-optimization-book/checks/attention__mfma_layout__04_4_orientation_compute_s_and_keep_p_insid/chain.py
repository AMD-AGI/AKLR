"""Two Triton forms of one attention tile loop (QK, P = exp2(S - m) with a running row max, O += P.V), bf16, no mask.
'S' form: S = Q.K^T [q, kv], O += P.V with P as the A operand: the contraction index of P.V (kv) is S's column.
'ST' form: S^T = K.Q^T [kv, q], row max over axis 0, O += trans(P^T).V: the contraction index (kv) is S^T's row.
Triton's AMD backend picks the MFMA layout of each dot; which of the two keeps P in the lane is read from the ISA."""
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(Q, K, V, O, sm, N, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, TRANSPOSED: tl.constexpr,
         SOFTMAX: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh.to(tl.int64) * N * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for start in range(0, N, BN):
        offs_n = start + tl.arange(0, BN)
        k = tl.load(K + base + offs_n[:, None] * D + offs_d[None, :])
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :])
        if not SOFTMAX:
            # no row statistics: P = exp2(S*sm - 4); only P's layout differs between the two forms
            if TRANSPOSED:
                p = tl.trans(tl.math.exp2(tl.dot(k, tl.trans(q)) * sm - 4.0)).to(tl.bfloat16)
            else:
                p = tl.math.exp2(tl.dot(q, tl.trans(k)) * sm - 4.0).to(tl.bfloat16)
            acc = acc + tl.dot(p, v)
        elif TRANSPOSED:
            st = tl.dot(k, tl.trans(q)) * sm                      # [BN, BM]
            m_new = tl.maximum(m_i, tl.max(st, 0))
            pt = tl.math.exp2(st - m_new[None, :])
            alpha = tl.math.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(pt, 0)
            p = tl.trans(pt).to(tl.bfloat16)                      # [BM, BN]
        else:
            s = tl.dot(q, tl.trans(k)) * sm                       # [BM, BN]
            m_new = tl.maximum(m_i, tl.max(s, 1))
            pf = tl.math.exp2(s - m_new[:, None])
            alpha = tl.math.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(pf, 1)
            p = pf.to(tl.bfloat16)
        if SOFTMAX:
            acc = acc * alpha[:, None] + tl.dot(p, v)
            m_i = m_new
    if SOFTMAX:
        acc = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.bfloat16))


def launch(q, k, v, o, transposed, softmax=True, BM=128, BN=64, num_warps=4, num_stages=2):
    bh, n, d = q.shape
    sm = (d ** -0.5) * 1.4426950408889634
    return _fwd[(n // BM, bh)](q, k, v, o, sm, n, D=d, BM=BM, BN=BN, TRANSPOSED=transposed, SOFTMAX=softmax,
                               num_warps=num_warps, num_stages=num_stages)


def isa_counts(compiled):
    asm = compiled.asm["amdgcn"]
    lines = [l.strip() for l in asm.splitlines()]
    def c(p):
        return sum(1 for l in lines if l.startswith(p))
    return {"ds_write": c("ds_write"), "ds_read": c("ds_read"), "ds_read_tr": c("ds_read_b64_tr"),
            "permlane": sum(1 for l in lines if "permlane" in l), "ds_bpermute": c("ds_bpermute"),
            "mfma": sum(1 for l in lines if l.startswith("v_mfma")),
            "vgpr": int(getattr(compiled, "n_regs", -1)),
            "spill": int(getattr(compiled, "n_spills", -1)),
            "lds": int(getattr(compiled.metadata, "shared", -1))}


def reference(q, k, v, softmax=True):
    import torch
    if softmax:
        return torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    sm = (q.shape[-1] ** -0.5) * 1.4426950408889634
    return torch.exp2(q.float() @ k.float().transpose(1, 2) * sm - 4.0) @ v.float()
