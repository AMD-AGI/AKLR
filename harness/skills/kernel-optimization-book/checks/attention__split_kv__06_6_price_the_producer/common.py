"""Shared by the checks of this order: the delivered FlyDSL sparse-MLA decode (DSA, GLM-5.2 one rank: 16 heads,
top-k 2048, fp8 576 B KV rows; 3011c94c2580ea38) at any token count, its variants, a plain Triton gather, the
billed bytes of a call."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
SRC = ("/exp/aklr/aklr/plugins/sglang/layers/sparse_mla/impls/flydsl/sparse_mla_verify_triton_n_heads16_kv_dim576_"
       "topk2048/3011c94c2580ea38.json")
NH, D, DV, TOPK = 16, 576, 512, 2048


def n_slots(n):
    return max(65536, 2048 * n)  # the delivered workloads' pool: 65536 rows up to 32 tokens, 2048 per token above


def task(tokens):
    """The op's task at these token counts, with the delivered workloads' scalars (schema_text drops them)."""
    raw = json.loads(Path(SRC).read_text())
    raw["workloads"] = [{"axes": {"n_tokens": n, "n_slots": n_slots(n)}, "scalars": {"sm_scale": 0.0625}}
                        for n in tokens]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)  # kb.schema_text's path, keeping the scalars
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return kb.Task(contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text())


def case_of(t, n):
    return next(c for c in t.cases if c.split(",")[0] == f"n_tokens={n}")


def arm(name):
    return kb.load_impl(SRC) if name == "delivered" else kb.load_dir(HERE / name)


def splits(n):
    """The delivered kernel's top-k splits per token (its _config)."""
    return 16 if n <= 8 else 8 if n <= 32 else 4 if n <= 64 else 2 if n <= 128 else 1


def billed_bytes(n):
    """E25's bill: KV rows at 5 x 128 B (a 576 B row touches 5 lines), Q, and the partial write-back (bf16
    partials written and read back once when the top-k is split; the bf16 output otherwise)."""
    kv = n * TOPK * 5 * 128
    q = n * NH * D
    s = splits(n)
    out = n * NH * DV * 2 * (2 * s + 1 if s > 1 else 1)
    return kv + q + out


def fit(xs, ys):
    """Least squares y = a + b x: (a, b)."""
    k = len(xs)
    mx, my = sum(xs) / k, sum(ys) / k
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def place(n, **extra):
    base = {"op": "sparse_mla_decode", "kernel": "flydsl 3011c94c", "n_heads": NH, "topk": TOPK, "kv_row_bytes": D,
            "n_tokens": n}
    if isinstance(n, int):
        base.update(n_slots=n_slots(n), splits=splits(n))
    return {**base, **extra}
