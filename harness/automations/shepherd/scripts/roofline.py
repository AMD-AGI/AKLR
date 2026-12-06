"""The least time one call of a schema can take on the GPU, from the schema file alone.

The formulas and rates are the shepherd's own, to rank candidates; AKLR does not read them.
"""

import math
from dataclasses import dataclass, field
from typing import NamedTuple

BITS = {
    "bfloat16": 16,
    "float16": 16,
    "float32": 32,
    "float4_e2m1": 4,
    "float8_e4m3fn": 8,
    "float8_e5m2": 8,
    "float8_e8m0": 8,
    "int8": 8,
    "uint8": 8,
    "int32": 32,
    "int64": 64,
}
GEMM = frozenset({"gemm", "gemm_a8w8", "gemm_a8w8_blockwise_scaled", "gemm_a4w4_mxfp4", "bmm"})
MEMORY_BOUND = frozenset(
    {"rms_norm", "add_rms_norm", "per_group_quant_fp8", "per_group_quant_mxfp8", "biased_grouped_topk"}
)


class Cost(NamedTuple):
    """The least work of one call: matrix-core operations, and bytes between memory and chip."""

    flops: int
    bytes_moved: int
    flops_dtype: str | None

    @classmethod
    def of(cls, schema, axes):
        """One call of the schema file's json ``schema`` at a workload's ``axes``. ``ValueError`` for a
        contract with matrix math and no formula here, or a file this cannot read."""
        contract = str(schema.get("contract_id")).split("@")[0]
        try:
            symbols = {
                **{name: axis.get("value") for name, axis in schema["axes"].items()},
                **axes,
                **schema["attrs"],
            }
            tensors = {
                name: arg
                for name, arg in {**schema["inputs"], **schema["outputs"]}.items()
                if arg["shape"] is not None
            }
            (variant,) = schema["layout_variants"]["by_name"].values()
            tensor_bytes = {}
            for name, tensor in tensors.items():
                shape = [d if isinstance(d, int) else symbols[d] for d in tensor["shape"]]
                if variant.get("layouts", {}).get(name, {}).get("kind") == "gate_up_interleaved_scales":
                    shape[-1] = -(-shape[-1] // 8) * 8
                tensor_bytes[name] = math.prod(shape) * BITS[tensor["dtype"]] // 8
            moved = sum(tensor_bytes.values())
            if contract in GEMM:
                flops = 2 * symbols.get("batch", 1) * symbols["m"] * symbols["n"] * symbols["k"]
                return cls(flops, moved, tensors["a"]["dtype"])
            if contract == "fused_moe":
                n_tokens, topk, n_experts = (symbols[a] for a in ("n_tokens", "topk", "n_experts"))
                pool = symbols["global_experts"] if symbols["has_expert_mask"] else n_experts
                reached = 1 - (1 - topk / pool) ** n_tokens
                weights = sum(tensor_bytes[w] for w in ("w1", "w2", "w1_scale", "w2_scale"))
                routes = n_tokens * topk * n_experts / pool
                flops = round(
                    2 * routes * symbols["model_dim"] * (symbols["gate_up_rows"] + symbols["inter_dim"])
                )
                if symbols["gate_mode"] == "interleave" or symbols["act_quant"] == 8:
                    dtype = "float8_e4m3fn"
                else:
                    dtype = (
                        "bfloat16" if symbols["activation"] == "swiglu" and n_tokens < 256 else "float4_e2m1"
                    )
                return cls(flops, moved - weights + round(reached * weights), dtype)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"cannot read the cost of {contract}: {exc!r}") from None
        if contract not in MEMORY_BOUND:
            raise ValueError(f"no cost formula for {contract}")
        return cls(0, moved, None)


@dataclass(frozen=True)
class Roofline:
    """The ceilings of one GPU; the defaults are MI355X's, measured on it (harness/skills/kernel-optimization-book)."""

    flops_per_second: dict = field(
        default_factory=lambda: {
            "bfloat16": 2.45e15,
            "float16": 2.45e15,
            "float8_e4m3fn": 4.92e15,
            "float8_e5m2": 4.92e15,
            "int8": 4.92e15,
            "float4_e2m1": 9.84e15,
        }
    )
    bytes_per_second: float = 7.1e12
    floor_seconds: float = 4.1e-6

    def seconds(self, cost):
        """The least time ``cost`` takes: its math at its dtype's rate or its bytes at the bandwidth,
        whichever is longer, never under the timer's floor. ``ValueError`` for math in a dtype without a rate."""
        math_seconds = 0.0
        if cost.flops:
            if cost.flops_dtype not in self.flops_per_second:
                raise ValueError(f"no matrix-core rate for {cost.flops_dtype}")
            math_seconds = cost.flops / self.flops_per_second[cost.flops_dtype]
        return max(math_seconds, cost.bytes_moved / self.bytes_per_second, self.floor_seconds)

    def gaps_us(self, schema):
        """Each published workload of the schema file's json ``schema``: its axes, and the microseconds the time
        served today (the kernel's, or the baseline's where faster) is over this roofline. ``ValueError`` as
        ``Cost.of`` and ``seconds``."""
        return [
            (
                w["axes"],
                w["microseconds"] * min(1.0, w["speedup"]) - self.seconds(Cost.of(schema, w["axes"])) * 1e6,
            )
            for w in schema.get("workloads") or []
            if w.get("accuracy") == "passed" and w.get("microseconds") is not None
        ]
