"""Made-up results for the cases that issue #167 did not have, in the size and form of its real ones."""

from mocks.issue_167 import Round

SPARSE_SCHEMA = (
    "aklr/plugins/sglang/layers/sparse_mla/impls/flydsl/sparse_mla_decode_n_heads16_page256/0.json"
)
DECODE = "sglang/srt/models/deepseek_v4_platform_stage.py:604 forward_layer_fused_boundary"
REDUCE = "sglang/srt/distributed/parallel_state.py:1048 _all_reduce_out_place"


def hotspot(id, max_gain=0.04, **fields):
    """An entry of hotspots.json. Its share leaves room for `max_gain`."""
    phase = "prefill" if "prefill" in id else "decode"
    return {
        "id": id,
        "metric": "total_token_throughput",
        "where": f"{phase}, GPU computation: {id} in all 40 layers",
        "why": "the kernel reaches a third of the memory bandwidth",
        "call_site": DECODE,
        "stack": [DECODE],
        "shapes": [f"[{tokens_of(id)}, 5120]"],
        "dtypes": ["bfloat16"],
        "calls_per_step": 40,
        "share": round(1.5 * max_gain, 4),
        "max_gain": max_gain,
        "confidence": "confirmed",
        "evidence": f"analysis/perf_report_csvs/{phase}.csv: 40 calls, the same time on all ranks",
        **fields,
    }


def tokens_of(id):
    """The tokens of a step, which is the Point that a kernel of the hotspot serves."""
    return 16384 if "prefill" in id else 288


GATE = "aklr/plugins/sglang/layers/moe_topk/dsv4_moe_experts_route.py:154 _aiter_runner_run"
MOE_GATE = hotspot(
    "decode-moe-gate",
    0.07,
    why="reads the weights of the routed experts at half of the memory bandwidth",
    call_site=GATE,
    stack=[DECODE, GATE],
    shapes=["[288, 5120]", "[385, 1280, 2560]", "[288, 7]"],
    dtypes=["float8", "float4_e2m1fn_x2", "int32"],
)
# One with a schema, one that a setting limits, two all-reduces through the same function, and one that is not settled.
HOTSPOTS = [
    hotspot(
        "decode-sparse-mla",
        0.05,
        call_site="sglang/srt/layers/attention/hip_flash_mla.py:56 aiter_sparse_decode_fwd",
        stack=[DECODE, "sglang/srt/layers/attention/hip_flash_mla.py:56 aiter_sparse_decode_fwd"],
        shapes=["q [288, 16, 512]", "kv_cache [840, 256, 584]", "indices [36864]"],
        dtypes=["bfloat16", "uint8", "int32"],
    ),
    hotspot("prefill-allreduce", 0.049, call_site=REDUCE, stack=[DECODE, REDUCE], calls_per_step=41),
    hotspot("decode-allreduce", 0.025, call_site=REDUCE, stack=[DECODE, REDUCE], calls_per_step=81),
    hotspot(
        "prefill-tail-host-launch",
        0.03,
        where="prefill, GPU waits for the CPU: layers 20-39 of every step, which run on 256 tokens",
        why="rank 1 launches 569 small kernels at 168 us each. How much of it is the profiler's is not settled",
        shapes=["[256, 5120]"],
        calls_per_step=20,
        confidence="hypothesis",
    ),
]
# Of #167. SGLang's own function, which a route can replace.
QUICK_REDUCE = "sglang/srt/distributed/device_communicators/quick_all_reduce.py:250 quick_all_reduce"
QUICK_REDUCE_HOTSPOT = hotspot(
    "prefill-quick-allreduce",
    0.0487,
    where="prefill, communication: the INT6 quick all-reduce of layers 0-19 and the embedding",
    why="takes 0.91 ms, mostly for the transfer: it reaches half of the links' limit",
    call_site=QUICK_REDUCE,
    stack=[
        DECODE,
        "sglang/srt/distributed/parallel_state.py:700 all_reduce",
        "sglang/srt/distributed/parallel_state.py:201 outplace_all_reduce",
        REDUCE,
        QUICK_REDUCE,
        "sglang/srt/distributed/device_communicators/custom_all_reduce_ops.py:175 qr_all_reduce",
    ],
    dtypes=["bfloat16, sent as INT6 codec of fp16"],
    calls_per_step=41,
)
SETTING_HOTSPOT = hotspot(
    "prefill-chunk-gap",
    0.06,
    where="prefill, no work: the gap between the two chunks of every prompt batch",
    why="chunked-prefill-size is 16384 in the serving recipe, so two prompts of 8k fill a chunk and the third waits."
    " With chunked-prefill-size 32768 the server would batch four. Only this serving argument changes it, no kernel",
    call_site="sglang/srt/managers/scheduler.py:2210 get_new_batch_prefill",
    stack=["sglang/srt/managers/scheduler.py:2210 get_new_batch_prefill"],
    calls_per_step=1,
)


def round_of(kernels, together=None, **fields):
    """A round with these kernels by speedup, and no new interface."""
    fields = {"interface": None, "interface_gains": (), "together": together, **fields}
    return Round(kernels=kernels, **fields)


ALONE = {"decode-moe-gate": 1.31, "decode-sparse-mla": 1.42}
REACHED = round_of(ALONE, (0.12, 0.05, 0.05))
NEUTRAL = round_of(ALONE, (0.0002, 0.001, 0.0005), alone=dict.fromkeys(ALONE, (-0.0003, 0.0, 0.0)))
# As round 6 of #167: faster alone at every Point, and slower in the workload.
SLOWER = round_of(
    ALONE,
    (-0.061, 0.004, -0.058),
    alone={"decode-moe-gate": (-0.036, -0.012, -0.044), "decode-sparse-mla": (-0.024, -0.005, -0.021)},
)
UNUSED = round_of(ALONE, not_served=tuple(ALONE))


def describe_diagnosis(hotspots):
    """diagnosis.md: the hotspots, and that the rest of the time leaves nothing to gain."""
    rows = [f"| {spot['id']} | {spot['share']:.1%} | {spot['max_gain']:.2%} |" for spot in hotspots]
    rest = 1 - sum(spot["share"] for spot in hotspots)
    rows.append(
        f"| 61 other kernels, each below 2% | {rest:.1%} | 0.02% together: within 1% of their limits |"
    )
    header = [
        "The traces are complete on all ranks. No rank waits for another one or for its CPU, unless a row says so.",
        "",
    ]
    return "\n".join(
        [*header, "| Part of all time | Share | Gain at the limit |", "| --- | --- | --- |", *rows, ""]
    )
