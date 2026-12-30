"""What issue #167 measured in its end-to-end rounds. A few of its kernels are left out, and LAST_ROUND is made up."""

from dataclasses import dataclass, field

LOAD = {"workload": "dsv41flash-fp4-tp4/mi355x/sglang/8k1k", "concurrency": 48}
# The interactivity stands for the P90 TPOT that #167 measured.
METRICS = ("tput_per_gpu", "p90_ttft_ms", "p90_full_response_intvty")
# Its issue asked for a P90 TTFT that does not get worse.
LIMITS = {name: {"loss": 0, "said": "must not get worse"} for name in METRICS[1:]}
NOISE = (0.00093, 0.00837, 0.00579)
# Kernels for the same Points as another one.
SAME_POINTS = {
    "sparse-decode-page256-flydsl": "sparse-decode-page256",
    "sparse-decode-page128-flydsl": "sparse-decode-page128",
    "mla-prefill-extend-16384-flydsl": "mla-prefill-extend-16384",
    "mxfp8-qproj-prefill-16384": "mxfp8-wqb-prefill-16384",
    "mxfp8-wob-prefill-16384": "mxfp8-wqb-prefill-16384",
}
# How the runs of a target ended before it succeeded.
ENDINGS = {
    "tp-allreduce-prefill-16384": ["failure"],
    "mla-prefill-16384": ["interrupted"],
    "sparse-decode-page128": ["interrupted", "interrupted"],
}


@dataclass
class Round:
    """What was new in an end-to-end round, and what #167 measured, as the gains of METRICS."""

    interface: str
    # The speedup of each kernel alone.
    kernels: dict
    interface_gains: tuple
    together: tuple
    alone: dict = field(default_factory=dict)
    not_served: tuple = ()
    beaten: tuple = ()
    kept: tuple = ()
    # What was kept although it measured worse than NOISE. #167 did not record the noise of its repetitions, only that
    # the loss was within it.
    within_noise: tuple = ()
    total_gain: float = 0.0


ROUNDS = [
    Round(
        interface="plugin-prefill-mla-attention",
        kernels={
            "hc-boundary-prefill": 1.638,
            "tp-allreduce-prefill-16384": 1.257,
            "moe-prefill-16384": 2.317,
            "hc-boundary-decode": 1.497,
            "sparse-decode-page256": 1.225,
            "mla-prefill-16384": 1.339,
            "mla-prefill-extend-16384": 1.215,
            "sparse-decode-page128": 1.252,
        },
        interface_gains=(0.00239, 0.00741, 0.00582),
        together=(0.02575, 0.0326, 0.02255),
        not_served=("tp-allreduce-prefill-16384", "moe-prefill-16384"),
        kept=(
            "hc-boundary-prefill",
            "hc-boundary-decode",
            "sparse-decode-page256",
            "mla-prefill-16384",
            "mla-prefill-extend-16384",
            "sparse-decode-page128",
        ),
        total_gain=0.0282,
    ),
    Round(
        interface="plugin-prefill-engram-gemm",
        kernels={
            "tp-allreduce-prefill-16384": 1.257,
            "moe-prefill-16384": 2.321,
            "sparse-decode-page256-flydsl": 1.324,
            "engram-gemm-prefill-16384": 1.071,
            "rmsnorm-sinkhorn-decode-288": 1.557,
            "mla-prefill-extend-16384-flydsl": 1.128,
        },
        interface_gains=(0.00098, 0.00432, 0.00183),
        together=(0.03687, 0.09666, 0.03714),
        beaten=("mla-prefill-extend-16384-flydsl",),
        kept=(
            "tp-allreduce-prefill-16384",
            "moe-prefill-16384",
            "sparse-decode-page256-flydsl",
            "engram-gemm-prefill-16384",
            "rmsnorm-sinkhorn-decode-288",
        ),
        total_gain=0.0671,
    ),
    Round(
        interface="plugin-decode-router-gate-chain",
        kernels={
            "sparse-decode-page128-flydsl": 1.367,
            "mxfp8-wob-decode-288": 1.108,
            "dsv4-router-gate-chain-decode-288": 1.878,
            "hc-pair-post-rmsnorm-mxfp8-decode-288": 1.389,
            "hc-pair-post-rmsnorm-decode-288": 1.566,
        },
        interface_gains=(-0.00285, 0.00403, -0.00157),
        within_noise=("plugin-decode-router-gate-chain",),
        together=(0.00657, 0.01516, 0.00582),
        kept=(
            "sparse-decode-page128-flydsl",
            "mxfp8-wob-decode-288",
            "dsv4-router-gate-chain-decode-288",
            "hc-pair-post-rmsnorm-mxfp8-decode-288",
            "hc-pair-post-rmsnorm-decode-288",
        ),
        total_gain=0.0711,
    ),
    Round(
        interface="plugin-decode-moe-experts",
        kernels={
            "mxfp8-wob-prefill-16384": 1.105,
            "mxfp8-qproj-prefill-16384": 1.118,
            "mxfp8-bmm-wo-a-prefill-16384": 1.205,
            "moe-experts-decode-288": 1.102,
            "hc-pair-post-rmsnorm-mxfp8-prefill-16384": 1.726,
            "hc-pair-post-rmsnorm-prefill-16384": 1.477,
            "mxfp8-wqb-prefill-16384": 1.118,
        },
        interface_gains=(0.00224, 0.00179, 0.00103),
        together=(-0.03679, 0.00465, -0.04015),
        alone={
            "mxfp8-bmm-wo-a-prefill-16384": (0.00194, -0.0114, 0.00403),
            "moe-experts-decode-288": (-0.03576, -0.01197, -0.04364),
            "hc-pair-post-rmsnorm-mxfp8-prefill-16384": (0.00005, -0.01117, 0.00101),
            "hc-pair-post-rmsnorm-prefill-16384": (-0.00681, -0.0046, -0.00733),
            "mxfp8-wqb-prefill-16384": (0.00221, -0.02622, 0.00155),
        },
        beaten=("mxfp8-wob-prefill-16384", "mxfp8-qproj-prefill-16384"),
        # #167 dropped the second one for its P90 TTFT. The limit counts from the original baseline, which is still slower.
        kept=("mxfp8-bmm-wo-a-prefill-16384", "mxfp8-wqb-prefill-16384"),
        within_noise=("mxfp8-bmm-wo-a-prefill-16384",),
        total_gain=1.0756 * 1.00221 - 1,
    ),
]
# Made up: #167 was still at 7.6%.
LAST_KERNEL = "moe-experts-measured-decode-288"
LAST_GAIN = 0.03
LAST_ROUND = Round(
    interface="plugin-decode-output-projection-chain",
    kernels={LAST_KERNEL: 1.166},
    interface_gains=(0.001, 0.0, 0.0),
    together=(),
    alone={LAST_KERNEL: (LAST_GAIN, 0.01, 0.03)},
    kept=(LAST_KERNEL,),
    total_gain=(1 + ROUNDS[-1].total_gain) * 1.001 * (1 + LAST_GAIN) - 1,
)
