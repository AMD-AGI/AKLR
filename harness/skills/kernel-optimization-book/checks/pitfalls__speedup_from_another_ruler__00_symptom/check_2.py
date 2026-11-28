"""pitfalls/speedup_from_another_ruler.md, Symptom, line 23 (E2) and line 20/26 (E3):
"| N 4096 x K 1024, `b` preshuffled | 1.0377x | 0.807x (m=128) to 1.113x (m=4096); 7 of 13 sizes below 1.0"
The delivered kernel against aiter's baseline at all 13 sizes on AKLR's ruler (flush before each call, CUDA graph)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as c

META = {"order": "pitfalls__speedup_from_another_ruler__00_symptom", "page": "pitfalls/speedup_from_another_ruler.md",
        "statements": [20, 23, 26]}
PATH = c.GEMM + "/gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k1024/ad38f325b185a922.json"
E2 = dict(zip(c.SIZES, [0.980, 0.988, 1.057, 1.047, 1.044, 1.030, 0.955, 0.807, 0.868, 0.990, 0.919, 1.105, 1.113]))


def run():
    return c.measure(PATH, "b preshuffled", 4096, 1024, E2, 23, set(c.SIZES), mean_claimed=1.0377)
