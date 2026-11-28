"""pitfalls/speedup_from_another_ruler.md, Symptom, line 24 (E2) and line 20/26 (E3):
"| N 4096 x K 512, `b` preshuffled | 1.1744x | 0.989x to 1.508x; m=1 to m=256, 9 of 13 sizes, below 1.03"
The delivered kernel against aiter's baseline at all 13 sizes on AKLR's ruler (flush before each call, CUDA graph)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as c

META = {"order": "pitfalls__speedup_from_another_ruler__00_symptom", "page": "pitfalls/speedup_from_another_ruler.md",
        "statements": [20, 24, 26]}
PATH = c.GEMM + "/gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k512/a3a340bda94329c4.json"
E2 = dict(zip(c.SIZES, [1.019, 0.993, 0.996, 0.997, 1.001, 0.994, 0.989, 0.992, 0.995, 1.065, 1.176, 1.508, 1.348]))


def run():
    return c.measure(PATH, "b preshuffled", 4096, 512, E2, 24, set(c.SIZES), mean_claimed=1.1744)
