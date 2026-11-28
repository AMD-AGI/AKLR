"""pitfalls/speedup_from_another_ruler.md, Symptom, line 22 (E1) and line 20/26 (E3):
"| N 512 x K 4096, `b` preshuffled, `a_scale` row-major | 1.7498x | 4.374x at m=1, 5.400x at m=32, 1.492x at m=4096"
The delivered kernel against aiter's baseline at all 13 sizes on AKLR's ruler (flush before each call, CUDA graph)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as c

META = {"order": "pitfalls__speedup_from_another_ruler__00_symptom", "page": "pitfalls/speedup_from_another_ruler.md",
        "statements": [20, 22, 26]}
PATH = c.GEMM + "/gemm_a8w8_blockwise_scaled_b_shuffled_row_major_a_scale_n512_k4096/28f1ec94b60ce6b4.json"
E1 = dict(zip(c.SIZES, [4.374, 5.234, 5.315, 5.285, 5.354, 5.400, 4.662, 4.328, 2.999, 3.070, 2.577, 1.863, 1.492]))


def run():
    return c.measure(PATH, "b preshuffled, a_scale row-major", 512, 4096, E1, 22, {1, 32, 4096}, mean_claimed=1.7498)
