"""gemm/INDEX.md line 47 (section "Start here"), no evidence cited:
"| about to choose a tile, split-K or boundary body, or wanting the ceiling of an idea | `grid_pricing.md` |"

A routing pointer, not a measured relation. This check reads no GPU: it confirms that the target page exists
and has a section for each of the four topics the row routes there (tile, split-K, boundary body, ceiling).
"""
import re
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__INDEX__00_start_here", "page": "gemm/INDEX.md", "statements": [47]}

BOOK = kb.AKLR_ROOT / "harness/skills/kernel-optimization-book/gemm"
TOPICS = {
    "tile": r"^## .*(tile|workgroups and dispatch rounds)",
    "split-K": r"^## .*split-k",
    "boundary body": r"^## .*boundary",
    "ceiling of an idea": r"^## .*(bound the gain|illegal arm|ceiling)",
}


def run():
    text = (BOOK / "grid_pricing.md").read_text()
    heads = [l for l in text.splitlines() if l.startswith("## ")]
    hits = {t: [h for h in heads if re.search(p, h, re.I)] for t, p in TOPICS.items()}
    missing = [t for t, h in hits.items() if not h]
    if missing:
        raise AssertionError(f"grid_pricing.md has no section for: {missing}")
    return {"points": [], "routing": hits,
            "finding": "pointer resolves: grid_pricing.md has a section for each routed topic: "
                       + "; ".join(f"{t} -> {h[0]}" for t, h in hits.items())}
