"""gemm/INDEX.md, section Cards, line 77 (no evidence cited):
"| `autotune.md` | first-call race, never-regress margins, cache keys, launch path, CUDA graphs |"

A pointer, not a measurement: this check reads gemm/autotune.md and confirms that every topic the row names
has a section or an explicit passage there. No GPU work.
"""
import re
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

META = {"order": "gemm__INDEX__03_cards", "page": "gemm/INDEX.md", "statements": [77]}

CARD = Path("/exp/aklr/harness/skills/kernel-optimization-book/gemm/autotune.md")
TOPICS = {  # topic of the row -> pattern that must appear in the card
    "first-call race": r"^## 1\. The first-call race",
    "never-regress margins": r"^## 2\. Never regress",
    "cache keys": r"^## 5\. Cache keys",
    "launch path": r"^## 6\. The launch path",
    "CUDA graphs": r"CUDA-graph capture",
}


def run():
    text = CARD.read_text()
    found = {t: bool(re.search(p, text, re.M)) for t, p in TOPICS.items()}
    missing = [t for t, ok in found.items() if not ok]
    if missing:
        raise AssertionError(f"autotune.md lacks: {missing}")
    return {"points": [], "pointer": found,
            "finding": "autotune.md covers all five topics the INDEX row names (sections 1, 2, 5, 6; CUDA-graph capture in 6)"}
