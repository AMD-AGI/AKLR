"""gemm/workflow.md line 52 (Step 0 — start from a reference kernel, not from a blank file), no evidence cited:
"Read FlyDSL's `../flydsl/guides.md` § gemm-optimization for how the pieces of a FlyDSL GEMM fit together. Then pick
the closest reference kernel for your dtype, layout and shape from the two maps in `../flydsl/gemm.md` § INDEX Kernel map."

A pointer and an instruction, no relation a timing decides. This check reads no GPU: it verifies that both pointers
resolve (the headings exist, the Kernel map holds two maps) and records which kernel files of the two maps exist on
this machine, so a reader knows which references can actually be opened and run here.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, "/exp")

META = {"order": "gemm__workflow__01_step_0_start_from_a_reference_kernel_not", "page": "gemm/workflow.md",
        "statements": [52]}

BOOK = Path("/exp/aklr/harness/skills/kernel-optimization-book")
SEARCH = [Path("/opt/venv/lib/python3.12/site-packages"), Path("/sgl-workspace")]


def _section(text, heading):
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == heading)
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end])


def _find(rel):
    """Files ending in the map's relative path inside a FlyDSL tree (a bare basename matches torch's prims.py)."""
    for root in SEARCH:
        hits = [str(p) for p in root.rglob(Path(rel).name)
                if "__pycache__" not in str(p) and str(p).endswith("/" + rel) and "flydsl" in str(p).lower()]
        if hits:
            return hits
    return []


def run():
    page = (BOOK / "gemm/workflow.md").read_text()
    assert "gemm-optimization" in page and "INDEX Kernel map" in page, "statement no longer on the page"
    guides = (BOOK / "flydsl/guides.md").read_text()
    guide_sec = _section(guides, "## gemm-optimization")
    assert "preshuffle" in guide_sec, "guides.md § gemm-optimization does not describe the preshuffle GEMM"
    kmap = _section((BOOK / "flydsl/gemm.md").read_text(), "## INDEX Kernel map")
    maps = re.findall(r"^### (.+)$", kmap, re.M)
    assert len(maps) == 2, f"Kernel map holds {len(maps)} maps, the page says two"
    files = re.findall(r"^\| `([^`]+\.py)` \|", kmap, re.M)
    present = {f: _find(f) for f in files}
    have = sorted(f for f, h in present.items() if h)
    miss = sorted(f for f, h in present.items() if not h)
    return {"points": [],
            "pointers": {"guides.md § gemm-optimization": True, "gemm.md § INDEX Kernel map": maps},
            "reference_files_present": {f: present[f] for f in have}, "reference_files_absent": miss,
            "finding": (f"both pointers resolve (Kernel map: {maps}); of the {len(files)} files the maps name, "
                        f"{len(have)} exist on this machine ({', '.join(have)}, as aiter's copies) and "
                        f"{len(miss)} do not ({', '.join(miss)})")}
