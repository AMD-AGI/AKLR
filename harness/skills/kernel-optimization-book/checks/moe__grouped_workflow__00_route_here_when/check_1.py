"""moe/grouped_workflow.md, line 41 (section "Route here when"), unmarked, no evidence:
"| Gates for skew, empty groups, large G, bodies that must be proven to run | `grouped_correctness.md` |"

A routing-table row: a pointer, not a measured relation. This check uses no GPU; it verifies the pointer itself:
the target card exists beside the page and has a section for each of the four topics the row names.
"""
import re
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_workflow__00_route_here_when", "page": "moe/grouped_workflow.md", "statements": [41]}

MOE = kb.AKLR_ROOT / "harness/skills/kernel-optimization-book/moe"
TOPICS = {  # topic of the row -> pattern a heading of the target card must match
    "skew": r"skew|distribution set",
    "empty groups": r"empty",
    "large G": r"large g",
    "bodies proven to run": r"prove a body",
}


def run():
    page = (MOE / "grouped_workflow.md").read_text()
    row = [l for l in page.splitlines() if "Gates for skew" in l]
    assert row and "`grouped_correctness.md`" in row[0], "the row is no longer on the page"
    target = MOE / "grouped_correctness.md"
    assert target.exists(), f"{target} missing"
    headings = [l.strip("# ").lower() for l in target.read_text().splitlines() if l.startswith("## ")]
    hits = {t: [h for h in headings if re.search(p, h)] for t, p in TOPICS.items()}
    covered = sum(1 for h in hits.values() if h)
    points = [kb.value({"op": "grouped_gemm", "check": "route_target_sections"}, [float(covered)],
                       what="topics of the row with a section in grouped_correctness.md", claimed=float(len(TOPICS)),
                       unit="count", line=41, tolerance_pct=0.0)]
    return {"points": points,
            "finding": f"pointer target exists; {covered}/{len(TOPICS)} topics have a section: "
                       + "; ".join(f"{t} -> {h}" for t, h in hits.items())}
