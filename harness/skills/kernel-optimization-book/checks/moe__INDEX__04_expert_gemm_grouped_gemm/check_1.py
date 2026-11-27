"""moe/INDEX.md line 183 (unmarked, no evidence), section "Expert GEMM (grouped GEMM)":
"Signed percentages of wall time, throughput or a score are speed changes (+ = faster) unless the sentence says
faster or slower; a sign next to a named quantity (cycles, sclk, a counter, bytes, registers) is the change of
that quantity."

A reading convention, not a measured relation: no GPU reading decides it. What can be checked is whether the
grouped-GEMM cards the convention governs (moe/grouped_*.md) follow it. For each evidence line that prints a signed
percentage beside the numbers it came from, this check recomputes the speed change the convention prescribes
(t_before / t_after - 1 for times, s_after / s_before - 1 for higher-is-better scores) from the line's own numbers
and compares it with the printed sign (kb.value, claimed = the printed percentage, tolerance 10% of it).
No GPU is used."""
import re
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__INDEX__04_expert_gemm_grouped_gemm", "page": "moe/INDEX.md", "statements": [183]}

BOOK = kb.AKLR_ROOT / "harness/skills/kernel-optimization-book/moe"


def line_with(card, needle):
    for no, text in enumerate((BOOK / card).read_text().splitlines(), 1):
        if needle in text:
            return no, text
    raise LookupError(f"{needle!r} not in {card}")


def num(pattern, text):
    return [float(x) for x in re.search(pattern, text).groups()]


def run():
    points = []

    def add(card, needle, kind, implied, printed, note):
        no, text = line_with(card, needle)
        place = {"op": "moe_grouped_gemm", "card": card, "card_line": no, "quantity": kind}
        points.append(kb.value(place, [100.0 * implied], what=f"convention speed change (%) of: {note}",
                               claimed=printed, unit="%", line=183, original=(card == "grouped_measurement.md")))

    # E2 (grouped_measurement.md): training step wall 750.90 -> 744.60 ms printed as -0.84%: time fell, so the
    # convention's speed change is positive
    no, text = line_with("grouped_measurement.md", "750.90")
    before, after = num(r"([0-9.]+) → ([0-9.]+) ms", text)
    add("grouped_measurement.md", "750.90", "training step wall time", before / after - 1, -0.84,
        "training step 750.90 -> 744.60 ms, printed -0.84%")

    # E2: spd 1.0453 printed as (-4.3% time): a named quantity (time), its change is 1/1.0453 - 1
    add("grouped_measurement.md", "1.0453", "bench time (named)", 1 / 1.0453 - 1, -4.3,
        "spd 1.0453 printed '(-4.3% time)': time named, so the sign is the time's change")

    # E5 (grouped_group_mapping.md): score gm 1.2868 -> 1.3568 printed +5.4%
    no, text = line_with("grouped_group_mapping.md", "1.2868")
    s0, s1 = num(r"gm ([0-9.]+) → ([0-9.]+)", text)
    add("grouped_group_mapping.md", "1.2868", "score", s1 / s0 - 1, 5.4, "gm 1.2868 -> 1.3568, printed +5.4%")

    # E9 (grouped_workflow.md): upper-bound grid (512 zero-row + 512 live workgroups) against 512 live, printed +52%,
    # with the line's own per-workgroup costs 0.149 and 0.285 us: the upper-bound grid takes longer
    no, text = line_with("grouped_workflow.md", "zero-row workgroup")
    zero, live = num(r"about ([0-9.]+) µs per zero-row workgroup against ([0-9.]+) µs per live", text)
    t_upper, t_live = 512 * zero + 512 * live, 512 * live
    add("grouped_workflow.md", "zero-row workgroup", "kernel time, upper-bound grid vs live grid",
        t_live / t_upper - 1, 52.0, "upper-bound grid printed +52% against the live grid; own costs 0.149/0.285 us")

    # E12 (grouped_workflow.md): G launches vs one grouped launch printed '+42% with 8 skewed groups'; the card's
    # own section 7 reads that cell as '42% slower'. Under the convention +42% would be faster.
    no7, text7 = line_with("grouped_workflow.md", "42% slower with skewed groups")
    no12, text12 = line_with("grouped_workflow.md", "+42% with 8 skewed groups")
    implied = 1 / 1.42 - 1  # the card's reading: per-group launches take 1.42x the time
    add("grouped_workflow.md", "+42% with 8 skewed groups", "launch structure, card text says slower",
        implied, 42.0, f"E12 '+42%' (line {no12}) read as '42% slower' at line {no7}")

    bad = [p for p in points if p["within"] is False]
    return {"points": points,
            "finding": f"{len(bad)} of {len(points)} signed percentages in the grouped-GEMM cards break the line-183 "
                       "convention when recomputed from their own numbers: " +
                       "; ".join(p["what"].split(": ", 1)[1] for p in bad)}
