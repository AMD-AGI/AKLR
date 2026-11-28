"""attention/INDEX.md, section "Cards", lines 97 and 99 (no evidence cited):
  97: | `registers_occupancy.md` | the 512-register pool, occupancy steps, spills, MFMA–VALU co-execution and when dual-wave pays |
  99: | `gradients.md` | determinism by construction, the D/A law for dQ partials, atomics, workspace layout, fusion forms that win and lose, masked loops |
Both rows are pointers (card name + table of contents), not measurements. This check only verifies that each pointer
resolves to a card in the book and that the card has a section on every topic the row promises. No GPU readings."""
import os, re, sys
sys.path.insert(0, "/exp")

META = {"order": "attention__INDEX__04_cards", "page": "attention/INDEX.md", "statements": [97, 99]}

BOOK = "/exp/aklr/harness/skills/kernel-optimization-book/attention"
PROMISES = {
    97: ("registers_occupancy.md", [r"512", r"[Oo]ccupancy in steps", r"[Ss]pill", r"MFMA.VALU co-execution",
                                    r"dual-wave form measured lost.*can pay|can pay"]),
    99: ("gradients.md", [r"Determinism by construction", r"The D/A law", r"Atomic dQ", r"Workspace layout",
                          r"## 7\. Fusion", r"masking in the q-loop"]),
}


def run():
    found, missing = [], []
    for line, (card, patterns) in PROMISES.items():
        path = os.path.join(BOOK, card)
        if not os.path.exists(path):
            missing.append(f"line {line}: {card} does not exist")
            continue
        text = open(path).read()
        for p in patterns:
            (found if re.search(p, text) else missing).append(f"line {line}: {card} /{p}/")
    finding = (f"pointer check: {len(found)} promised topics found, {len(missing)} missing"
               + (": " + "; ".join(missing) if missing else ""))
    return {"points": [], "finding": finding}


if __name__ == "__main__":
    print(run())
