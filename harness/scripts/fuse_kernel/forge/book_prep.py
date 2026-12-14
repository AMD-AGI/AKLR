"""book_prep.py <book dir> <book_rule_msg.txt> <book_errata.txt>: the campaign's copy of the kernel optimization book
made ready before the loop starts, so that every agent reads the same thing from its first prompt on.

- The book rule (``@BOOK@`` the book's path) at the top of the book's SKILL.md, after its front matter. Every agent
  carries SKILL.md through --skill-dir, and a session's prompt is put together from it when the session starts; a
  forge-say message (where the rule went before) reached an implementer only while newer messages left it room in
  KernelForge's 4000 characters.
- The book's known corrections on the pages they correct (``<page>\\t<note>`` a line), each as a
  ``> **Correction (forge):** <note>`` block under the page's title, where the rule says they are.

Run twice, it adds nothing the second time. Prints one line: the rule's characters and the corrections placed."""

import sys
from pathlib import Path

MARK = "> **Correction (forge):** "


def split_front(text: str) -> tuple[str, str]:
    """The page's front matter (``---`` ... ``---``) and the rest."""
    if text.startswith("---\n") and "\n---\n" in text[4:]:
        end = text.index("\n---\n", 4) + 5
        return text[:end], text[end:]
    return "", text


def main() -> None:
    book, rule_file, errata_file = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    skill = book / "SKILL.md"
    rule = rule_file.read_text().replace("@BOOK@", str(book)).strip()
    text = skill.read_text()
    if rule.splitlines()[0] not in text:
        head, body = split_front(text)
        skill.write_text(head + "\n" + rule + "\n\n" + body.lstrip("\n"))
    placed, missing = 0, []
    for line in errata_file.read_text().splitlines():
        if not line.strip():
            continue
        page, note = line.split("\t", 1)
        path = book / page
        if not path.is_file():
            missing.append(page)
            continue
        text = path.read_text()
        block = MARK + note.strip()
        if block in text:
            placed += 1
            continue
        head, body = split_front(text)
        lines = body.split("\n")
        # under the page's first heading; a page without one, at its top
        at = next((i + 1 for i, l in enumerate(lines) if l.startswith("# ")), 0)
        lines[at:at] = ["", block, ""]
        path.write_text(head + "\n".join(lines))
        placed += 1
    print(
        f"rule {len(rule)} characters at the top of SKILL.md; corrections placed {placed}"
        + (f", pages missing: {' '.join(missing)}" if missing else "")
    )
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
