# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import sys
from pathlib import Path

BOOK = Path(__file__).resolve().parents[2] / "knowledge/kernel-optimization-book"
sys.path.insert(0, str(BOOK / "maintenance"))
import book_budget  # noqa: E402 - imported after its folder is put on sys.path

SOURCES_ONLY = """diff --git a/b/gemm/x.md b/b/gemm/x.md
--- a/b/gemm/x.md
+++ b/b/gemm/x.md
@@ -18 +17,0 @@ sources:
-  - cases/removed_page.md
"""
PROSE = (
    SOURCES_ONLY
    + """@@ -40 +39 @@
-The split recovers little.
+The split recovers 12%.
"""
)


def fake_git(diffs):
    def git(*args):
        if args[:2] == ("diff", "--name-only"):
            return "".join(f"b/{name}\n" for name in diffs)
        return diffs[args[-1].split("/", 1)[1]]

    return git


def test_a_page_whose_change_is_its_generated_case_sources_alone_was_not_edited(monkeypatch):
    monkeypatch.setattr(book_budget, "_book_prefix", lambda: "b")
    monkeypatch.setattr(book_budget, "_git", fake_git({"gemm/x.md": SOURCES_ONLY, "gemm/y.md": PROSE}))
    monkeypatch.setattr(book_budget, "counted", lambda rel: True)
    assert book_budget.edited("main") == {"gemm/y.md"}


def test_a_hand_edit_of_a_public_source_is_an_edit(monkeypatch):
    public = SOURCES_ONLY.replace("-  - cases/removed_page.md", "-  - https://example.com/a")
    monkeypatch.setattr(book_budget, "_book_prefix", lambda: "b")
    monkeypatch.setattr(book_budget, "_git", fake_git({"gemm/x.md": public}))
    monkeypatch.setattr(book_budget, "counted", lambda rel: True)
    assert book_budget.edited("main") == {"gemm/x.md"}


MOVED = """diff --git a/b/gemm/z.md b/b/gemm/z.md
--- a/b/gemm/z.md
+++ b/b/gemm/z.md
@@ -30 +30 @@
-The fold is in [small_m_gemm](../triton/small_m_gemm.md) §4 and `cases/old.md` §2.
+The fold is in [cases/bf16_triton_small_m](../cases/bf16_triton_small_m.md) §6 and `cases/new.md` §3.
"""


JOINED = """diff --git a/b/gemm/v.md b/b/gemm/v.md
--- a/b/gemm/v.md
+++ b/b/gemm/v.md
@@ -168,2 +168 @@
-  counts: split 6 beat 1 in one run *(field, E49)* ([gemm/small_m_gemm.md](gemm/small_m_gemm.md)
-  §6).
+  counts: split 6 beat 1 in one run *(field, E49)* ([gemm/small_m_gemm.md](../cases/small_m.md) §4).
"""


def test_a_page_whose_change_is_the_references_a_merged_page_moves_was_not_edited(monkeypatch):
    reworded = MOVED.replace("+The fold is in", "+The fold sits in")
    diffs = {"gemm/z.md": MOVED, "gemm/v.md": JOINED, "gemm/w.md": reworded}
    monkeypatch.setattr(book_budget, "_book_prefix", lambda: "b")
    monkeypatch.setattr(book_budget, "_git", fake_git(diffs))
    monkeypatch.setattr(book_budget, "counted", lambda rel: True)
    assert book_budget.edited("main") == {"gemm/w.md"}


def test_a_page_whose_title_alone_is_made_shorter_was_not_edited(monkeypatch):
    shorter = """@@ -2 +2 @@
-title: "bf16 GEMM at wide N: one wave per output column, a weight repack per call loses above m 2"
+title: "bf16 GEMM at wide N: one wave per output column"
"""
    longer = shorter.replace("-title", "+tmp").replace("+title", "-title").replace("+tmp", "+title")
    both = shorter + "@@ -40 +39 @@\n-The split recovers little.\n+The split recovers 12%.\n"
    diffs = {"cases/a.md": shorter, "cases/b.md": longer, "cases/c.md": both}
    monkeypatch.setattr(book_budget, "_book_prefix", lambda: "b")
    monkeypatch.setattr(book_budget, "_git", fake_git(diffs))
    monkeypatch.setattr(book_budget, "counted", lambda rel: True)
    assert book_budget.edited("main") == {"cases/b.md", "cases/c.md"}


def page(path, prose=1000, title=10, evidence=100, split=False):
    return book_budget.PageSize(path, prose, 0, evidence, title, prose * 6, split)


def check_one(monkeypatch, before, after, added, removed, exempt=None):
    """The budget's verdict on one edited page, the rest of the book a large page the change cuts."""
    rest = page("gemm/rest.md", prose=900_000)
    monkeypatch.setattr(book_budget, "edited", lambda rev: {after.path})
    monkeypatch.setattr(
        book_budget, "word_diff", lambda rev: {after.path: (added, removed), "gemm/rest.md": (0, 40_000)}
    )
    new_rest = page("gemm/rest.md", prose=860_000)
    return book_budget.check(
        {after.path: before, rest.path: rest}, {after.path: after, rest.path: new_rest}, "main", exempt
    )


def test_a_page_over_its_title_alone_has_its_title_shortened_and_its_text_left(monkeypatch):
    before = page("cases/a.md", title=40)
    assert check_one(monkeypatch, before, page("cases/a.md", prose=1001, title=24), 3, 2) == []
    (line,) = check_one(monkeypatch, before, page("cases/a.md", prose=1001, title=40), 3, 2)
    assert "title is over the cap" in line


def test_a_page_over_its_evidence_share_lowers_it_or_says_what_to_split(monkeypatch):
    before = page("cases/b.md", prose=3000, evidence=1800)
    merged = page("cases/b.md", prose=2900, evidence=1700)
    assert check_one(monkeypatch, before, merged, 0, 100) == []
    reworded = page("cases/b.md", prose=3000, evidence=1800)  # its share is where it was
    (line,) = check_one(monkeypatch, before, reworded, 20, 20)
    assert "`split:`" in line
    marked = page("cases/b.md", prose=3000, evidence=1800, split=True)
    assert check_one(monkeypatch, before, marked, 20, 20) == []


def test_cutting_the_prose_of_a_page_over_its_evidence_share_is_no_growth(monkeypatch):
    before = page("cases/e.md", prose=3000, evidence=1700)
    cut = page("cases/e.md", prose=2900, evidence=1700)  # 100 words of prose outside Evidence removed
    (line,) = check_one(monkeypatch, before, cut, 0, 100)
    assert "`split:`" in line and "grows it" not in line
    assert (
        check_one(monkeypatch, before, page("cases/e.md", prose=2900, evidence=1700, split=True), 0, 100)
        == []
    )
    # under the share before, over it after the cut: the same
    under = page("cases/f.md", prose=3000, evidence=1450)
    assert (
        check_one(monkeypatch, under, page("cases/f.md", prose=2800, evidence=1450, split=True), 0, 200) == []
    )
    # more evidence words is growth
    (line,) = check_one(
        monkeypatch, before, page("cases/e.md", prose=3000, evidence=1750, split=True), 50, 80
    )
    assert "grows it" in line


def test_a_page_over_its_words_may_be_edited_and_does_not_grow(monkeypatch):
    before = page("cases/c.md", prose=4000)
    # the two words more that git's diff sees are in its front matter, which the page's words leave out
    assert check_one(monkeypatch, before, page("cases/c.md", prose=4000), 102, 100) == []
    (line,) = check_one(monkeypatch, before, page("cases/c.md", prose=4020), 120, 100)
    assert "grows it" in line


def test_a_correction_may_add_words_to_a_page_over_its_words(monkeypatch):
    # git's diff sees the 60 words a correction added and 20 it took out; with it undone the page is unchanged
    monkeypatch.setattr(book_budget, "edited", lambda rev: {"cases/d.md"})
    monkeypatch.setattr(book_budget, "word_diff", lambda rev: {"cases/d.md": (60, 20)})
    pages = {"cases/d.md": page("cases/d.md", prose=4000)}
    assert book_budget.check(pages, pages, "main", {"cases/d.md": (0, 0)}) == []
    (line,) = book_budget.check(pages, pages, "main")
    assert "words added 60, removed 20" in line


def test_a_correction_is_undone_by_its_text_and_a_line_that_names_none_is_refused(tmp_path):
    table = tmp_path / "corrections.tsv"
    table.write_text(
        "gemm/x.md\tnarrow\tThe fold always wins.\tThe fold wins at m 64 and above on MI355X.\n"
        "gemm/x.md\tguess\ta\tb\n"
    )
    fixes, wrong = book_budget.read_corrections(table)
    assert [fix.kind for fix in fixes] == ["narrow"] and len(wrong) == 1
    text = "Intro.\nThe fold wins at m 64 and\nabove on MI355X. Then more.\n"
    assert book_budget.undone(text, fixes) == ("Intro.\nThe fold always wins. Then more.\n", [])
    assert book_budget.undone("Nothing here.\n", fixes)[1]


def test_a_correction_whose_new_text_the_page_had_corrects_nothing(tmp_path, monkeypatch):
    before = (
        "# X\n\nThe fold always wins.\n\nA long paragraph the page had all along, two hundred words of it.\n"
    )
    after = (
        before.replace("always wins", "wins at m 64 and above")
        + "Eleven new words that grow the page and its count.\n"
    )
    (tmp_path / "gemm").mkdir()
    (tmp_path / "gemm/x.md").write_text(after)
    monkeypatch.setattr(book_budget, "SKILL_ROOT", tmp_path)
    monkeypatch.setattr(book_budget, "_book_prefix", lambda: "b")
    monkeypatch.setattr(book_budget, "_git", lambda *args: before)
    table = tmp_path / "corrections.tsv"
    table.write_text(
        "gemm/x.md\tnarrow\tThe fold always wins.\tThe fold wins at m 64 and above.\n"
        "gemm/x.md\tcorrect\t\tA long paragraph the page had all along, two hundred words of it.\n"
    )
    pages = {"gemm/x.md": book_budget.measure("gemm/x.md", after)}
    base, corrected, wrong = book_budget.with_corrections_undone(pages, "main", table)
    assert wrong == [
        "gemm/x.md: the correct's new text is in main already: A long paragraph the page had all along, two hundred "
        "words of it."
    ]
    # the narrowing is undone; the paragraph stays counted, so the eleven new words still count as added
    assert corrected["gemm/x.md"] == (10, 0)
    assert base["gemm/x.md"].prose == book_budget.measure("gemm/x.md", before).prose + 10


def test_a_change_may_add_what_it_removes_and_never_grows_the_book(monkeypatch):
    monkeypatch.setattr(book_budget, "edited", lambda rev: set())
    before = {"gemm/a.md": page("gemm/a.md", prose=1000)}
    # as many words added as removed: the book is the size it was, and passes
    monkeypatch.setattr(book_budget, "word_diff", lambda rev: {"gemm/a.md": (40, 40)})
    assert book_budget.check(before, {"gemm/a.md": page("gemm/a.md", prose=1000)}, "main") == []
    # one word more than it removes: the book grows
    monkeypatch.setattr(book_budget, "word_diff", lambda rev: {"gemm/a.md": (41, 40)})
    lines = book_budget.check(before, {"gemm/a.md": page("gemm/a.md", prose=1001)}, "main")
    assert any("prose words grew: 1000 -> 1001" in line for line in lines)
    assert any("remove 1x what you add" in line for line in lines)
