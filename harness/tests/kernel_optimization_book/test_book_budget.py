from __future__ import annotations

import sys
from pathlib import Path

BOOK = Path(__file__).resolve().parents[2] / "skills/kernel-optimization-book"
sys.path.insert(0, str(BOOK / "maintenance"))
import book_budget  # noqa: E402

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


def test_a_page_whose_change_is_the_references_book_redirect_moves_was_not_edited(monkeypatch):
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
