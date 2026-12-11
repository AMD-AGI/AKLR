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
