from __future__ import annotations

import json
import sys
from pathlib import Path

BOOK = Path(__file__).resolve().parents[2] / "skills/kernel-optimization-book"
sys.path.insert(0, str(BOOK / "maintenance"))
import book_redirect  # noqa: E402


def test_the_mappings_and_points_it_rewrites_are_the_ones_beside_the_book():
    kernel_book = BOOK.parents[1] / "scripts/kernel_book"
    assert book_redirect.POINTS == kernel_book / "points.jsonl" and book_redirect.POINTS.is_file()
    assert book_redirect.CASE_MAPS == kernel_book / "cases" and any(book_redirect.CASE_MAPS.glob("*.json"))


def test_a_removed_case_page_takes_its_mapping_and_a_moved_one_its_points(tmp_path, monkeypatch):
    book, beside = tmp_path / "book", tmp_path / "kernel_book"
    (book / "cases").mkdir(parents=True)
    (beside / "cases").mkdir(parents=True)
    (book / "cases/gone.md").write_text("# gone\n")
    (book / "cases/moved.md").write_text("# moved\n")
    (book / "cases/kept.md").write_text("# kept\n\nSee [moved](moved.md).\n")
    (beside / "cases/gone.json").write_text("{}\n")
    (beside / "points.jsonl").write_text(json.dumps({"page": "cases/moved.md", "x": 1}) + "\n")
    table = tmp_path / "redirects.tsv"
    table.write_text("cases/gone.md\t-\ncases/moved.md\tcases/kept.md\n")
    monkeypatch.setattr(book_redirect, "SKILL_ROOT", book)
    monkeypatch.setattr(book_redirect, "POINTS", beside / "points.jsonl")
    monkeypatch.setattr(book_redirect, "CASE_MAPS", beside / "cases")

    assert book_redirect.main(["--table", str(table)]) == 0
    assert not (beside / "cases/gone.json").exists()
    assert json.loads((beside / "points.jsonl").read_text())["page"] == "cases/kept.md"
