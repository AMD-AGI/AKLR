# SPDX-License-Identifier: MIT
"""The kernel optimization book cites nothing of the repository it is kept in, keeps kernel code in its case pages
and public source in `sources`, and lints clean. CPU only."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

BOOK = Path(__file__).resolve().parents[2] / "skills/kernel-optimization-book"
sys.path.insert(0, str(BOOK / "maintenance"))
import book_case_kernels  # noqa: E402
import book_gaps  # noqa: E402
import book_index  # noqa: E402
import book_lint  # noqa: E402
import book_sources  # noqa: E402

# Built from parts, so that this file does not hold what it tests for.
NAME = "ak" + "lr"
HASH = "c735728b" + "d507cf29"


@pytest.mark.parametrize(
    "line",
    [
        f"measured by {NAME.upper()}'s validate",
        f"`python -m {NAME} validate x.json`",
        f"{NAME.upper()}_MIN_SPEEDUP is 1.05",
        f"the file {HASH} lists m 1 to 128",
        f"`{HASH[:8]}…` runs the strip builder",
        "the kernel of `gemm_n6144_k4096`",
        "contract `gemm@1.0`, layout variant row_major",
        "- S2 x.json#kernel.py:26 the table per m",
        "ops/gemm/impls/flydsl/x/y.json",
        "`harness/scripts/forge_task/assets/driver.py`",
        "the image pinned in `stack.json`",
        "`tests/core/test_dispatch.py`",
        "all 16 sizes reach it (#125)",
        "fixed in PR 134",
        "on one MI355X at main 0e02a81",
        "CI run 45334576993",
        "under measurement profile 19",
    ],
)
def test_a_citation_of_the_host_repository_is_an_error(line):
    issues = list(book_lint.host_repository_issues("page.md", f"first line\n{line}\n"))
    assert [(issue.level, issue.line) for issue in issues] == [("error", 2)], line


@pytest.mark.parametrize(
    "line",
    [
        "- S1 ROCm/FlyDSL@dd8373349:kernels/gemm/preshuffle_gemm.py:214 LDS holds only the A tile",
        "ROCm/FlyDSL#1008 changed the loop; ROCm/aiter#487 the table",
        "aiter fork commit 4e80e6619, `aiter/ops/flydsl/kernels/x.py`",
        "the multiplier `9E3779B97F4A7C15` and the mask `ffffffff00000000`",
        "see [§12](#12-all-zeros) and `gemm/small_m.md` §4",
        "N 6144 × K 4096 at m 1–128 on gfx950, 1.130–1.290 over aiter's tuned bf16 GEMM",
        "FlyDSL's `tests/kernels/test_gemm.py` and the main loop",
    ],
)
def test_other_repositories_and_plain_text_pass(line):
    assert not list(book_lint.host_repository_issues("page.md", line + "\n"))


def test_an_isa_snapshot_keeps_its_hexadecimal_words_and_numbers():
    snapshot = f"opcode {HASH} (#125)\n"
    assert not list(book_lint.host_repository_issues("x.md", snapshot, book_lint.HOST_REPOSITORY_ALWAYS))
    named = f"see {NAME}/ops/README.md\n"
    assert list(book_lint.host_repository_issues("x.md", named, book_lint.HOST_REPOSITORY_ALWAYS))


CASE = """---
title: "bf16 GEMM, N 64 x K 512: K split over the waves"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-64"]
accuracy: bitwise
gens: [gfx950]
{pin}
basis: measured N=1
measured:
  - {{metric: speedup, value: "1.2", gpu: MI355X, workload: "m 1-64", date: "2026-11"}}
---

# A case

## Applies when
## Counter-signals
## Mechanism
{code}
## Result
"""
ENTRY = "### {n}. The fold\n\n```python\ntotal = a + b\n```\n"
TECHNIQUE = """---
title: "Fold in split order"
kind: technique
lever: fold_in_split_order
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-64"]
gens: [gfx950]
flydsl: 0.3.2
basis: source-semantics
{backing}
---

# A technique

## What it does
## How to write it
{text}
## When it applies
## Counter-signals
## How to confirm it took effect
## Cost and risk
## Evidence
"""


def _book(tmp_path, monkeypatch, pages):
    """A book of these pages, linted in place of the real one: the errors of one of its pages."""
    for rel, text in pages.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    for name in ("SKILL_ROOT", "REPO_ROOT", "HOME_ROOT"):
        monkeypatch.setattr(book_lint, name, tmp_path)

    def errors(rel):
        issues = book_lint.lint_page(book_lint.read_page(tmp_path / rel))
        return [issue.message for issue in issues if issue.level == "error"]

    return errors


ONE_ENTRY = "## Code\n" + ENTRY.format(n=1)


def _case(code=ONE_ENTRY, pin="flydsl: 0.3.2"):
    return CASE.format(code=code, pin=pin)


@pytest.mark.parametrize(
    ("entry", "passes"),
    [
        ("ROCm/FlyDSL@dd8373349:kernels/gemm/preshuffle_gemm.py", True),
        ("ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1633", True),
        ("ROCm/aiter@dbd8bf5:aiter/ops/flydsl/", True),
        ("ROCm/FlyDSL@v0.3.2", True),
        ("someone/aiter@40ae5ad7f (branch split-k)", True),
        ("https://rocm.blogs.amd.com/software-tools-optimization/cdna4-gemm-kernels/README.html", True),
        ("https://github.com/ROCm/aiter/issues/5322 (the report)", True),
        ("aiter/ops/flydsl/kernels/splitk_hgemm.py", False),  # a path of no repository
        ("ROCm/FlyDSL:kernels/gemm/preshuffle_gemm.py", False),  # a repository at no revision
        ("ROCm/FlyDSL@main:kernels/gemm/preshuffle_gemm.py", False),  # a branch moves
        ("ROCm/FlyDSL@dd8373349:kernels/x.py and the kernel's own source", False),  # text after the source
        ("https://example.com/a page", False),
        ("../cases/a.md § Mechanism", False),  # a case page is listed by its path from the book's root
        ("the kernel's own source", False),
    ],
)
def test_a_source_is_public_source_at_a_revision_or_a_url(tmp_path, monkeypatch, entry, passes):
    page = TECHNIQUE.format(backing=f'sources:\n  - "{entry}"', text="")
    errors = _book(tmp_path, monkeypatch, {"gemm/fold.md": page})("gemm/fold.md")
    assert ["`sources` entry" in message for message in errors] == ([] if passes else [True]), errors


def test_a_skill_that_may_cite_its_repository_keeps_its_sources(tmp_path, monkeypatch):
    page = TECHNIQUE.format(backing="sources:\n  - scripts/driver.py", text="")
    errors = _book(tmp_path, monkeypatch, {"gemm/fold.md": page})
    monkeypatch.setattr(book_lint, "CHECK_HOST_REPOSITORY", False)
    assert not errors("gemm/fold.md")


def test_a_technique_is_backed_by_public_source_or_by_a_case(tmp_path, monkeypatch):
    linked = "The fold: `../cases/a.md` §1."
    pages = {
        "cases/a.md": _case(),
        "gemm/bare.md": TECHNIQUE.format(backing="", text=""),
        "gemm/case.md": TECHNIQUE.format(backing="sources:\n  - cases/a.md", text=linked),
    }
    errors = _book(tmp_path, monkeypatch, pages)
    assert ["lacks `sources`" in message for message in errors("gemm/bare.md")] == [True]
    assert not errors("gemm/case.md")
    assert not errors("cases/a.md")


@pytest.mark.parametrize(
    ("listed", "text", "expected"),
    [
        ("", "The fold: `../cases/a.md` §1.", "`sources` lacks cases/a.md"),
        ("  - cases/a.md\n", "", "which the text does not link"),
        (
            "  - cases/a.md\n  - gemm/other.md\n",
            "See [the case](../cases/a.md).",
            "`sources` entry `gemm/other.md`",
        ),
        ("  - cases/a.md\n  - cases/INDEX.md\n", "See [the case](../cases/a.md).", "names no page of kind"),
        ("  - cases/a.md\n  - cases/b.md\n", "See [the case](../cases/a.md).", "names no page of kind"),
        ("  - cases/a.md\n", "The fold: `../cases/a.md` §2.", "has no section 2"),
        (
            "  - cases/a.md\n",
            "[The case](../cases/a.md): `../cases/a.md §1`.",
            "in one code span is not checked",
        ),
        ("  - cases/a.md\n", "The fold: [the case](../cases/a.md) §1, and `../cases/INDEX.md`.", None),
        ("", "```\nsee `../cases/a.md` §1\n```", None),  # a path in fenced code is no link
        (
            "",
            "A figure: ![the grid](../cases/grid.png).",
            None,
        ),  # nor is a file of cases/ that is no case page
        ("cases:\n  - cases/a.md\n", "See [the case](../cases/a.md).", "`cases` is not a field"),
    ],
)
def test_sources_lists_the_case_pages_the_text_links(tmp_path, monkeypatch, listed, text, expected):
    source = "sources:\n  - ROCm/FlyDSL@dd8373349:kernels/gemm/preshuffle_gemm.py\n"
    pages = {
        "cases/a.md": _case(),
        "cases/INDEX.md": "---\nkind: index\n---\n",
        "cases/grid.png": "",
        "gemm/other.md": TECHNIQUE.format(backing=source, text=""),
        "gemm/fold.md": TECHNIQUE.format(backing=source + listed, text=text),
    }
    errors = _book(tmp_path, monkeypatch, pages)("gemm/fold.md")
    if expected == "`cases` is not a field":  # and the case page it links is missing from `sources`
        assert sorted(expected in message for message in errors) == [False, True], errors
    else:
        assert [expected in message for message in errors] == ([True] if expected else []), errors


def test_sources_also_lists_the_case_pages_that_link_the_page(tmp_path, monkeypatch):
    source = "sources:\n  - ROCm/FlyDSL@dd8373349:kernels/gemm/preshuffle_gemm.py\n"
    citing = _case().replace(
        "## Mechanism\n", "## Mechanism\nFolded as [gemm/fold](../gemm/fold.md) has it.\n"
    )
    pages = {
        "cases/a.md": citing,
        "cases/b.md": _case(),
        "gemm/fold.md": TECHNIQUE.format(backing=source, text=""),
        "gemm/other.md": TECHNIQUE.format(backing=source + "  - cases/a.md\n", text=""),
    }
    errors = _book(tmp_path, monkeypatch, pages)
    fold = tmp_path / "gemm/fold.md"
    assert ["`sources` lacks cases/a.md" in message for message in errors("gemm/fold.md")] == [True]
    assert ["does not link this page" in message for message in errors("gemm/other.md")] == [True]
    # the index tool writes them: what the text links and what links the page, after the public sources
    fold.write_text(book_index.sources_updated(fold))
    assert "kernels/gemm/preshuffle_gemm.py\n  - cases/a.md\n" in fold.read_text()
    assert not errors("gemm/fold.md")
    assert book_index.sources_updated(fold) == fold.read_text()
    assert "cases/a.md" not in book_index.sources_updated(tmp_path / "gemm/other.md")
    assert book_index.sources_updated(tmp_path / "cases/a.md") is None  # a case page lists no case page


def test_the_index_tool_writes_the_case_pages_after_the_public_sources():
    page = '---\ntitle: A\nsources:\n  - a/b@c:d.py\n  - "a/b@c:e.py:3"\nbasis: measured N=1\n---\n\n# A\n'
    two = book_index.with_case_sources(page, ["cases/a.md", "cases/b.md"])
    assert two == page.replace("basis:", "  - cases/a.md\n  - cases/b.md\nbasis:")
    assert book_index.with_case_sources(two, ["cases/b.md"]) == page.replace(
        "basis:", "  - cases/b.md\nbasis:"
    )
    assert book_index.with_case_sources(two, []) == page  # the public sources stay as written
    bare = "---\ntitle: A\n---\n# A\n"
    only = book_index.with_case_sources(bare, ["cases/a.md"])
    assert only == "---\ntitle: A\nsources:\n  - cases/a.md\n---\n# A\n"  # last, where the page had none
    assert book_index.with_case_sources(only, []) == bare  # and no empty field is left
    flow = "---\nsources: [a/b@c:d.py, a/b@c:e.py]\n---\n# A\n"
    assert book_index.with_case_sources(flow, ["cases/a.md"]) == (
        "---\nsources:\n  - a/b@c:d.py\n  - a/b@c:e.py\n  - cases/a.md\n---\n# A\n"
    )


def test_the_length_of_a_page_is_the_length_of_its_text(tmp_path, monkeypatch):
    source = "sources:\n" + "  - ROCm/FlyDSL@dd8373349:kernels/gemm/preshuffle_gemm.py\n" * 40
    pages = {
        "gemm/fold.md": TECHNIQUE.format(backing=source, text="A line.\n" * (book_lint.CARD_MAX_LINES - 60))
    }
    _book(tmp_path, monkeypatch, pages)

    def warnings():
        issues = book_lint.lint_page(book_lint.read_page(tmp_path / "gemm/fold.md"))
        return [issue.message for issue in issues if issue.level == "warn"]

    assert not warnings()  # over the limit with its front matter, under it without
    (tmp_path / "gemm/fold.md").write_text(pages["gemm/fold.md"] + "A line.\n" * 60)
    assert ["split it" in message for message in warnings()] == [True]


def test_a_case_page_keeps_its_text_short(tmp_path, monkeypatch):
    page = _case()
    room = book_lint.CASE_MAX_LINES - page.split("\n---\n", 1)[1].count("\n")
    check = _book(tmp_path, monkeypatch, {"cases/a.md": page + "A line.\n" * room})
    assert not check("cases/a.md")  # at the limit
    (tmp_path / "cases/a.md").write_text(page + "A line.\n" * (room + 1))
    assert ["a case page keeps" in message for message in check("cases/a.md")] == [True]


@pytest.mark.parametrize(
    ("code", "pin", "expected"),
    [
        ("## Code\n" + ENTRY.format(n=1) + ENTRY.format(n=2), "flydsl: 0.3.2", None),
        ("", "triton: 3.8.0", None),  # a case of a Triton kernel pins Triton
        ("", "", "front matter lacks `flydsl`"),
        ("### 1. The fold\n", "flydsl: 0.3.2", "which this page lacks"),
        ("## Code\n" + ENTRY.format(n=1) + ENTRY.format(n=3), "flydsl: 0.3.2", "should be 2"),
        ("## Code\n" + ENTRY.format(n=2), "flydsl: 0.3.2", "should be 1"),
        (
            "## Code\n" + ENTRY.format(n=1) + "### 2. The store\n\nIn words only.\n",
            "flydsl: 0.3.2",
            "entry 2 of",
        ),
        ("## Code\n### 1. The store\n\nIn words only.\n" + ENTRY.format(n=2), "flydsl: 0.3.2", "entry 1 of"),
        (
            "## Code\n" + ENTRY.format(n=1) + "## Notes\n### 2. Late\n```\nx\n```\n",
            "flydsl: 0.3.2",
            "outside `## Code`",
        ),
        # a numbered heading of the text does not shift the entries' numbers
        (
            "### 1. A step\n## Code\n" + ENTRY.format(n=1) + ENTRY.format(n=2),
            "flydsl: 0.3.2",
            "outside `## Code`",
        ),
        # neither a heading that starts with a decimal nor a line of an excerpt is an entry
        ("## Code\n" + ENTRY.format(n=1) + "## Notes\n### 1.5× over the baseline\n", "flydsl: 0.3.2", None),
        (
            "## Code\n" + ENTRY.format(n=1).replace("total", "### 2. a line of it\ntotal"),
            "flydsl: 0.3.2",
            None,
        ),
        ("", "flydsl: 0.3.2\nsources:\n  - cases/a.md", "a case page lists no case page"),
    ],
)
def test_a_case_page_numbers_its_code_entries(tmp_path, monkeypatch, code, pin, expected):
    errors = _book(tmp_path, monkeypatch, {"cases/a.md": _case(code, pin)})("cases/a.md")
    assert [expected in message for message in errors] == ([True] if expected else []), errors


@pytest.mark.parametrize(
    ("table", "expected"),
    [
        ("| `kernel_1.py` | FlyDSL, m 1–16 |\n| `kernel_2/` (`kernel.py`) | Gluon, m 32 |\n", None),
        ("| `kernel_1.py` | FlyDSL, m 1–16 |\n", "`sources/a/kernel_2` has no row"),
        (
            "| `kernel_1.py` | FlyDSL |\n| `kernel_2/` | Gluon |\n| `kernel_3.py` | Triton |\n",
            "names `kernel_3.py`, which is not",
        ),
        ("| `kernel_1.py` | 482 |\n| `kernel_2/` | Gluon, m 32 |\n", "says `482` in its second column"),
    ],
)
def test_a_case_page_says_what_each_whole_kernel_it_carries_is(tmp_path, monkeypatch, table, expected):
    head = "\n| File under `sources/a/` | Kernel |\n|---|---|\n"
    pages = {
        "cases/a.md": _case(ONE_ENTRY + head + table),
        "cases/sources/.gitignore": "/*/\n!/a/\n",  # the folder is a committed one
        "cases/sources/a/kernel_1.py": "x = 1\n",
        "cases/sources/a/kernel_2/kernel.py": "x = 2\n",
        "cases/sources/a/__pycache__/kernel_1.pyc": "",
    }
    errors = _book(tmp_path, monkeypatch, pages)("cases/a.md")
    assert [expected in message for message in errors] == ([True] if expected else []), errors


def test_a_section_cited_in_a_case_is_a_heading_not_a_line_of_its_code(tmp_path, monkeypatch):
    case = _case("## Code\n" + ENTRY.format(n=1).replace("total", "# 2. accumulate the partials\ntotal"))
    page = TECHNIQUE.format(backing="sources:\n  - cases/a.md", text="The fold: `../cases/a.md` §2.")
    errors = _book(tmp_path, monkeypatch, {"cases/a.md": case, "gemm/fold.md": page})("gemm/fold.md")
    assert ["has no section 2" in message for message in errors] == [True], errors


def test_a_case_page_is_a_page_of_kind_case_in_the_cases_folder(tmp_path, monkeypatch):
    technique = TECHNIQUE.format(backing="sources:\n  - ROCm/FlyDSL@v0.3.2", text="")
    errors = _book(tmp_path, monkeypatch, {"gemm/a.md": _case(), "cases/fold.md": technique})
    for rel in ("gemm/a.md", "cases/fold.md"):
        assert ["goes in `cases/`" in message for message in errors(rel)] == [True], rel


def test_a_case_page_is_linked_from_an_op_index_or_a_language_entry_page(tmp_path, monkeypatch):
    pages = {
        "cases/in_index.md": _case(),
        "cases/in_entry.md": _case(),
        "cases/listed_only.md": _case(),
        "cases/INDEX.md": "# Cases\n\n[a](in_index.md) [b](in_entry.md) [c](listed_only.md)\n",
        "gemm/INDEX.md": "# GEMM\n\n| N 64 | `../cases/in_index.md` |\n\n<!-- ../cases/listed_only.md -->\n"
        "cases/listed_only.md was withdrawn.\n\n```\nls ../cases/listed_only.md\n```\n",
        "hip/SKILL.md": "---\nname: x\ndescription: y\n---\n\n# HIP\n\n[one](../cases/in_entry.md)\n",
    }
    _book(tmp_path, monkeypatch, pages)
    issues = book_lint.unrouted_cases([tmp_path / rel for rel in sorted(pages)])
    assert [(issue.level, issue.path) for issue in issues] == [("error", "cases/listed_only.md")]


def test_a_cited_evidence_line_of_another_page_has_to_exist(tmp_path, monkeypatch):
    card = TECHNIQUE.format(backing="sources:\n  - ROCm/FlyDSL@v0.3.2", text="")
    card += "- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=3, timer] 1.2\n- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=3, timer] 1.3\n"
    cites = (
        "Kept (`../gemm/fold.md` §2, its E2 and E3).\n\n"  # both exist
        "Level at 256 (`../gemm/fold.md` E2, E7).\n\n"  # line 3 of the text: E7 does not
        "The card timed it (`../gemm/fold.md` § Cost and risk, E1–E3 there).\n\n"  # line 5: E1 does not, said once
        "Its E8M0 scale; its E9 names no page; `other.md` E4 is no page of the book.\n\n"
        "```\n# e.g. `../gemm/fold.md` E9\n```\n\n<!-- `../gemm/fold.md` E8 -->\n"  # an example, not a citation
    )
    pages = {"gemm/fold.md": card, "cases/a.md": _case().replace("## Result\n", "## Result\n\n" + cites)}
    _book(tmp_path, monkeypatch, pages)
    issues = book_lint.dead_citations([tmp_path / rel for rel in sorted(pages)])
    first = (
        book_lint.read_page(tmp_path / "cases/a.md")
        .text.splitlines()
        .index("Kept (`../gemm/fold.md` §2, its E2 and E3).")
        + 1
    )
    assert sorted((issue.path, issue.line - first, issue.message.rsplit(" ", 1)[-1]) for issue in issues) == [
        ("cases/a.md", 2, "E7"),
        ("cases/a.md", 4, "E1"),
    ]


def test_only_a_case_pins_triton_outside_the_triton_folder(tmp_path, monkeypatch):
    technique = TECHNIQUE.format(backing="sources:\n  - ROCm/FlyDSL@v0.3.2", text="")
    page = technique.replace("flydsl: 0.3.2", "triton: 3.8.0")
    errors = _book(tmp_path, monkeypatch, {"gemm/fold.md": page})("gemm/fold.md")
    assert ["lacks `flydsl`" in message for message in errors] == [True], errors


def test_stale_skips_a_case_that_pins_triton_or_hip_alone(tmp_path, monkeypatch):
    pages = {
        "cases/fly.md": _case(pin="flydsl: 0.3.1"),
        "cases/tri.md": _case(pin="triton: 3.8.0"),
        "cases/both.md": _case(pin="flydsl: 0.3.1\ntriton: 3.8.0"),
        "cases/hip.md": _case(pin="hip: 7.15"),
    }
    errors = _book(tmp_path, monkeypatch, pages)
    assert not [message for message in errors("cases/hip.md") if "front matter lacks" in message]
    assert book_lint.stale([tmp_path / rel for rel in sorted(pages)], "0.3.2") == [
        "cases/both.md: flydsl 0.3.1",
        "cases/fly.md: flydsl 0.3.1",
    ]


def test_the_query_tool_lists_a_case_page_whatever_the_length_of_its_title(tmp_path, monkeypatch):
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    (tmp_path / "cases").mkdir()
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis/case_kernels.json").write_text("{}")
    front = f'title: "{"a long title " * 60}"\nkind: case\nops: [gemm]\ndtypes: [bf16]'
    (tmp_path / "cases/a.md").write_text(f"---\n{front}\n---\n\n# A\n")
    monkeypatch.setattr(advise, "BOOK", tmp_path)
    monkeypatch.setattr(advise, "HERE", tmp_path / "analysis")
    assert [page["stem"] for page in advise.case_pages()] == ["a"]


def test_the_query_tool_finds_comparisons_recorded_under_the_ops_plain_name_or_its_family(
    tmp_path, monkeypatch
):
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    def point(op, decision):
        record = {
            "op": op,
            "decision": decision,
            "place": {"hidden_size": 6144, "n_tokens": 4},
            "check": "checks/x",
        }
        return json.dumps(record)

    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "points.jsonl").write_text(
        "\n".join([point("rms_norm", "fold"), point("norm_family", "threads"), point("gemm", "tile")]) + "\n"
    )
    monkeypatch.setattr(advise, "BOOK", tmp_path)
    places = [{"op": "rmsnorm", "hidden_size": 6144, "n_tokens": 4}]
    assert [name for _, name, _ in advise.nearest_points(places, "rmsnorm", "norm_family")] == ["fold"]
    # nothing under the op's own name: what is recorded under its family stands in
    assert [name for _, name, _ in advise.nearest_points(places, "rmsnorm_with_add", "rms_norm")] == ["fold"]
    assert advise.nearest_points(places, "rmsnorm_with_add") == []


def test_the_query_tool_lists_a_page_that_states_the_shape_whatever_its_language(monkeypatch):
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    pages = [
        {"stem": name, "flydsl": name.startswith("fly")}
        for name in ("fly_a", "fly_b", "fly_c", "gluon_exact")
    ]
    fits = {
        "fly_a": (False, 0.4, ""),
        "fly_b": (False, 0.6, ""),
        "fly_c": (False, 0.8, ""),
        "gluon_exact": (True, 0.0, ""),
    }
    monkeypatch.setattr(advise, "case_pages", lambda: pages)
    monkeypatch.setattr(advise, "case_fit", lambda raw, page: fits[page["stem"]])
    assert [page["stem"] for page, _, _ in advise.nearest_cases({}, 2)] == ["gluon_exact", "fly_a"]


def test_the_query_tool_lists_the_pages_the_ops_own_case_names_before_pages_of_related_ops(monkeypatch):
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    text = "Nearest structures: [split](c_split.md), `../cases/d_logits.md` and [itself](own.md)."
    pages = [{"stem": "own", "text": text}] + [
        {"stem": stem, "text": ""} for stem in ("b_word", "c_split", "d_logits", "e_unrelated")
    ]
    fits = {
        "own": (True, -1.0, "this shape"),
        "b_word": (False, 10.5, "shares a word"),
        "c_split": (False, 11.0, "x"),
    }
    monkeypatch.setattr(advise, "case_pages", lambda: pages)
    monkeypatch.setattr(advise, "case_fit", lambda raw, page: fits.get(page["stem"]))
    ranked = advise.nearest_cases({}, 4)
    assert [page["stem"] for page, _, _ in ranked] == ["own", "c_split", "d_logits", "b_word"]
    assert [note for _, _, note in ranked[1:3]] == [
        "x; a page above links it",
        "of another op: a page above links it (a neighbour in the pipeline, or a design it sets apart)",
    ]
    # an op whose name shares no word with any page: the pages of its family, the nearest names first
    family = [
        {"stem": "dense_mla_heads", "ops": ["mla"], "contracts": ["a"]},
        {"stem": "sparse_mla_pool", "ops": ["mla", "attention"], "contracts": ["b"]},
        {"stem": "gemm_small", "ops": ["gemm"], "contracts": ["c"]},
    ]
    monkeypatch.setattr(advise, "case_pages", lambda: family)
    monkeypatch.setattr(advise, "case_fit", lambda raw, page: None)
    task = {"contract_id": "sparse_prefill_mxfp8@1.0", "op_type": "mla_prefill"}
    assert [page["stem"] for page, _, _ in advise.nearest_cases(task, 5)] == [
        "sparse_mla_pool",
        "dense_mla_heads",
    ]


def test_the_query_tool_judges_a_delivered_kernel_by_what_it_stored_near_the_tasks_sizes():
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    def kernel(sizes, text="def run(a, b, out): return gemm(a, b, out)"):
        return {
            "axes": {"m": {"type": "var"}},
            "workloads": [{"axes": {"m": m}, "speedup": speedup} for m, speedup in sizes],
            "kernel": {"sources": [{"path": "kernel.py", "content": text}]},
        }

    task = kernel([(8, None), (64, None), (4096, None)])
    wide = kernel([(8, 0.4), (64, 0.9), (4096, 0.8)])  # built near every size, under its baseline at each
    narrow = kernel([(64, 1.3), (512, 0.7)])  # built near one size, and won there
    assert advise.coverage(task, wide) == (3, 3)
    assert advise.stored_near(task, wide) == [0.4, 0.9, 0.8]
    assert advise.stored_near(task, narrow) == [None, 1.3, None]  # m 512 is near none of the task's sizes
    assert advise.near_verdict(task, wide) == (
        "at its 3 sizes within half an octave of this task's it stored 0.4..0.9 over its baseline, "
        "0 of them at 1.05 or more"
    )
    assert advise.near_verdict(task, kernel([(100000, 2.0)])) == ""
    # every size of the kernel's own near one of the task's counts, not only the nearest to each
    dense = kernel([(48, 1.1), (56, 1.0), (64, 1.2), (80, 0.9), (700, 2.0)])
    assert advise.sizes_near(task, dense) == [1.1, 1.0, 1.2, 0.9]
    assert advise.near_verdict(task, narrow) == (
        "at its one size within half an octave of this task's it stored 1.3 over its baseline"
    )

    # kernels of one shape share a baseline: their stored times compare, size by size
    def timed(sizes):
        return {
            "axes": {"m": {"type": "var"}},
            "workloads": [{"axes": {"m": m}, "speedup": 1.1, "microseconds": us} for m, us in sizes],
            "kernel": {"sources": [{"path": "kernel.py", "content": "def run(): pass"}]},
        }

    own = timed([(100, 10.0), (240, 16.0), (336, 19.4)])
    rival = timed(
        [(100, 9.0), (240, 15.9), (2000, 50.0)]
    )  # 10% under at m 100, inside two runs' spread at m 240
    assert advise.lower_than_own(own, rival) == [True, False, False]
    # m 120 is no size of the task's: nothing to compare
    assert advise.lower_than_own(own, timed([(120, 9.0)])) == [None, None, None]
    assert advise.times_beside_own(own, rival) == (
        "stored time beside this task's own kernel's at the 2 sizes they share (one run each, in separate runs, "
        "whose baseline times can differ): lower at 2 of them; m 100: 9 against 10 us; m 240: 15.9 against 16 us"
    )
    assert advise.times_beside_own(own, timed([(2000, 50.0)])) == ""
    # a text that shares no size with the task's kernel is read beside the task's text in its other definitions
    assert advise.times_beside_own(own, timed([(2000, 50.0)]), also=(timed([(2000, 40.0), (8, 5.0)]),)) == (
        "stored time beside this task's own text (in another definition of it)'s at the one size they share "
        "(one run each, in separate runs): m 2000: 50 against 40 us"
    )
    assert advise.times_beside_own(own, rival, also=(timed([(2000, 40.0)]),)).startswith(
        "stored time beside this task's own kernel's at the 2 sizes"
    )
    # a size 6% away is a neighbour, not a size the two share; one 0.3% away is the same size
    assert advise.times_beside_own(timed([(136, 48.1)]), timed([(128, 27.3)])) == ""
    assert advise.lower_than_own(timed([(136, 48.1)]), timed([(128, 27.3)])) == [None]
    assert advise.lower_than_own(timed([(335, 19.4)]), timed([(336, 14.5)])) == [True]
    # the task's sizes outside the ranges a page's regimes state
    assert advise.outside_regimes("M 1-384, M 893-16384", timed([(100, 1.0), (385, 1.0), (480, 1.0)])) == (
        " (this task's m 385..480, 2 of its sizes, lie outside these: see `## Counter-signals`)"
    )
    assert advise.outside_regimes("M 1-384", own) == "" and advise.outside_regimes("tokens 4-160", own) == ""
    # two texts of one design share most of their lines, whatever the definitions are called
    body = "\n".join(f"    value_{i} = load(a, index + {i})" for i in range(10))
    mine = kernel([(8, 1.0)], f"def run(a, b, out):\n{body}\n    store(out, value_9)")
    sibling = kernel(
        [(8, 1.0)], f"def run(a, b, out):\n{body}\n    store(out, value_0 + value_9)  # another fold"
    )
    assert advise.shared_lines(mine, sibling) > 0.8
    assert advise.shared_lines(mine, wide) == 0.0
    assert advise.same_text(advise.code_lines(mine), advise.code_lines(sibling))
    # texts of several files share library files across designs: the entry file tells two designs apart
    library = "\n".join(f"    stage_{i} = build(tile, {i}, waves)" for i in range(200))
    plan_a = "\n".join(f"    plan_{i} = fold(split, {i})" for i in range(50))
    plan_b = "\n".join(f"    plan_{i} = merge(launch, {i})" for i in range(50))

    def text(plan):
        sources = [{"path": "kernel.py", "content": plan}, {"path": "stages.py", "content": library}]
        return {"kernel": {"entry_point": "kernel.py::run", "sources": sources}}

    assert advise.shared_lines(text(plan_a), text(plan_b)) == 0.8
    assert advise.design_share(text(plan_a), text(plan_b)) == 0.0
    assert advise.design_share(text(plan_a), text(plan_a)) == 1.0
    # which files differ: the plan alone, or builders under it too
    assert advise.files_apart(text(plan_a), text(plan_b)) == (1, 2, True)
    assert advise.other_plan(text(plan_a), text(plan_b)) == (
        "the same library files under another plan or other tables"
    )
    changed = text(plan_b)
    changed["kernel"]["sources"][1] = {"path": "stages.py", "content": library + "\n    extra = relaxed(add)"}
    assert advise.other_plan(text(plan_a), changed).startswith(
        "2 of its 2 files differ from this task's, the entry file and 1 of the library"
    )
    # an earlier text the task's entry file holds nearly whole is the task's design, whatever the task added
    longer = text(plan_a + "\n" + plan_b)
    assert (
        advise.design_share(longer, text(plan_a)) == 0.5 and advise.held_by_own(longer, text(plan_a)) == 1.0
    )
    # what is printed: a share rounded down, a small distance with two decimals
    assert advise.share_of(0.896) == "89%" and advise.share_of(0.9) == "90%"
    assert advise.octs(0.026) == "0.03" and advise.octs(0.0) == "0.0" and advise.octs(2.44) == "2.4"
    # two GEMM shapes' stored times compare by flops a second
    gemm = {"axes": {"n": {"type": "const", "value": 2112}, "k": {"type": "const", "value": 7168}}}
    assert advise.flop_rate(gemm, {"axes": {"m": 4712}, "microseconds": 111.0}) == 4712 * 2112 * 7168 / 111.0
    assert advise.flop_rate(gemm, {"axes": {"m": 4712}}) is None
    # a host entry of a few lines is no design: the files it calls are compared
    call_a, call_b = "    return aggregate(rows, bank)", "    return aggregate(rows, bank, addend)"
    assert advise.design_share(text(call_a), text(call_b)) == advise.shared_lines(text(call_a), text(call_b))
    assert advise.design_share(text(call_a), text(call_b)) > 0.9
    assert advise.design_share(mine, sibling) == advise.shared_lines(
        mine, sibling
    )  # one file: the whole text
    assert not advise.same_text(advise.code_lines(mine), advise.code_lines(wide))
    assert advise.text_key(mine) != advise.text_key(sibling) and advise.text_key(wide) == advise.text_key(
        task
    )


def test_the_query_tool_names_definitions_of_the_task_shape_that_hold_no_kernel(tmp_path):
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    def definition(workloads, sources):
        return {
            "contract_id": "gemm@1.0",
            "name": "gemm_n512_k256",
            "axes": {
                "n": {"type": "const", "value": 512},
                "k": {"type": "const", "value": 256},
                "m": {"type": "var"},
            },
            "workloads": [{"axes": {"m": m}} for m in workloads],
            "kernel": {"sources": sources},
        }

    folder = tmp_path / "aklr" / "ops" / "gemm" / "impls" / "flydsl" / "gemm_n512_k256"
    folder.mkdir(parents=True)
    task = definition([1, 2], [{"path": "kernel.py", "content": "def run(): pass"}])
    (folder / "a.json").write_text(json.dumps(task))
    (folder / "b.json").write_text(json.dumps(definition([4096, 8192], [])))
    (folder / "c.json").write_text(
        json.dumps(definition([1, 2], []))
    )  # the task's own sizes: the task itself
    found = advise.empty_twins(task, tmp_path)
    assert [path.name for _, path in found] == ["b.json"]


def test_the_query_tool_sends_a_reader_to_a_page_counter_signals():
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    page = {
        "path": "cases/x.md",
        "text": "# t\n\n## Counter-signals\n\n- **Weak at m 8.** It splits.\n  more\n"
        "- **What to try:** a row.\n\n## Mechanism\n- **Not this.** x\n",
    }
    assert advise.counter_leads(page) == (3, ["Weak at m 8", "What to try"])
    assert advise.counter_leads({"path": "cases/y.md", "text": "# t\n## Result\n"}) == (0, [])


def test_the_query_tool_reads_the_ops_a_page_is_about():
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    # the contracts the mapping declares, and those of the kernels it maps as whole kernels
    per_row = next(
        page for page in advise.case_pages() if page["stem"] == "a8w8_per_row_scales_n6288_k7168_m8_8192"
    )
    assert advise.page_ops(per_row) == frozenset({"gemm_a8w8"})
    sweep = next(page for page in advise.case_pages() if page["stem"] == "a8w8_n4096_k_sweep")
    assert "gemm_a8w8_blockwise_scaled" in advise.page_ops(sweep) and "gemm_a8w8" not in advise.page_ops(
        sweep
    )


def test_the_query_tool_names_the_fastest_arm_where_one_arm_was_raced_against_several():
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    def point(batch, other, ratio, winner):
        return (0.0, {"place": {"batch": batch}, "labels": ["pick", other], "ratio": ratio, "winner": winner})

    items = [
        point(64, "4 tiles", 1.116, "a"),
        point(64, "8 tiles", 1.082, "a"),
        point(96, "4 tiles", 0.979, "b"),
        point(96, "8 tiles", 0.920, "b"),
    ]
    assert advise.fastest_along(items) == (
        'the fastest of the arms raced at each place: batch 64: "pick"; '
        'batch 96: "8 tiles", 8.7% faster than "pick"'
    )
    assert advise.fastest_along(items[:1] + items[2:3]) == ""  # one pair a place: `winners_along` says it
    # an arm that tied the pick is named beside it, and a place where every pair tied names no fastest arm
    level = [
        point(64, "4 tiles", 1.01, "tie"),
        point(64, "8 tiles", 1.2, "a"),
        point(96, "4 tiles", 1.0, "tie"),
        point(96, "8 tiles", 0.99, "tie"),
    ]
    assert advise.fastest_along(level) == (
        'the fastest of the arms raced at each place: batch 64: "pick" (no difference from "4 tiles"); '
        "batch 96: no difference"
    )
    # a small lead over an arm that another arm tied does not tell the three apart
    close = [point(16, "no remap", 1.0, "tie"), point(16, "bijection", 0.9766, "b")]
    close += [point(112, "no remap", 0.9174, "b"), point(112, "bijection", 0.939, "b")]
    assert advise.fastest_along(close) == (
        'the fastest of the arms raced at each place: batch 16: "bijection", 2.4% faster than "pick" (a small gap, '
        'and "no remap" read no difference from "pick"); batch 112: "no remap", 9.0% faster than "pick"'
    )
    # two arms under one label, and two sizes of one kernel, are not read as a choice between two candidates
    twice = {"labels": ["FlyDSL MoE", "FlyDSL MoE"], "ratio": 1.02, "winner": "a"}
    assert advise.outcome(twice).startswith(
        '"FlyDSL MoE (the first of two the page times under this label)" 2.0%'
    )
    wide = {"labels": ["32 splits", "16 splits"], "ratio": 1.314, "winner": "a"}
    assert advise.outcome(wide) == '"32 splits" 31.4% faster (23.9% less time) than "16 splits"'
    # between two arms each wins somewhere, and a third was raced too: the summary says it is of those two
    three = [
        (0.0, {"place": {"q": 1}, "labels": ["x", "y"], "ratio": 1.2, "winner": "a"}),
        (0.0, {"place": {"q": 32}, "labels": ["x", "y"], "ratio": 0.8, "winner": "b"}),
        (0.0, {"place": {"q": 6}, "labels": ["z", "x"], "ratio": 1.1, "winner": "a"}),
    ]
    assert advise.winners_along(three).startswith(
        "between two of the arms raced (the lines above have the others) the winner changes along q: "
    )
    sizes = {"labels": ["m=128", "m=256"], "ratio": 1.404, "winner": "a"}
    assert advise.outcome(sizes) == (
        '"m=256" takes 40.4% longer than "m=128" (the time along m, not a choice between two kernels)'
    )


def test_the_query_tool_prints_the_measured_line_of_the_tasks_own_output_dtype():
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    front = (
        'measured:\n  - {metric: "speedup", value: "bf16 out: 1.2", gpu: MI355X, workload: "hidden 7168, 8 rows"}\n'
        '  - {metric: "speedup with its fp8 output", value: "1.6", gpu: MI355X, workload: "hidden 7168, 8 rows"}\n'
    )
    task = {
        "name": "res_quant_hidden7168",
        "axes": {"hidden": {"type": "const", "value": 7168}},
        "inputs": {"x": {"dtype": "bfloat16"}},
        "outputs": {"out": {"dtype": "float8_e4m3fn"}},
    }
    # the line keeps what the page says the number is: its metric, with the qualifier in it
    assert advise.case_measured({"front": front}, task) == [
        "measured on hidden 7168, 8 rows: 1.6 [speedup with its fp8 output]"
    ]
    # an entry whose metric is not quoted is read too
    bare = 'measured:\n  - {metric: speedup, value: "1.2", gpu: MI355X, workload: "m 1-64"}\n'
    assert advise.case_measured({"front": bare}, task) == ["measured: 1.2 [speedup]"]
    assert advise.clip("a table row that halves the segments", 20) == "a table row that..."
    # a line that states an axis with a word of its name is nearer than one that only holds the number
    inter = (
        'measured:\n  - {metric: "s", value: "1.1", gpu: MI355X, workload: "inter 256, m 512, 1024"}\n'
        '  - {metric: "s", value: "1.6", gpu: MI355X, workload: "inter 512, m 2048"}\n'
    )
    moe = {"name": "moe_inter_dim512", "axes": {"inter_dim": {"type": "const", "value": 512}}, "outputs": {}}
    assert advise.case_measured({"front": inter}, moe) == ["measured on inter 512, m 2048: 1.6 [s]"]
    # a task neither line is nearer to gets both, the page's first two
    plain = {**task, "name": "res_hidden7168", "outputs": {"out": {"dtype": "float32"}}}
    assert advise.case_measured({"front": front}, plain) == [
        "measured on hidden 7168, 8 rows: bf16 out: 1.2 [speedup]",
        "measured on hidden 7168, 8 rows: 1.6 [speedup with its fp8 output]",
    ]
    assert advise.case_measured({"front": "title: x\n"}, task) == []
    # a value of several parts starts with the part about the task's variant, which the name spells
    parts = 'metric: s, value: "8 tokens, no window: 1.2; 7 tokens, window 2047: 0.9", workload: "batch 1-8"'
    windowed = {
        "name": "attention_max_q7_window2047_heads16",
        "axes": {"heads": {"type": "const", "value": 16}},
    }
    assert advise.case_measured({"front": f"measured:\n  - {{{parts}}}\n"}, windowed) == [
        "measured: 7 tokens, window 2047: 0.9; 8 tokens, no window: 1.2 [s]"
    ]
    # sizes are told along the axis the pages use, not the first one the schema declares
    both = {"axes": {"total_q": {"type": "var"}, "batch": {"type": "var"}, "pool": {"type": "var"}}}
    both["workloads"] = [
        {"axes": {"total_q": 7 * b, "batch": b, "pool": 64}, "speedup": s} for b, s in ((1, 0.9), (2, 1.2))
    ]
    assert advise.varying_values(both) == ("batch", [1, 2])
    assert advise.weak_runs(both) == "batch 1 (0.9)"


def test_the_query_tool_ranks_a_page_of_the_op_by_the_nearest_kernel_it_covers(monkeypatch):
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    def kernel(name, dim):
        return {"name": f"{name}_dim{dim}", "axes": {"dim": {"type": "const", "value": dim}}}

    pages = [
        {"stem": stem, "flydsl": True, "pins": {"flydsl"}, "kernels": [pattern]}
        for stem, pattern in (
            ("a_far", "moe_plain_dim512"),
            ("b_other", "moe_gated_*"),
            ("c_near", "moe_plain_dim2*"),
        )
    ] + [{"stem": "d_none", "flydsl": True, "pins": {"flydsl"}, "kernels": ["moe_none_*"]}]
    monkeypatch.setattr(advise, "case_pages", lambda: pages)
    monkeypatch.setattr(advise, "case_fit", lambda raw, page: (False, 0.0, "at other shapes"))
    task = kernel("moe_plain", 1024)
    delivered = [
        (1.0, kernel("moe_plain", 512), Path("1.json")),
        (0.0, kernel("moe_gated", 1024), Path("2.json")),
        (1.0, kernel("moe_plain", 2048), Path("3.json")),
        (0.5, kernel("moe_plain", 2896), Path("4.json")),
    ]
    # with no delivered kernels at hand the pages of the op are equally near: by name
    assert [page["stem"] for page, _, _ in advise.nearest_cases(task, 4)] == [
        "a_far",
        "b_other",
        "c_near",
        "d_none",
    ]
    # with them: the task's variant first, the nearer kernel first; a page that covers none before another variant's
    ranked = advise.nearest_cases(task, 4, delivered)
    assert [page["stem"] for page, _, _ in ranked] == ["c_near", "a_far", "d_none", "b_other"]
    assert [note for _, _, note in ranked] == [
        "written for this op at other shapes: the nearest kernel it covers is 0.5 octaves from this task",
        "written for this op at other shapes: the nearest kernel it covers is 1.0 octaves from this task",
        "at other shapes",
        "written for this op at other shapes: the nearest kernel it covers is 0.0 octaves from this task, "
        "in another variant of the op",
    ]
    # a page with kernels in the task's language comes before a nearer one in another language, after the variant
    pages[2]["pins"] = {"triton"}
    assert [page["stem"] for page, _, _ in advise.nearest_cases(task, 4, delivered)] == [
        "a_far",
        "d_none",
        "c_near",
        "b_other",
    ]
    gluon = {**task, "kernel": {"language": "triton"}}
    assert [page["stem"] for page, _, _ in advise.nearest_cases(gluon, 2, delivered)] == ["c_near", "a_far"]


def test_a_case_page_maps_its_kernels_in_a_file_of_its_own(tmp_path):
    (tmp_path / "analysis/cases").mkdir(parents=True)
    record = {
        "contracts": ["bmm"],
        "kernels": ["bmm_n128_*"],
        "sources": {"kernel_1.py": {"kernel": {"dir": f"{NAME}/plugins/x/impls/hip/x"}}},
    }
    (tmp_path / "analysis/cases/a.json").write_text(json.dumps(record))
    (tmp_path / "analysis/cases/b.json").write_text(json.dumps({"contracts": ["gemm"], "kernels": []}))
    assert book_lint.mapped_kernels(tmp_path) == {"a": ("kernel_1.py",)}
    assert book_sources.mapping(tmp_path) == {"a": record["sources"]}
    assert set(book_case_kernels.case_table(tmp_path)) == {"a", "b"}


def test_a_stored_pair_a_case_page_cites_is_looked_for_in_the_kernels_it_covers(tmp_path):
    (tmp_path / "analysis/cases").mkdir(parents=True)
    (tmp_path / "cases").mkdir()
    root = tmp_path / "checkout"
    x, v = f"{NAME}/plugins/x/impls/hip/other_k/x.json", f"{NAME}/plugins/x/impls/flydsl/other_v/v.json"
    for rel, text in ((x, "x = 1"), (v, "v = 1")):
        (root / rel).parent.mkdir(parents=True)
        (root / rel).write_text(json.dumps({"kernel": {"sources": [{"path": "kernel.py", "content": text}]}}))
    record = {
        "contracts": ["bmm"],
        "kernels": ["bmm_n128_*"],
        "sources": {"kernel_1.py": {"kernel": {"dir": str(Path(x).parent)}}},
    }
    (tmp_path / "analysis/cases/a.json").write_text(json.dumps(record))
    evidence = (
        "\n## Evidence\n\n"
        "- E1 [2026-12, gfx950, N=1, stored with the kernels] 8: 1.074 (48.0); 16: 1.2 (50.1); 32: 1.31 (61.0)\n"
        "- E2 [2026-12, gfx950, N=5, timed here] 8: 9.999 (1.0)\n"
    )
    (tmp_path / "cases/a.md").write_text("---\nkind: case\nops: [bmm]\n---\n" + evidence)
    (tmp_path / "cases/g.md").write_text("---\nkind: case\nops: [gemm]\n---\n" + evidence)
    measured = [
        (
            x,
            "other",
            "other_k",
            "bmm",
            {(1.074, 48.0)},
            "hip",
        ),  # the definition a whole kernel comes from
        (
            "y.json",
            "bmm",
            "bmm_n128_k64",
            "bmm",
            {(1.2, 50.1)},
            "flydsl",
        ),  # of its contract, matched by its pattern
        ("z.json", "bmm", "bmm_n256_k64", "bmm", {(1.31, 61.0)}, "flydsl"),  # of its contract, not matched
        (
            "w.json",
            "gemm",
            "gemm_n8_k8",
            "gemm",
            {(1.31, 61.0)},
            "flydsl",
        ),  # a GEMM definition: a GEMM page's
    ]
    table = book_case_kernels.case_table(tmp_path)
    assert book_case_kernels.drifted(tmp_path, table, measured, root) == [
        "cases/a.md E1: 1 of its 3 speedup (µs) pairs are not stored with the kernels the page covers: 1.31 (61.0)",
        "cases/g.md E1: 2 of its 3 speedup (µs) pairs are not stored with the kernels the page covers: "
        "1.074 (48.0), 1.2 (50.1)",
    ]
    # a page whose Evidence lines all cite stored values: its tables are read too, a row or a column of each
    tables = (
        "| Tokens | 8 | 16 |\n|---|---|---|\n| Speedup | 1.074 | 1.5 |\n| Kernel, µs | 48.0 | 50.0 |\n\n"
        "| Tokens | Stored speedup | Stored µs |\n|---|---|---|\n| 32 | 1.31 | 61.0 |\n| 64 | 1.2, 1.3 | 50.1, 2.0 |\n"
    )
    stored = "\n## Evidence\n\n- E1 [2026-12, gfx950, N=1, stored with the kernels] 8: 1.074 (48.0)\n"
    (tmp_path / "cases/t.md").write_text("---\nkind: case\nops: [bmm]\n---\n\n" + tables + stored)
    (tmp_path / "analysis/cases/t.json").write_text(
        json.dumps({"sources": {"kernel_1.py": {"kernel": {"dir": str(Path(v).parent)}}}})
    )
    both = [*measured, (v, "other", "other_v", "bmm", {(1.074, 48.0), (1.31, 61.0)}, "flydsl")]
    assert [line for line in book_case_kernels.drifted(tmp_path, table, both, root) if "/t.md" in line] == [
        "cases/t.md the text: 1 of its 3 speedup (µs) pairs are not stored with the kernels the page covers: 1.5 (50.0)"
    ]
    (tmp_path / "cases/t.md").unlink()
    (tmp_path / "analysis/cases/t.json").unlink()
    # the page gives a version for the language of each whole kernel it carries
    assert book_case_kernels.unpinned(tmp_path, measured, root=root) == [
        "cases/a.md: no `hip` in its front matter"
    ]
    pinned = (
        (tmp_path / "cases/a.md").read_text().replace("kind: case", "kind: case\nhip: 7.15\nflydsl: 0.3.2")
    )
    (tmp_path / "cases/a.md").write_text(pinned)
    assert book_case_kernels.unpinned(tmp_path, measured, root=root) == []
    # a page is not checked against a FlyDSL one of its whole kernels does not run on
    assert book_case_kernels.unpinned(tmp_path, measured, {x: "0.3.2"}, root) == []
    assert book_case_kernels.unpinned(tmp_path, measured, {x: "0.4.2", "y.json": "0.5.0"}, root) == [
        "cases/a.md: pins FlyDSL 0.3.2, and a whole kernel of it requires 0.4.2"
    ]


def test_the_check_of_the_case_mappings_reports_what_the_kernels_moved_away_from(
    tmp_path, monkeypatch, capsys
):
    book, root = tmp_path / "book", tmp_path / "checkout"
    kept = [f"value_{n} = load_weight_tile(row={n}, column=0)" for n in range(12)]
    lines = "\n".join(kept)
    definitions = {
        "flydsl/moe_a/1.json": ("moe", "moe_a", "flydsl", lines),
        "hip/moe_b/2.json": ("moe", "moe_b", "hsaco", "import torch\n"),
    }
    for rel, (contract, name, language, content) in definitions.items():
        path = root / NAME / "plugins/x/impls" / rel
        path.parent.mkdir(parents=True)
        kernel = {"language": language, "sources": [{"path": "kernel.py", "content": content}]}
        path.write_text(json.dumps({"contract_id": f"{contract}@1.0", "name": name, "kernel": kernel}))
    excerpt = "## Code\n\n### 1. The loads\n\n```python\n" + lines + "\n# a comment of the page ...\n```\n"
    gone = excerpt.replace("load_weight_tile", "load_weight_strip")
    hsaco = f"{NAME}/plugins/x/impls/hip/moe_b/2.json"
    pages = {
        "same": (excerpt, {"contracts": ["moe"], "kernels": ["moe_a"]}),
        "rebuilt": (gone, {"contracts": ["moe"], "kernels": ["moe_a"]}),
        "built": (
            "",
            {
                "contracts": ["moe"],
                "kernels": ["moe_b"],
                "sources": {"kernel_1.py": {"kernel": {"dir": str(Path(hsaco).parent)}}},
            },
        ),
    }
    (book / "cases").mkdir(parents=True)
    (book / "analysis/cases").mkdir(parents=True)
    for page, (body, record) in pages.items():
        (book / f"cases/{page}.md").write_text("---\nkind: case\nops: [moe]\nflydsl: 0.3.2\n---\n\n" + body)
        (book / f"analysis/cases/{page}.json").write_text(json.dumps(record))
    monkeypatch.setattr(book_case_kernels, "BOOK", book)
    monkeypatch.setattr(sys, "argv", ["book_case_kernels.py", str(root)])
    # the page's own comment and its elision are not lines of a source
    assert book_case_kernels.excerpt_lines(book / "cases/same.md") == set(kept)
    assert book_case_kernels.main() == 0
    out = capsys.readouterr().out
    assert "STALE cases/rebuilt.md: 0 of its 12 excerpt lines are in the kernels delivered" in out
    assert "STALE cases/same.md" not in out
    # a built HIP kernel is pinned as HIP
    assert "PIN cases/built.md: no `hip` in its front matter" in out
    assert "3 case pages listed, 0 wrong entries" in out
    # a pattern that matches no definition, a contract with none and a mapping for no page fail the check
    wrong = {"contracts": ["moe", "gone"], "kernels": ["moe_c*"]}
    (book / "analysis/cases/same.json").write_text(json.dumps(wrong))
    (book / "analysis/cases/nopage.json").write_text(json.dumps({"contracts": ["moe"]}))
    assert book_case_kernels.main() == 1
    out = capsys.readouterr().out
    assert "WRONG same: contract gone has no kernel definition" in out
    assert "WRONG same: pattern moe_c* matches no kernel definition" in out
    assert "WRONG nopage: no such case page" in out
    # a mapping file that is no JSON is named
    (book / "analysis/cases/same.json").write_text("{")
    with pytest.raises(SystemExit, match="same.json: not valid JSON"):
        book_case_kernels.main()


def test_the_cases_index_counts_the_whole_kernels_a_case_carries(tmp_path):
    for page in ("a", "left"):
        (tmp_path / f"cases/sources/{page}/kernel_2").mkdir(parents=True)
        (tmp_path / f"cases/sources/{page}/kernel_1.py").write_text("x = 1\n")
    (tmp_path / "cases/sources/.gitignore").write_text("/*/\n!/a/\n")
    assert book_index._whole_kernels(tmp_path / "cases/a.md") == "2"
    assert book_index._whole_kernels(tmp_path / "cases/b.md") == ""
    # a folder an earlier mapping left on disk is not a committed one: it counts for nothing
    assert book_index._whole_kernels(tmp_path / "cases/left.md") == ""


def _checkout(tmp_path, monkeypatch, mapping, definitions):
    """A checkout with a book in it: these kernel definitions (path -> source files) and this mapping of the book's
    whole kernels to them."""
    (tmp_path / NAME / "plugins").mkdir(parents=True)
    for rel, sources in definitions.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        files = [{"path": path, "content": content} for path, content in sources.items()]
        (tmp_path / rel).write_text(json.dumps({"kernel": {"sources": files}}))
    book = tmp_path / "book"
    (book / "analysis/cases").mkdir(parents=True)
    for page, entries in mapping.items():
        (book / f"analysis/cases/{page}.json").write_text(json.dumps({"sources": entries}))
    monkeypatch.setattr(book_sources, "BOOK", book)
    return book


def test_the_weak_sizes_on_texts_no_page_carries_are_counted_by_kernel_name(tmp_path, monkeypatch):
    def definition(rel, name, text, sizes):
        raw = {
            "contract_id": "gemm@1.0",
            "name": name,
            "attrs": {},
            "axes": {"n": {"type": "const", "value": 64}},
        }
        raw["kernel"] = {"sources": [{"path": "kernel.py", "content": text}]}
        raw["workloads"] = [{"axes": {"m": m}, "speedup": speedup} for m, speedup in sizes]
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(json.dumps(raw))

    folder = f"{NAME}/plugins/x/impls/flydsl/gemm_n64"
    strip, tiles = f"{folder}/1.json", f"{folder}/2.json"

    def text(*anchor):
        return {"kernel": {"dir": folder, "anchor": list(anchor)}}

    book = _checkout(tmp_path, monkeypatch, {"a": {"kernel_1.py": text("strip")}}, {})
    definition(strip, "gemm_n64", "strip", [(1, 1.2), (8, 0.9), (64, 1.0)])
    # another text of the shape: the best at m 8, over the bar; the best at m 64 and m 512, under it at both
    definition(tiles, "gemm_n64", "tiles", [(8, 1.3), (64, 1.02), (512, 0.7)])
    assert book_case_kernels.uncarried(book, tmp_path) == [
        ("gemm_n64", 2)
    ]  # m 64 and m 512, on the text not carried
    (book / "analysis/cases/a.json").write_text(json.dumps({"sources": {"kernel_1.py": text("tiles")}}))
    assert book_case_kernels.uncarried(book, tmp_path) == []  # the weak sizes are on the carried text now
    # the pairs an evidence line of stored values holds, per carried kernel
    assert book_case_kernels.stored_lines(book, tmp_path, "a") == [
        "`kernel_1.py`, m: speedup (µs): 8: 1.3 (None); 64: 1.02 (None); 512: 0.7 (None)"
    ]
    assert book_case_kernels.stored_lines(book, tmp_path, "no_such_page") == []
    # a page that carries one file of a definition carries every text that holds that file beside a short entry
    both = f"{NAME}/plugins/x/impls/flydsl/gemm_n64/3.json"
    raw = json.loads((tmp_path / tiles).read_text())
    raw["kernel"]["sources"] = [
        {"path": "core.py", "content": "tiles"},
        {"path": "kernel.py", "content": "run()"},
    ]
    (tmp_path / tiles).write_text(json.dumps(raw))
    raw["kernel"]["sources"][1]["content"] = "run(addend)"
    raw["workloads"] = []
    (tmp_path / both).write_text(json.dumps(raw))
    mapped = {"sources": {"kernel_1.py": text("run(addend)")}}
    (book / "analysis/cases/a.json").write_text(json.dumps(mapped))
    assert book_case_kernels.uncarried(book, tmp_path) == [
        ("gemm_n64", 2)
    ]  # another host entry: another text
    mapped["sources"]["kernel_1.py"]["source"] = "core.py"
    (book / "analysis/cases/a.json").write_text(json.dumps(mapped))
    assert book_case_kernels.uncarried(book, tmp_path) == []  # the carried file is the kernel of both
    # a text that is a carried kernel but for a table row is carried; one a tenth of whose lines differ is not
    body = [f"value_{i} = load(a, index + {i})" for i in range(60)]
    definition(strip, "gemm_n64", "\n".join([*body, "TABLE = {64: (128, 4)}"]), [(1, 1.2)])
    definition(tiles, "gemm_n64", "\n".join([*body, "TABLE = {64: (256, 8)}"]), [(64, 1.02)])
    (book / "analysis/cases/a.json").write_text(
        json.dumps({"sources": {"kernel_1.py": text("TABLE = {64: (128, 4)}")}})
    )
    assert book_case_kernels.uncarried(book, tmp_path) == []
    other = [*body[:54], *(f"other_{i} = fold(b, index + {i})" for i in range(6))]
    definition(tiles, "gemm_n64", "\n".join(other), [(64, 1.02)])
    assert book_case_kernels.uncarried(book, tmp_path) == [("gemm_n64", 1)]


def test_whole_kernels_are_written_from_the_definitions_a_mapping_names(tmp_path, monkeypatch):
    one = f"{NAME}/plugins/x/impls/flydsl/k/1.json"
    several = f"{NAME}/plugins/x/impls/triton/k/2.json"
    plain = f"{NAME}/plugins/x/impls/flydsl/p/3.json"
    definitions = {
        one: {"kernel.py": f"# built for {NAME.upper()}\nx = gemm_n64_k512\n"},
        several: {"kernel.py": "import core\n", "lib/core.py": f"_{NAME}_tag = 1\n"},
        plain: {"kernel.py": "# ported from the triton kernel\nimport flydsl\n"},
    }

    def folder(rel):
        return {"dir": str(Path(rel).parent)}

    mapping = {
        "a": {
            "kernel_1.py": {"kernel": folder(one), "replace": [["gemm_n64_k512", "this_gemm"]]},
            "kernel_2": {"kernel": folder(several)},
            "kernel_3.py": {"kernel": folder(several), "source": "lib/core.py"},
        },
        "b": {"kernel_1.py": {"kernel": folder(plain)}},
    }
    book = _checkout(tmp_path, monkeypatch, mapping, definitions)
    folder = book / "cases/sources/a"
    # what an earlier run left in the folder goes: a copy of an entry no longer mapped, a cache
    (folder / "kernel_2/__pycache__").mkdir(parents=True)
    (folder / "kernel_2/__pycache__/kernel.pyc").write_text("")
    (folder / "kernel_9.py").write_text("an entry no longer mapped\n")
    written = sorted(path.relative_to(folder).as_posix() for path in book_sources.write("a"))
    assert written == ["kernel_1.py", "kernel_2/kernel.py", "kernel_2/lib/core.py", "kernel_3.py"]
    assert (
        sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()) == written
    )
    # the name of the checkout is replaced, then the entry's own pairs
    assert (folder / "kernel_1.py").read_text() == "# built for the host\nx = this_gemm\n"
    assert (folder / "kernel_2/kernel.py").read_text() == "import core\n"
    assert (folder / "kernel_2/lib/core.py").read_text() == "_entry_tag = 1\n"
    # one named file of a definition of several
    assert (folder / "kernel_3.py").read_text() == "_entry_tag = 1\n"
    assert book_sources.write("c") == []  # a page the mapping does not list
    assert book_sources.main(["--check"]) == 0
    # a committed folder keeps its committed kernels beside the mapped ones written into it
    (book / "cases/sources/.gitignore").write_text("/*/\n!/b/\n/b/kernel_1.py\n")
    (book / "cases/sources/b").mkdir(parents=True, exist_ok=True)
    (book / "cases/sources/b/kernel_7.py").write_text("a kernel delivered nowhere\n")
    assert [path.name for path in book_sources.write("b")] == ["kernel_1.py"]
    assert sorted(path.name for path in (book / "cases/sources/b").iterdir()) == [
        "kernel_1.py",
        "kernel_7.py",
    ]
    assert book_lint.carried_kernels(book / "cases/b.md") == ["kernel_1.py", "kernel_7.py"]
    # a written copy there goes once its entry is no longer mapped, also when the mapping is left empty
    (book / "analysis/cases/b.json").write_text(json.dumps({"sources": {}}))
    assert book_sources.write("b") == []
    assert sorted(path.name for path in (book / "cases/sources/b").iterdir()) == ["kernel_7.py"]
    (book / "analysis/cases/b.json").write_text(json.dumps({"sources": mapping["b"]}))
    assert [path.name for path in book_sources.write("b")] == ["kernel_1.py"]
    # every file is replaced whole: no temporary file is left beside it
    assert not [path for path in (book / "cases/sources").rglob(".kernel*") if path.is_file()]
    (book / "cases/sources/b/kernel_7.py").unlink()
    (book / "cases/sources/.gitignore").write_text("/*/\n")
    # the query tool writes a page's kernels before it lists them: again each time, as a kernel may be delivered anew
    sys.path.insert(0, str(BOOK / "analysis"))
    import advise

    monkeypatch.setattr(advise, "BOOK", book)
    listed = advise.case_sources({"stem": "b", "text": "| `kernel_1.py` | FlyDSL, m 1–16 |\n"})
    # the language is read from the import lines, not from a word of a comment
    assert listed == [("cases/sources/b/kernel_1.py", "FlyDSL, 2 lines", "FlyDSL, m 1–16", plain)]
    # what a whole kernel is to a task: its own kernel, a kernel of another op of the page, or one of its op
    task = {
        "contract_id": "moe@1.0",
        "kernel": {"sources": [{"path": "kernel.py", "content": "import core\n"}]},
    }
    relation = advise.kernel_relation
    assert relation(task, tmp_path / plain, tmp_path, plain) == "this task's own kernel"
    (tmp_path / one).write_text(json.dumps({"contract_id": "norm@1.0", "kernel": {"sources": []}}))
    assert relation(task, tmp_path / "t.json", tmp_path, one) == "of another op this page covers (norm)"
    (tmp_path / one).write_text(json.dumps({"contract_id": "moe@1.0", "kernel": task["kernel"]}))
    assert relation(task, tmp_path / "t.json", tmp_path, one) == "this task's own kernel"  # the same sources
    # another kernel of the op: how far its shape is, how many of the task's workloads it was built near, its values
    other = {"contract_id": "moe@1.0", "name": "moe_dim512", "kernel": {"sources": []}}
    other["axes"] = {"dim": {"type": "const", "value": 512}, "tokens": {"type": "var"}}
    other["workloads"] = [{"axes": {"tokens": 8}, "speedup": 1.2}, {"axes": {"tokens": 64}, "speedup": 0.9}]
    (tmp_path / one).write_text(json.dumps(other))
    mine = {**task, "name": "moe_dim1024"}
    mine["axes"] = {"dim": {"type": "const", "value": 1024}, "tokens": {"type": "var"}}
    mine["workloads"] = [{"axes": {"tokens": 8}}, {"axes": {"tokens": 4096}}]
    assert relation(mine, tmp_path / "t.json", tmp_path, one) == (
        "1.0 octaves from this task's shape (dim 512); sizes of its own near 1 of this task's 2 workloads; at its "
        "one size within half an octave of this task's it stored 1.2 over its baseline"
    )
    assert (
        relation(task, tmp_path / "t.json", tmp_path, "") == ""
    )  # a committed file: no definition to compare
    # a kernel of another op says which of the task's axes it shares, and with which value
    (tmp_path / one).write_text(json.dumps({**other, "contract_id": "norm@1.0"}))
    assert relation(mine, tmp_path / "t.json", tmp_path, one) == (
        "of another op this page covers (norm): dim 512 (this task: 1024); tokens 8..64 (2 workloads)"
    )
    (tmp_path / one).write_text(json.dumps(other))
    (book / "cases/sources/b/kernel_1.py").write_text("an earlier copy\n")
    (book / "cases/sources/b/__pycache__").mkdir()
    assert [path for path, *_ in advise.case_sources({"stem": "b", "text": ""})] == [
        "cases/sources/b/kernel_1.py"
    ]
    assert (
        book / "cases/sources/b/kernel_1.py"
    ).read_text() == "# ported from the triton kernel\nimport flydsl\n"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            f"# An {NAME.upper()} kernel keeps nothing across calls.",
            "# A host kernel keeps nothing across calls.",
        ),
        (f"# Modified for the {NAME.upper()} project.", "# Modified for the host project."),
        (f"# Modified for {NAME}/plugins/x/models/y: rewritten", "# Modified for the host: rewritten"),
        (f"# {NAME.upper()} entry point: cached by axes.", "# Entry point: cached by axes."),
        (f'"""The {NAME.upper()} entry: see run."""', '"""The entry: see run."""'),
        (f"inside {NAME.upper()}'s tolerance", "inside the op's tolerance"),
        (f"axes = dict(_{NAME.upper()}_CONST_AXES)", "axes = dict(_ENTRY_CONST_AXES)"),
        (f'name = f"<{NAME}_stage2:{{path}}>"', 'name = f"<stage2:{path}>"'),
        ('raise ValueError("gemm_n64_k512 expects bf16")', 'raise ValueError("this kernel expects bf16")'),
        # code that imports or reads the checkout is left for the check to refuse: no rule makes it run without it
        (f"from {NAME} import registry", f"from {NAME} import registry"),
        (f"import {NAME}.core.jit as jit", f"import {NAME}.core.jit as jit"),
        (f"if key in {NAME}.TABLE:", f"if key in {NAME}.TABLE:"),
    ],
)
def test_a_written_kernel_names_the_host_in_no_comment_and_keeps_its_code(line, expected):
    assert book_sources.neutral(f"x = 1\r\n{line}\n") == f"x = 1\r\n{expected}\n"


def test_the_check_of_the_mapping_names_an_entry_no_text_of_its_folder_resolves(
    tmp_path, monkeypatch, capsys
):
    flydsl, hip = f"{NAME}/plugins/x/impls/flydsl/k", f"{NAME}/plugins/x/impls/hip"
    rebuilt, named, other = f"{flydsl}/2.json", f"{flydsl}/3.json", f"{hip}/two/5.json"

    def kernel(folder, *anchor, **extra):
        return {"kernel": {"dir": folder, **({"anchor": list(anchor)} if anchor else {})}, **extra}

    mapping = {
        "a": {
            "kernel_1.py": kernel(
                flydsl, "q = 1"
            ),  # a line no text of the folder holds: the kernel was rebuilt
            "kernel_2": kernel(flydsl),  # no anchor, and the folder holds two texts
            "kernel_3.py": kernel(flydsl, "r = 0", replace=[["x = 1", "x = 2"], ["y = 1", "y = 2"]]),
            "kernel_4.py": kernel(flydsl, f"from {NAME}.core import y"),
            "kernel_5.py": {},
        },
        "b": {
            "kernel_1.py": kernel(f"{hip}/k", "z = 1"),  # delivered anew under another file name: still found
            "kernel_2.py": kernel(f"{hip}/gone"),
            "kernel_3.py": kernel(f"{hip}/two", "u = 1"),  # withdrawn: the folder holds another kernel
            "kernel_4.py": kernel(f"{hip}/two"),
        },
        # two entries of one folder, both withdrawn; what it holds now is a kernel the book never mapped
        "c": {"kernel_1.py": kernel(f"{hip}/three", "s = 1"), "kernel_2.py": kernel(f"{hip}/three", "t = 1")},
    }
    definitions = {
        f"{hip}/three/9.json": {"kernel.py": "v = 1\n"},
        f"{flydsl}/1.json": {},  # a definition that holds no source is no text of its folder
        rebuilt: {"kernel.py": "x = 1\nr = 0\n"},
        named: {"kernel.py": f"x = 1\nfrom {NAME}.core import y\n"},
        f"{hip}/k/7.json": {"kernel.py": "z = 1\n"},
        other: {"kernel.py": "w = 1\n"},
    }
    book = _checkout(tmp_path, monkeypatch, mapping, definitions)
    assert book_sources.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert f"a/kernel_1.py: no definition in {flydsl} holds its anchor: the kernel was rebuilt" in out
    assert f"a/kernel_2: 2 texts in {flydsl} hold a source: add a line to `anchor` or a size to `at`" in out
    # a hand change whose text the kernel no longer holds is not dropped in silence
    assert "a/kernel_3.py" in out and "2.json holds what a `replace` pair changes: 'y = 1'" in out
    # a copy that would still name the checkout is refused: the rules missed it, or it imports the checkout
    assert f"a/kernel_4.py: kernel_4.py:2 still names the checkout ({NAME})" in out
    assert "a/kernel_5.py: its mapping names no `kernel` folder (`dir`)" in out
    # a definition delivered anew under another file name is found by its folder and its lines
    assert "b/kernel_1.py" not in out
    assert f"b/kernel_2.py: {hip}/gone is not a folder of the checkout" in out
    # the text a folder still holds is another entry's kernel, not the withdrawn one
    assert f"b/kernel_3.py: no definition in {hip}/two holds its anchor" in out
    assert f"c/kernel_1.py: no definition in {hip}/three holds its anchor" in out
    assert f"c/kernel_2.py: no definition in {hip}/three holds its anchor" in out
    # writing is lenient: what resolves is written, as it is, and the rest is named
    with pytest.raises(
        book_sources.Unresolved, match="a/kernel_1.py.*a/kernel_2.*a/kernel_3.py.*a/kernel_5.py"
    ):
        book_sources.write("a")
    assert sorted(path.name for path in (book / "cases/sources/a").iterdir()) == ["kernel_4.py"]
    with pytest.raises(book_sources.Unresolved, match="b/kernel_2.py.*b/kernel_3.py"):
        book_sources.write("b")
    assert (book / "cases/sources/b/kernel_1.py").read_text() == "z = 1\n"
    assert sorted(path.name for path in (book / "cases/sources/b").iterdir()) == [
        "kernel_1.py",
        "kernel_4.py",
    ]
    # a name of a kernel definition left in a copy is refused as the checkout's name is
    (book / "analysis/cases/a.json").write_text(
        json.dumps({"sources": {"kernel_4.py": kernel(f"{hip}/two")}})
    )
    (tmp_path / other).write_text(
        json.dumps({"kernel": {"sources": [{"path": "k.py", "content": "gemm_n64_k512()\n"}]}})
    )
    assert book_sources.main(["--check", "a"]) == 1
    assert "a/kernel_4.py: kernel_4.py:1 names a kernel definition (gemm_n64_k512)" in capsys.readouterr().out
    # a mapping file that is no JSON object is named
    (book / "analysis/cases/a.json").write_text('{"sources": ')
    assert book_sources.main(["--check"]) == 1
    assert "UNRESOLVED analysis/cases/a.json is not a JSON object" in capsys.readouterr().out


def test_a_kernel_is_the_one_text_of_its_folder_that_holds_its_anchor_and_stores_its_size(tmp_path):
    folder = f"{NAME}/plugins/x/impls/flydsl/k"
    (tmp_path / folder).mkdir(parents=True)

    def definition(name, lines, sizes):
        sources = [{"path": "kernel.py", "content": "\n".join(lines) + "\n"}]
        raw = {"kernel": {"sources": sources}, "workloads": [{"axes": {"m": m}} for m in sizes]}
        (tmp_path / folder / name).write_text(json.dumps(raw))

    common = ["def run(a):", "    return fold(a)"]
    definition("c.json", common, [1, 2])  # every line of it is a line of the next text as well
    definition("b.json", [*common, "TABLE = {8: 2}"], [8])
    definition("a.json", [*common, "TABLE = {8: 2}"], [8, 16])  # the same text again, with more sizes
    resolve = book_sources.resolve
    # an anchor compares lines with their leading space dropped and inner runs of space as one
    assert resolve(tmp_path, {"kernel": {"dir": folder, "anchor": ["TABLE  =  {8: 2}"]}}).name == "a.json"
    with pytest.raises(book_sources.Unresolved, match="2 texts in .* hold its anchor"):
        resolve(tmp_path, {"kernel": {"dir": folder, "anchor": ["return fold(a)"]}})
    # a text another one holds line for line is told apart by a size it stores
    assert (
        resolve(tmp_path, {"kernel": {"dir": folder, "anchor": ["def run(a):"], "at": {"m": 2}}}).name
        == "c.json"
    )
    assert book_sources.definition_path(tmp_path, {"kernel": {"dir": folder, "at": {"m": 4}}}) == ""
    # an anchor that is no list of lines, or a size that is no mapping, is refused, not iterated
    for kernel in (
        {"anchor": None},
        {"anchor": 1},
        {"anchor": "TABLE = {8: 2}"},
        {"anchor": [""]},
        {"at": 2},
    ):
        with pytest.raises(book_sources.Unresolved, match="is not"):
            resolve(tmp_path, {"kernel": {"dir": folder, **kernel}})
    # a file renamed, the text kept: the entry still resolves, to the new name
    (tmp_path / folder / "c.json").rename(tmp_path / folder / "d.json")
    assert (
        resolve(tmp_path, {"kernel": {"dir": folder, "anchor": ["def run(a):"], "at": {"m": 2}}}).name
        == "d.json"
    )


def test_a_mapped_page_is_checked_and_counted_with_no_folder_on_disk(tmp_path, monkeypatch):
    head = "\n| File under `sources/a/` | Kernel |\n|---|---|\n"
    rows = "| `kernel_1.py` | FlyDSL, m 1–16 |\n| `kernel_2/` | Gluon, m 32 |\n"
    mapping = json.dumps(
        {"sources": {"kernel_1.py": {"kernel": {"dir": "x"}}, "kernel_2": {"kernel": {"dir": "y"}}}}
    )
    pages = {
        "cases/a.md": _case(ONE_ENTRY + head + rows),
        "cases/b.md": _case(ONE_ENTRY + head + rows.replace("kernel_2/", "kernel_3/")),
        "analysis/cases/a.json": mapping,
        "analysis/cases/b.json": mapping,
        "cases/sources/.gitignore": "/*/\n!/c/\n",
    }
    errors = _book(tmp_path, monkeypatch, pages)
    assert not errors("cases/a.md")
    assert book_index._whole_kernels(tmp_path / "cases/a.md") == "2"
    assert sorted(message.split(" (")[0] for message in errors("cases/b.md")) == [
        "`sources/b/kernel_2` has no row in a table of this page: name it in the first column and say in the second "
        "what it is",
        "a table names `kernel_3`, which is not mapped for this page in `analysis/cases/<page>.json`",
    ]
    # the files of a generated folder are no part of the book: the lint reads the committed ones only, and a folder
    # an earlier mapping left on disk ("left") is a generated one
    for page in ("a", "c", "left"):
        (tmp_path / f"cases/sources/{page}").mkdir(parents=True)
        (tmp_path / f"cases/sources/{page}/kernel_1.py").write_text(f"# delivered in {NAME}\n")
    assert [issue.path for issue in book_lint.lint_other_files()] == ["cases/sources/c/kernel_1.py"]
    # the tools' data name no kernel definition by its file name or a hash of it, which change when it is delivered
    # anew: a mapping by `definition`, a definition's file name or hash, a delivered kernel's content hash
    (tmp_path / "analysis/cases/b.json").write_text(
        json.dumps(
            {
                "sources": {
                    "kernel_1.py": {"definition": f"{NAME}/plugins/x/impls/flydsl/k/0123456789abcdef.json"}
                }
            }
        )
    )
    (tmp_path / "analysis/points.jsonl").write_text(
        '{"place": {"kernel": "flydsl 89abcdef01234567"}}\n{"place": {"kernel": "flydsl:gemm_n64:0123456789ab"}}\n'
        '{"ratio": 1.4426950408889634}\n'
    )
    found = [
        (issue.path, issue.line, issue.message.split("`")[2].split(",")[0])
        for issue in book_lint.lint_other_files()
    ]
    assert found == [
        ("cases/sources/c/kernel_1.py", 1, " names the repository this book is kept in; state the op"),
        ("analysis/cases/b.json", 1, " names a kernel definition file"),
        ("analysis/points.jsonl", 1, " is the hash of a kernel definition file"),
        ("analysis/points.jsonl", 2, " is the content hash of a delivered kernel"),
        ("analysis/cases/b.json", 1, ' is not {"kernel": {"dir"'),
    ]
    (tmp_path / "analysis/points.jsonl").unlink()
    # an anchor that is no list of nonempty lines is a malformed entry, named, not a crash of the lint
    for anchor in (None, 1, "x = 1"):
        (tmp_path / "analysis/cases/b.json").write_text(
            json.dumps({"sources": {"kernel_1.py": {"kernel": {"dir": "x", "anchor": anchor}}}})
        )
        assert [issue.path for issue in book_lint.lint_other_files()] == [
            "cases/sources/c/kernel_1.py",
            "analysis/cases/b.json",
        ]
    (tmp_path / "analysis/cases/b.json").write_text(mapping)
    # a mapping file that is no JSON object is named, whatever page is linted
    (tmp_path / "analysis/cases/b.json").write_text('{"sources": ')
    with pytest.raises(SystemExit, match="analysis/cases/b.json is not a JSON object"):
        errors("cases/a.md")


def test_the_cases_index_names_the_toolchain_a_case_pins():
    assert book_index._toolchain({"flydsl": "0.3.2"}) == "FlyDSL 0.3.2"
    assert book_index._toolchain({"triton": "3.8.0"}) == "Triton 3.8.0"
    assert book_index._toolchain({"flydsl": "0.3.2", "triton": "3.8.0"}) == "FlyDSL 0.3.2, Triton 3.8.0"
    assert book_index._toolchain({"triton": "3.8.0", "hip": "7.15"}) == "Triton 3.8.0, HIP 7.15"


def test_the_book_lints_clean_and_its_indexes_are_current(capsys):
    assert book_lint.main(["--errors-only"]) == 0, capsys.readouterr().out
    assert book_index.main(["--check"]) == 0, capsys.readouterr().out


def test_a_copy_of_the_book_lints_like_the_book(tmp_path, monkeypatch, capsys):
    copy = tmp_path / "copy"
    shutil.copytree(BOOK, copy, ignore=shutil.ignore_patterns("*.png", "__pycache__"))
    for name in ("SKILL_ROOT", "REPO_ROOT", "HOME_ROOT", "CHECK_HOST_REPOSITORY"):
        monkeypatch.setattr(book_lint, name, getattr(book_lint, name))  # main() rebinds them
    assert (
        book_lint.main(["--errors-only", "--skill-root", str(copy), "--repo-root", str(BOOK.parents[2])]) == 0
    ), capsys.readouterr().out
    page = copy / "gemm" / "small_m.md"
    text = page.read_text()
    page.write_text(text + f"\nSee [the rules](../../{NAME}-kernel-rules/SKILL.md).\n")
    assert book_lint.main(["--errors-only", "--skill-root", str(copy), str(page)]) == 1
    assert "names the repository" in capsys.readouterr().out
    # a link to a neighbouring skill resolves where the book sits in its repository, and is refused
    page.write_text(text + "\nSee [reading a result](../../read-validation/SKILL.md).\n")
    root = ["--skill-root", str(copy), "--repo-root", str(BOOK.parents[2])]
    assert book_lint.main(["--errors-only", *root, str(page)]) == 1
    assert "link leaves the book" in capsys.readouterr().out


def test_a_cited_test_case_is_one_the_book_lists_as_frozen(tmp_path, monkeypatch):
    (tmp_path / "maintenance").mkdir()
    (tmp_path / "maintenance/frozen_checks.txt").write_text(
        "checks/gemm__fold__01/check_1.py\t2026-11-28\t6\n"
    )
    monkeypatch.setattr(book_lint, "SKILL_ROOT", tmp_path)
    assert book_lint.frozen_checks() == {"checks/gemm__fold__01/check_1.py"}
    cited = book_lint.CHECK_RE.search(
        "- E1 [2026-11, gfx950] 1.2 against 1.0, check: checks/gemm__fold__02/check_3.py"
    )
    assert cited.group(1) not in book_lint.frozen_checks()


def test_every_test_case_the_book_cites_is_listed_as_frozen():
    listed = book_lint.frozen_checks()
    cited = {
        match.group(1)
        for page in BOOK.rglob("*.md")
        for match in book_lint.CHECK_RE.finditer(page.read_text())
        if "<" not in match.group(1)
    }
    assert cited and cited <= listed


def test_a_campaign_recorded_under_the_skills_earlier_name_counts_as_todays(tmp_path):
    lessons = tmp_path / "forge_experiments" / "lessons"
    lessons.mkdir(parents=True)
    reads = ["kb/gemm/small_m.md", f"{BOOK.name}/gemm/small_m.md"]
    (lessons.parent / "events.jsonl").write_text(
        json.dumps({"type": "iteration_result", "skill_reads": reads})
    )
    (lessons / "iter_001.md").write_text(
        "KB: matched gemm/small_m.md §4\n- `KB: no-match the strip at m 48`\n"
    )
    (lessons / "iter_002.md").write_text("Book: matched gemm/small_m.md §2\n")
    gaps = book_gaps.Gaps()
    book_gaps.read_campaign(lessons.parent, gaps)
    assert dict(gaps.opened) == {"gemm/small_m.md": 2}
    assert dict(gaps.matched) == {"gemm/small_m.md": 2}
    assert [question.split(": ", 1)[1] for question in gaps.no_match] == ["the strip at m 48"]
