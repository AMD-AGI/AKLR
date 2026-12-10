# Adding to this skill

For anyone, person or agent, who adds or edits a page of this skill, its language folders (`flydsl/`, `triton/`,
`hip/`) included. The rules exist so that an agent can find the one page
that answers its question, trust what the page says for the conditions it states, and be told when a FlyDSL upgrade
may have made it stale. `maintenance/book_lint.py` enforces what can be checked mechanically; review does the rest.

## Folders

- Packages, one per op, each starting at its `INDEX.md`: `gemm/` dense GEMM · `moe/` fused MoE and its expert
  grouped GEMM · `attention/` attention
- `communication/` the collectives between GPUs (EP against TP, collectives in traces) and the design of kernels
  that move data between GPUs; its pages are kept as an op package's are
- `patterns/` symptom pages · `cases/` worked cases, one kernel or kernel family each, with its code ·
  `pitfalls/` traps
- `profile.md` trace capture and analysis, and perf-regression bisection: links to FlyDSL's own skills, with what
  this book adds
- `hardware/<arch>/` an architecture's ISA guide, and the guides to looking things up in it (`hardware/gfx950/`:
  CDNA4; `hardware/gfx942/`: CDNA3)
- `maintenance/` the scripts that keep this knowledge base consistent (lint, indexes, gaps, citations) · `analysis/`
  scripts an agent runs on its own kernel (trace hotspots, L2/HBM counters, ISA diffs, register and LDS budget);
  § Scripts lists both
- `flydsl/`, `triton/`, `hip/` a language's own pages, each starting at its `SKILL.md`. In `flydsl/`: `language/`
  what FlyDSL itself does (limits, compile errors, version differences), `guides.md` FlyDSL's own skills linked at
  `v0.3.2` with this book's corrections, `debug-flydsl-kernel.md` debugging, `kernels/` aiter's FlyDSL
  kernels, their knobs and how to write a new one, `<op>.md` (`gemm.md`, `moe.md`, `attention.md`) the FlyDSL side
  of an op package's cards. A card states the mechanism and its numbers; how to write it in FlyDSL goes to that
  page, under a heading named after the card's section (`mainloop §8`), and the card's section ends with a pointer
  to it. In `triton/` (front matter `triton: 3.8.0` in place of `flydsl`): `authoring.md`, `debugging.md`,
  `tuning.md`, `numerics.md` for any Triton or Gluon kernel, `gluon/` Gluon's layouts, data movement, MFMA and inline
  assembly, `kernels/kernel_library.md` Triton kernels by family, `<op>.md` (`gemm.md` with `gemm/`, `moe.md`,
  `attention.md`, `gdn.md`) the Triton side of an op

## Page kinds

One page answers one kind of question. A page of each kind has the front matter fields and the sections below;
`maintenance/book_lint.py` lists the ones missing.

| Kind | Answers | Front matter; sections | Folder |
|---|---|---|---|
| `technique` | How to do one thing (one `lever`), when it pays, when it does not, how to see it in the binary | title, lever, ops, dtypes, regimes, gens, flydsl, basis, sources; What it does, How to write it, When it applies, Counter-signals, How to confirm it took effect, Cost and risk, Evidence | the op's package (`gemm/`, `moe/`, `attention/`); one that several ops use goes to the package it was measured in, and the others link it |
| `pattern` | What a symptom in a trace or counter means, and which techniques to try | title, signals, ops, gens, flydsl, basis; Symptom, Likely causes, Rule out first, Candidate techniques, Evidence | `patterns/` |
| `op` | What an op family computes, where its time goes per regime, which kernels to start from | title, ops, dtypes, gens, flydsl, basis; What it computes, Bottleneck by regime, Techniques that apply, Kernels to start from | the op's package; a new op gets its folder with its first design page (MLA and DSA: `attention/`) |
| `case` | How one kernel or kernel family got its speed, or what went wrong in it: the op, its shapes and dtypes, the GPU, the techniques it uses, its code, what was measured and under which conditions | title, ops, dtypes, regimes, accuracy, gens, flydsl (`triton` for a Triton or Gluon kernel, `hip` for a HIP kernel: one for each language its whole kernels are written in), basis, measured; Applies when, Counter-signals, Mechanism, Result; `## Code` for the excerpts (§ Code) | `cases/`, named `<op>_<gist>.md` |
| `pitfall` | A silent wrong result, a FlyDSL version trap or a measurement artifact | title, scope, gens, flydsl, basis; Symptom, Root cause, How to detect, Fix or workaround, Scope | `pitfalls/` |
| `language-note` | What FlyDSL v0.3.2 does, read from its source: limits, compile errors, version differences | title, gens, flydsl, basis, sources | `flydsl/language/`; a correction of, or an addition to, one of FlyDSL's own skills is a bullet under that skill's section of `flydsl/guides.md` |
| `topic` | One area of an op (a card of numbered sections, one lever or decision each), such as the GEMM main loop | title, ops, dtypes, regimes, gens, flydsl; Route here when | the op's package |
| `method` | How to work: measure, check correctness, attribute time, tune, debug | title, ops, gens, flydsl; Route here when | the package it serves |

Pages written before these rules — `kind: language`, `index` and `reference` — are checked with warnings only. A
card of numbered sections becomes a `topic` or `method` page where it is: its path and section numbers stay,
because other pages cite them as `<card>.md §<n>`.

- **Names**: no type or language prefix; a language's own pages go in its folder (`flydsl/`, `triton/`, `hip/`). A
  page's path and its section numbers change only when the page is rewritten, and that pull request fixes every link
  to it.
- **Hardware**: `hardware/<arch>/` holds only an architecture's ISA guide and the guides to looking things up in
  it. What one architecture changes for an op goes to the op's package, with `gens: [<arch>]` (gfx942's GEMM
  notes: `gemm/gfx942.md`).
- **FlyDSL's own skills are linked, never copied**, pinned to `v0.3.2`: `https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/<skill>/SKILL.md`. What this
  repository adds to or corrects in one goes to `flydsl/guides.md`, or to `profile.md` for the trace and
  bisection skills. A card links that page (`flydsl/guides.md` § <skill>, `profile.md` § <skill>), not the
  upstream file, so a reader meets the corrections first; a line of a skill is cited as
  `ROCm/FlyDSL@dd8373349:.claude/skills/<skill>/SKILL.md:<line>`. The exception is the two trace-analysis scripts
  in `analysis/`, this book's edited copies (`profile.md` § Scripts).

## Front matter

Front matter is YAML: quote a value that contains `: `. `flydsl` is the version the page was checked against
(`0.3.2`), `gens` the architectures (`[gfx950]`; `[gfx942]` on a page about gfx942 only, such as
`gemm/gfx942.md`), `regimes` the M ranges, shapes or mechanisms it covers, never a phase (see below).

- **`sources`** lists what a page rests on, in two parts.
  - The public source it was read from: another repository at a fixed revision (a commit or a tag, not a branch),
    or a folder or file of it, as `owner/repo@revision[:path[:line]]`, and URLs; a note in parentheses may follow
    either. A path with no repository and revision cannot be followed and does not go there.
  - The book's case pages it is tied to, as paths from the book's root (`cases/k3_bf16_band_stream.md`), after
    the public entries: exactly the case pages its text links and the case pages whose text links it. A link is a
    Markdown link, or the page's path alone in a code span, outside fenced code. A kernel with no public copy is
    not a source by itself: it enters the book as a case page, with its code, and that page is what the pages
    that learned from it, and the pages it cites, list. So a reader sees at the head of a page which kernels show
    it at work. `python maintenance/book_index.py` writes these entries; do not write them by hand.

  A technique has `sources`. A case page lists no case page, and `SKILL.md`, `CONTRIBUTING.md` and index pages
  list none.

## Evidence

- **`basis`** says how the page knows what it says:
  - `source-semantics`: read from FlyDSL, LLVM or ISA source;
  - `measured N=<k>`: measured `k` times on a GPU, optionally followed by the ruler;
  - `single-observation`: seen once. Such a page does not say "always" or "never".
- **A measured number carries its conditions.** In the text, mark it *(field, E1)*, the only accepted form (not
  *(field)* alone, `*field:*` or *(field: …)*). Under `## Evidence` at the end of the page, give one line per mark:

  ```
  - E1 [2026-09, gfx950, FlyDSL ?, N=?, run_perftest cold-L2] 34.1 → 5.0 µs with split-K 12 (1×32×6144)
  - S1 ROCm/FlyDSL@dd8373349:kernels/gemm/preshuffle_gemm.py:214 LDS holds only the A tile; B goes from global memory to registers (:518)
  ```

  `E` lines are measurements: month, architecture, toolchain, repeat count, ruler, then the claim and the
  workloads. `N=?` says the repeat count is unknown; such a line, like `N=1`, supports no "always" or "never" in
  the paragraph that cites it. A run is described by its conditions, in words a reader without the record can
  check against a run of their own: the ruler says what was timed and how (for example "one-sided lower bound of
  the baseline / kernel time ratio over 16 rounds of CUDA-graph replays, L2 flushed before each call"), never
  which tool or job produced it. A run with a public record outside the repository this book is kept in cites it
  (a URL, or `owner/repo@commit:path`); any other gives the result alone. A number with no run record says
  `unverified` in its line. No page names a file of one machine (`local:` references, workspace or shared-disk
  paths), and the linter rejects them. `S` lines cite public source of other
  repositories as `file:line`; a line about source with no public copy says what that source does and cites
  nothing. Where the reader needs such code, it is an entry of that kernel's case page, and the sentence the code
  supports points there (§ Code). The text stays readable.
- **A measured number has a test case.** Its evidence line ends `check: checks/<order>/check_<k>.py`, the name
  of a script that builds the arms, checks each arm's output against the baseline, times them in paired rounds and
  records who was faster at each place (a shape and two arms), with a control. It was run three times on one GPU
  and again on a second GPU, and what the two agreed on is frozen: a gap under 2% is a
  tie (a third run kept only four in five of the 1–2% winners two GPUs agreed on; above 2%, 99 in 100), a gap of
  2–5% is stated as small and to be timed at the reader's own shape, a place the two GPUs disagree on is `unstable` and the page names no winner there. The sentence says what
  the test case shows, over the range it was run on, and nothing wider. The test cases, the kernels they build
  and their harness are not part of the book and are kept outside it; `maintenance/frozen_checks.txt` lists each
  frozen one by name, with the day it was frozen and its number of places. A number recorded
  once on a kernel or a tool that is not here, which no test case can cover, goes under `## Unverified records` at
  the end of the page, before `## Evidence`: a reader takes those as hypotheses. `maintenance/book_lint.py` rejects
  an evidence line that names a test case without a frozen result and lists the marked statements that have none
  (`--require-checks` makes each an error).
- **A number measured on another kind of kernel, or in another language, says so in the sentence** ("on a grouped
  GEMM", "on an attention kernel", "in Triton"), not only in its evidence line: readers do not read the evidence.
  The op packages' numbers were measured on FlyDSL kernels unless a sentence says otherwise, and each package's
  `INDEX.md` says so once.
- **A number worked out rather than measured** says "estimated" and gets no `E` line.
- **Speedups are per size** against the baseline the sentence names (aiter's kernel for the op, unless it names
  another); never a mean over sizes.

## What not to write

- **No process log.** Headings such as Tried, What we tried, Track record, History, Timeline, Changelog or
  Attempts fail lint. Write the current best practice; an attempt that failed becomes a counter-signal or a risk,
  stated as the condition under which it fails.
- **Nothing of the repository this book is kept in.** The book is about optimizing operators on AMD GPUs and is
  read without that repository, with any agent tool. No page names the repository, a file or directory of it, the
  name or hash of one of its kernel definition files, a line of its code, one of its commands or environment
  variables, a pull request, issue, commit or CI run of it, or a rule of its tooling (what it serves, how it
  validates, what its audit forbids). `maintenance/book_lint.py` rejects the name, the names and
  hashes of definition files, the paths, a link that leaves the book, a bare `#<n>`, and the commits, runs and
  measurement profiles; review catches the rest. In their place:
  - a kernel is named by what it computes: the op, the operand layouts and dtypes, the shapes, the GPU;
  - a measurement keeps its numbers and its conditions (§ Evidence);
  - code the reader needs to act on a statement is in the book: in the case page of the kernel it was copied
    from, which the statement links (§ Code);
  - a rule that holds only for one repository's kernels is kept outside the book, with that repository's own
    skills, which cite the book. The general lesson behind it stays here, stated as a condition anyone can meet
    ("the caller may capture the call into a CUDA graph, so launch code does not synchronize").
- **No second page for the same thing.** A technique's `lever` is unique (`maintenance/book_lint.py` reports a
  duplicate); search the skill for the lever, the op and the symptom before writing, and extend the page you find.
- **No training-only or inference-only scope.** The same GEMM, attention and MoE kernels run in training and
  inference, so a page says when it applies by mechanism and shape: the M range, rows per group, whether K varies
  per group, query rows against KV length, causal or sparse access. Titles, file names and `regimes` carry no phase
  word (training, inference, forward, backward, fwd, bwd, dgrad, wgrad, prefill, decode; `maintenance/book_lint.py` reports
  them), and an index or "Route here when" line routes by the problem, not by the phase. A measurement may still say
  what it was measured on.
- **No unchecked claim.** Every statement is checked against source, the ISA or a GPU run before it goes in.

## Code

- **Code copied from a kernel is in that kernel's case page.** An excerpt another page points to is a numbered
  entry under the case's `## Code`, `### 1. <what it shows>` on: which kernel and size it is from and what its
  names are, the excerpt, `Not this: …` where the book states that failure, and where the book explains it. An
  excerpt is copied from a kernel that passed its checks, not written for the page; a counter-example names what
  goes wrong and, where it was measured, the number. Entries are numbered 1, 2, 3 … in page order, each with its
  excerpt in a fenced block, and a case page numbers no other heading, so `<case>.md` §3 can only mean entry 3. An
  excerpt only the case itself needs may sit in its Mechanism, under the statement it supports.
- **A case a kernel can be ported from carries the whole kernel.** A delivered kernel is not copied into git:
  `analysis/cases/<page>.json` names under `sources` the kernel definition each file of `cases/sources/<page>/` comes from
  (`kernel_<n>.py`, or `kernel_<n>/` for a kernel of several files); `maintenance/book_sources.py` writes them, as
  `analysis/advise.py` does for a page it lists (`SKILL.md` § The book over a run), in a folder git ignores; one
  delivered nowhere may be committed there, in a folder `cases/sources/.gitignore` excepts by name (a delivered
  kernel mapped beside it is named there again, so that its written copy stays out of git). The page's
  table names each file in its first column and says in its second what it is (language, shape, sizes built for);
  the lint checks rows against files. Where several files cover a size, a line under the table says which to run
  first there and what that rests on. Its Mechanism says which sizes come from the call, which are written in and
  what a port re-derives; its Result what was and was not timed.
- **Every other page points to the entry**, after the sentence the code supports: a link, or the path alone in a
  code span, then the number (`[cases/<page>](../cases/<page>.md) §<n>`, `` `../cases/<page>.md` §<n> ``). The lint
  checks that the entry exists. An entry keeps its number while it is in the page: a new excerpt takes the next
  one, and a pull request that removes an entry moves every `§<n>` that cites the entries after it.
- **A case of a kernel that failed is a case.** A kernel that was fast under one measurement and slow or wrong
  where it ran is written up the same way; its code is the counter-example.
- **What a page other than a case may show itself**: commands, formulas, a schedule in pseudo-code, ISA, and a
  probe or skeleton written for the page and run as the page says. Not an excerpt of a kernel.

## How a page gets in

1. Write the page in its folder (the table above), with the front matter and sections of its kind.
2. A kernel the page learned from that has no public copy gets its case page first (§ Code), and the page links
   it. Link the page from where an agent looks for it: a row of `SKILL.md`'s task or symptom table, or the
   package's `INDEX.md`. `patterns/` and `pitfalls/` need no link by hand, and neither does the list of every case:
   `python maintenance/book_index.py` rebuilds their generated `INDEX.md`. A case page also gets a row in the
   index of its op (`gemm/INDEX.md`, `moe/INDEX.md`, `attention/INDEX.md`, § Kernels to start from) or in a
   language's entry page: the lint of the whole book fails on a case none of them links. The index tool writes the
   case pages into the `sources` of your page and of the pages a new case page cites.
   `python maintenance/book_lint.py <page>` then
   reports no error. A case page of an op other than GEMM also names, in its own `analysis/cases/<page>.json`, the
   contracts it was written for and patterns over the names of the kernel definitions it covers, so that
   `analysis/advise.py` can tell a task whether the page is about its op and shape
   (`python maintenance/book_case_kernels.py` lists the pages with no row).
3. Review, in the pull request that adds it: each claim against its source or a run, no existing page that covers
   it, `basis` set.

An edit to an existing page passes lint and review the same way, and a new number in it gets an evidence line
with its test case, frozen after a second GPU agreed (§ Evidence). A
knowledge patch proposed by an optimization loop's distill step is reviewed like any other edit; one run covers
this skill, its language folders included.

## Upkeep

- **FlyDSL upgrade**: `python maintenance/book_lint.py --stale <new version>` lists the pages checked against another
  version. Re-read each `language-note`
  against the new source; a `source-semantics` page is possibly stale, not wrong. Set `flydsl` once the page is
  checked. Move the links pinned to `v0.3.2` and re-check `flydsl/guides.md` against the new version.
- **Re-run**: the frozen test cases are run again on a schedule and after a change of GPU driver, FlyDSL or the
  timer. A place whose outcome changed (FLIP) means the page that cites the test case no longer says what a run
  shows. Read the page again, then either correct the statement or, when the new result is the right one, freeze
  it again from runs on two GPUs and update `maintenance/frozen_checks.txt`.
- **Kernels delivered anew**: no check of a kernel change runs against the book, so a kernel can be rebuilt,
  renamed or withdrawn without touching it. Afterwards `python maintenance/book_sources.py --check` names the
  whole kernels whose definition is gone (writing follows a definition that only changed its file name), and
  `python maintenance/book_case_kernels.py` the pages whose patterns match nothing (WRONG), whose excerpts are no
  longer in the delivered kernels (STALE), whose stored numbers are no longer stored (DRIFT) and whose whole
  kernels are in a language the page does not pin (PIN). Run both after kernels of a mapped op change, and read
  the page again where they report; `python maintenance/book_case_kernels.py --stored <page>` prints the pairs
  stored today with the page's whole kernels, as an evidence line of stored values writes them.
- **Gaps**: the `KB: no-match <question>` lines that optimization rounds leave (`SKILL.md` § How to look things
  up; `maintenance/book_gaps.py` collects them) are the next pages to write. Kernels, fixes and known traps
  without a `cases/` or `pitfalls/` page are the others.
- **Size**: each `SKILL.md`, this skill's and a language folder's, stays at most 150 lines and 12,000 bytes,
  because the optimization loop puts both into every round's prompt; a page whose text runs over 600 lines is split,
  and a case page's text stays at most 300 lines (front matter does not count: `sources` grows with the case pages
  that cite the page).

## Scripts

| Command | Does |
|---|---|
| `python maintenance/book_lint.py [page ...]` | checks front matter (the form of `sources`, and its case pages against the ones the text links and the ones that link the page), sections, the entries of a case's `## Code`, marks and evidence lines, forbidden headings, links, `§<n>` references, another page's evidence line cited by its number (whole book only), architecture names, duplicate levers, sizes, and that nothing cites the repository the book is kept in; exit 1 on an error; `--repo-root` for a copy of the skill |
| `python maintenance/book_lint.py --stale <version>` | lists pages and evidence lines checked against another FlyDSL version |
| `python analysis/advise.py <schema.json> [--times <json>]` | what the book has for a task's shapes: each workload's floor, the nearest delivered kernels, the comparisons measured near these shapes (`SKILL.md` § Start with the task's numbers) |
| `python analysis/roofline.py <schema.json> [--times <json>]` | each workload's floor from the probed laws, and how near a kernel's times come to it |
| `python maintenance/book_case_kernels.py [checkout]` | checks the files `analysis/cases/<page>.json` (the contracts and kernel definitions each case page was written for) against the case pages and a checkout; exit 1 on a page, contract or pattern that matches nothing. Reports without failing: WEAK (`--weak`), the sizes stored under 1.05 whose best text no page carries; STALE, a page whose code excerpts are no longer in the delivered kernels; DRIFT, an Evidence line whose "speedup (kernel µs)" pairs cited as stored are no longer stored with the kernels the page covers |
| `python maintenance/book_sources.py [page ...] [--check]` | writes the whole kernels of the named case pages (of every page when none is named) under `cases/sources/<page>/`, from the kernel definitions `analysis/cases/<page>.json` maps them to; `--check` writes nothing; exit 1 on a mapping file that cannot be read, a mapped definition that is missing, holds no source or no longer holds the text a `replace` pair changes, and a file that would be written with the name of the checkout or of a kernel definition in it. Writing is lenient: it follows a definition delivered anew under another file name, writes the entries that resolve and removes what else is in the page's folder. A copy of the book read with no checkout above it takes `cases/sources/` along: run the script with no page first |
| `python maintenance/book_index.py [--check]` | rebuilds the generated `INDEX.md` of `patterns/`, `cases/` and `pitfalls/`, and writes the case pages into each page's `sources` |
| `python maintenance/book_quote_check.py <sidecar.tsv>` | checks that each quote of an evidence sidecar is at the source line it names |
| `python maintenance/book_numbers_guard.py <page> [--rev REV]` | lists the numbers an edit changed outside `## Evidence` and code |
| `python maintenance/book_reanchor.py <page> [--dry-run]` | moves the `S<n> path:line` citations of a page whose lines moved |
| `python maintenance/book_gaps.py <run workspace> ...` | what the rounds of an optimization loop opened in this skill and the questions they found no page for |
| `python analysis/isa_diff.py <a.s> <b.s> [--stream]` | compares two `NN_final_isa.s` dumps: resources and opcode counts, registers and labels normalized |
| `python analysis/budget.py --arch-vgpr N --agpr N --waves W [--lds B]` or `--isa <s>` | gfx950 register and LDS budget, occupancy and the register ceiling of each reachable occupancy |
| `python analysis/hotspot_analyzer.py <dispatch_dir> --topk 15 --mode both` | the hot instructions of an ATT trace (`profile.md`) |
| `python analysis/pmc_l2_analyzer.py <counters.csv>` | L2 and HBM efficiency from rocprofv3 PMC counters (`profile.md`) |

They need Python 3.10 or later and PyYAML: without it `maintenance/book_lint.py` and `maintenance/book_index.py`
misread front matter, so lint reports errors and `--check` reports stale indexes and `sources` that are not there.
