# Test cases

A statement of the book that gives a number names, in its evidence line, the test case that measures it:
`check: checks/<order>/check_<k>.py`. An order is one section of one page; its folder holds the test cases
written for that section, with the kernels and helpers they build.

| File | What it is |
|---|---|
| `<order>/check_<k>.py` | One test case: builds its arms, checks each arm's output against the baseline, times the arms in paired rounds and records a verdict per place (a shape and two arms) |
| `<order>/check_<k>.expected.json` | Its frozen result: per place who was faster or that the two tied, as the author's GPU and a second GPU agreed. A place the two GPUs did not agree on is frozen as `unstable`: no page states a winner there |
| `kbcheck.py` | The harness the test cases import: a task from a schema, the baseline, inputs, paired timing with the cache flushed (the library's own graph timer), the 2% tie rule, records |
| `kernels/` | Kernels several test cases use as arms: two independent FlyDSL kernels for each of four tasks |
| `maps/points.jsonl` | Every place of every frozen test case in one file, read by `analysis/advise.py` |

Run them again with `python maintenance/kb_recheck.py` (see its header: `--shard I/N` for one GPU of N, `--only`
for a part, `--list` to see what would run). A FLIP in its output is a place whose outcome is no longer the
frozen one: read the page that cites the test case again before trusting it.

A statement is added with its test case: write `check_<k>.py` against `kbcheck.py`, run it three times on one
GPU and once more on another, freeze it (`python checks/kbcheck.py freeze <check> --also <the other GPU's
records>`), and cite it from the evidence line. `maintenance/kb_lint.py` fails a page that cites a test case
without a frozen result, and lists the marked statements that have none.
