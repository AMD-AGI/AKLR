# Tools beside the kernel optimization book

These are AKLR's own tools for keeping `harness/skills/kernel-optimization-book` against the library. They read
AKLR's contracts and kernel definitions; the book does not depend on them, and its pages name none of these files.

| File | What it does |
|---|---|
| `advise.py <schema.json>` | For one task: its floor per workload (`roofline.py`), the case pages and delivered kernels nearest to its shape, and the comparisons measured near it (`points.jsonl`) |
| `roofline.py <schema.json>` | The floor of each workload of a schema and the term that sets it |
| `book_sources.py [page ...]` | Writes the whole kernels behind a case page under `sources/<page>/`, from the definitions `cases/<page>.json` maps; `--check` writes nothing and fails on an entry that does not resolve or a mapping that names a definition file by its hashed name |
| `book_case_kernels.py` | Do the files `cases/<page>.json` still describe the case pages and the checkout's kernels (STALE, DRIFT, PIN, WEAK) |

`cases/<page>.json` maps a case page to the kernel definitions it is written for, by folder and source anchor,
never by a definition file's name: that name is a hash of the file's content and changes whenever the kernel is
measured or delivered anew.
