# What `gaps --also-json` writes (aklr-gaps/1)

`fuse_kernel gaps <trace> --also-json F` (and `--json`, to stdout) writes one JSON object a line, a line a site: a
kernel family between the kernels before and after it in a step. `survey.sh` writes one a concurrency as
`<out>/c<N>/gaps.jsonl`. It is the file other tools read: a reader outside this package reads these fields and no
others, and takes the lines whose `format` it knows (a line with none is `aklr-gaps/1`). A field renamed, removed
or given another meaning takes the next version; a field added does not.

Shares and gaps are fractions of the served step (0.01 is 1%), times are microseconds. A trace's steps are those
`--bs` and `--stage` keep: the draft model's and prefill's kernels are not sites.

| field | type | what it is |
|---|---|---|
| `format` | string | `aklr-gaps/1` |
| `site` | string | `before>family>after`, `\|` at a step's start or end |
| `family` | string | the kernel family, `site`'s middle: one name for the builds of a kernel per shape |
| `raw` | string | the site's most frequent kernel name as the trace has it |
| `per_step` | number | calls a step |
| `us` | number | a call's time, the tracer's own share taken out; a collective's (an all-reduce, an all-gather): its fastest tenth of calls, the others waiting for a rank, and at most 3x its family's fastest tenth (a site waiting at every call, a step's first all-reduce: `note` says so) |
| `share` | number | of the step, `per_step x us` |
| `alone` | number | the share of its time with no other kernel running (0 to 1): the gap counts this part only |
| `who` | string | `provider`, `plugin` or `coverage` (an AKLR op runs it, or lists it as its baseline), `new op` (no op does), `glue`, `no kernel`, `no census` (run without `--census`: unknown); `coverage?` and `plugin?` are guesses (the head of gaps.py says each role) |
| `ops` | list of strings | the AKLR ops of `who` |
| `schemas` | list of strings | the committed schema files whose kernel launches this family (the census's) |
| `scenario` | string | the op's scenario at this site where its floor names one, else empty |
| `floor_us` | number or null | a call's floor ([CATALOGUE_FORMAT.md](models/CATALOGUE_FORMAT.md)); null where none matches |
| `floor_from` | string | `catalogue` or `book`; empty with no floor |
| `gap` | number or null | of the step, `per_step x (us - floor_us) x alone`, null with no floor |
| `attainment` | number or null | `floor_us / us`: 1 at the floor |
| `adjusted` | number or null | the gap as SKILL step 6 prices it: 0 within 1.3x of the floor, half within 1.5x, whole further |
| `note` | string | why the role is what it is, an op that fell back at these rows, a floor that is an estimate; `; ` between |

A reader ranks by `adjusted` (what a kernel at its floor would take off the step), not by `share`: Kimi-K3 SGLang
at 8 requests, `_m64_expert_gate_up` is 22% of the step at 88% of its floor (1.3% to take), `_m64_front_fused`
8.5% at 49% (4.3%). A site with no floor is not one with nothing to take: rank those by `share x alone`.
