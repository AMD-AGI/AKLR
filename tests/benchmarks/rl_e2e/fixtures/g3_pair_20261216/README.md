# The G3 pair of 2026-12-16: the lines the G3 parsers read

The two arms of the G3 pair of 2026-12-16 (Miles Fully-Async 4+4, Qwen3.5-35B-A3B, 12 steps, AKLR off then on, one
whitelisted 8 x MI355X node; AKLR served no op in it). `tests/benchmarks/rl_e2e/test_g3_verdict.py` replays them.

| File | What it is |
| :--- | :--- |
| `g3_aklr_off.log.txt`, `g3_aklr_on.log.txt` | the arms' logs cut from 28 075 and 28 231 lines to 53 and 443: the per-step metric records, AKLR's hook, trace and weight-epoch lines, the three `post-warmup freeze_gc failed` warnings with their tracebacks, the engines' launch and ready lines. IPv4 addresses are replaced; the parsers read the same from these as from the full logs |
| `mem_monitor.csv.txt` | the 10 s memory and busy samples of the job inside the two arms' windows |
| `run_windows.jsonl` | the start and end epoch of each arm |
| `20261216_g3_async_4p4_aklr_off.json`, `20261216_g3_async_4p4_aklr_on.json` | the two arms' run JSONs as they were published then (from the full logs): the parser must read the same from the fixture logs, and `tests/benchmarks/rl_e2e/test_track_b.py` publishes them as an earlier gate pair |

The files are named `.log.txt` and `.csv.txt` so that no ignore rule for `*.log` and `*.csv` drops them.
