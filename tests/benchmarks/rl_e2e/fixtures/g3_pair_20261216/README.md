# A real G3 pair: the lines its parsers read

Two arms of Miles Fully-Async 4+4 (Qwen3.5-35B-A3B, 12 steps, AKLR off then on, one node of eight MI355X; AKLR served
no op). `test_g3_verdict.py` replays them, and the runner stub of the daily job's tests logs them.

| File | What it is |
| :--- | :--- |
| `g3_aklr_{off,on}.log.txt` | the arms' logs cut to the per-step records, AKLR's hook, trace and weight-epoch lines, the `freeze_gc` warnings with their tracebacks, the engines' launch and ready lines; IPv4 addresses are replaced |
| `mem_monitor.csv.txt` | the job's memory samples, every 10 s, inside the two arms' windows (`run_windows.jsonl`) |
| `20261216_g3_async_4p4_aklr_{off,on}.json` | the run JSONs made from the full logs |

`.log.txt` and `.csv.txt`: an ignore rule for `*.log` and `*.csv` would drop them.
