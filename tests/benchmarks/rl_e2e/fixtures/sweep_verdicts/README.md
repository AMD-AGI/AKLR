`20261217_l1b_smoke_as_run_v1.json` is the sweep verdict of the L1b smoke test as it was written on 2026-12-17, by the
rule of that day: `outcome: pass` with five of its fourteen points `INCONCLUSIVE` and no re-test. It has no
`verdict_version`. `gates/g3_verdict.py` must not take it for a confirmed gain (tests/benchmarks/rl_e2e/test_g3_verdict.py).
