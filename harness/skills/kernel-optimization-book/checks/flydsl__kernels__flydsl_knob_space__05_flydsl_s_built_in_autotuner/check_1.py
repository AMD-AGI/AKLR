"""flydsl/kernels/flydsl_knob_space.md, section "FlyDSL's built-in autotuner", line 143 (unmarked, no evidence):
"**aiter does not use it for GEMM.** It sweeps offline and writes the per-shape CSV that `tuned_gemm` reads at
dispatch: decide offline, bake the answer, never search in the serving path."

A statement about what aiter's code does, so the check reads the installed aiter and FlyDSL sources (no GPU):
  - which aiter modules import flydsl.autotune (expected: no GEMM module);
  - that tuned_gemm reads its config from a CSV and on a miss falls back to a fixed default, with no search;
  - how many FlyDSL kernel rows the shipped tuned GEMM CSVs carry (the baked offline answers);
  - that FlyDSL's Autotuner searches only on a cache/artifact/default miss or under FLYDSL_AUTOTUNE.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import os, re, glob, inspect

META = {"order": "flydsl__kernels__flydsl_knob_space__05_flydsl_s_built_in_autotuner",
        "page": "flydsl/kernels/flydsl_knob_space.md", "statements": [143]}

IMPORT = re.compile(r"^\s*(from\s+flydsl(\.autotune)?\s+import\s+[^\n]*\b(autotune|Config|Autotuner)\b"
                    r"|import\s+flydsl\.autotune|@\s*(flydsl\.)?autotune\b)", re.M)


def run():
    import aiter, flydsl
    import importlib; fat = importlib.import_module("flydsl.autotune")
    root = os.path.dirname(aiter.__file__)
    users = []
    for path in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        text = open(path, errors="ignore").read()
        if IMPORT.search(text):
            users.append(os.path.relpath(path, root))
    gemm_users = [p for p in users if "gemm" in p.lower()]
    tg = open(os.path.join(root, "tuned_gemm.py")).read()
    reads_csv = int("pd.read_csv" in tg)
    searches_in_tg = int(bool(re.search(r"autotune|do_bench|Autotuner", tg)))
    flydsl_rows = {}
    for csv in glob.glob(os.path.join(root, "configs", "*tuned*gemm*.csv")):
        if "untuned" in csv:
            continue
        n = sum(1 for line in open(csv, errors="ignore") if "flydsl" in line.lower())
        if n:
            flydsl_rows[os.path.basename(csv)] = n
    src = inspect.getsource(fat.Autotuner.resolve_config)
    guarded = int("if not force and key in self.cache" in src and "if not force and self.default is not None" in src)
    place = {"op": "gemm", "stack": "aiter " + getattr(aiter, "__version__", "?") + ", flydsl " + getattr(flydsl, "__version__", "?")}
    points = [
        kb.value(dict(place, what="aiter GEMM modules importing flydsl.autotune"), [float(len(gemm_users))],
                 what="aiter GEMM modules that import flydsl.autotune", claimed=None, unit="count", line=143),
        kb.value(dict(place, what="aiter modules importing flydsl.autotune"), [float(len(users))],
                 what="aiter modules of any op that import flydsl.autotune: " + ", ".join(sorted(users)),
                 unit="count", line=143),
        kb.value(dict(place, what="tuned_gemm reads CSV"), [float(reads_csv)],
                 what="tuned_gemm.py calls pd.read_csv for its per-shape config (1 = yes)", unit="flag", line=143),
        kb.value(dict(place, what="tuned_gemm searches"), [float(searches_in_tg)],
                 what="tuned_gemm.py references autotune/do_bench (1 = searches at dispatch)", unit="flag", line=143),
        kb.value(dict(place, what="flydsl rows in shipped tuned GEMM CSVs"), [float(sum(flydsl_rows.values()))],
                 what="rows naming a flydsl kernel in configs/*tuned*gemm*.csv: " + str(flydsl_rows), unit="count",
                 line=143),
        kb.value(dict(place, what="flydsl Autotuner searches only on miss or FLYDSL_AUTOTUNE"), [float(guarded)],
                 what="Autotuner.resolve_config returns cached/artifact/default config unless FLYDSL_AUTOTUNE (1 = yes)",
                 unit="flag", line=143),
    ]
    finding = (f"{len(gemm_users)} aiter GEMM modules import flydsl.autotune (all importers: {sorted(users)}); "
               f"tuned_gemm reads CSV={bool(reads_csv)}, searches={bool(searches_in_tg)}; "
               f"flydsl rows in tuned GEMM CSVs: {flydsl_rows}; FlyDSL autotuner skips search when a cache, "
               f"artifact or default exists unless FLYDSL_AUTOTUNE: {bool(guarded)}")
    return {"points": points, "finding": finding}
