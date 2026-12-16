#!/usr/bin/env python3
"""summary.py [--against <dir>] <out dir> [<out dir> ...]: accuracy.sh's results, one block per run: GSM8K's score
with its sample count and a 95% Wilson interval, the Kimi Vendor Verifier's passes and each failed check, NIAH's exact
match, and each phase's acceptance length (1 + accepted / drafts over the phase), the al phases' (al1, al2, ...: real
prompts, a fixed seed a request) each a run of its own. Writes <out dir>/acc/summary.json beside; a run given with
--against (another session's reference run, read beside this one) is read only, nothing written into it."""

import glob
import json
import math
import os
import re
import sys


def wilson(k, n, z=1.96):
    if not n:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def al(acc, phase):
    try:
        t0 = json.load(open(f"{acc}/spec_{phase}_t0.json"))
        t1 = json.load(open(f"{acc}/spec_{phase}_t1.json"))
        drafts = t1["spec_decode_num_drafts"] - t0["spec_decode_num_drafts"]
        acc_tok = t1["spec_decode_num_accepted_tokens"] - t0["spec_decode_num_accepted_tokens"]
        return 1 + acc_tok / drafts if drafts else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def secs(acc, phase):
    try:
        return int(open(f"{acc}/{phase}_t1").read()) - int(open(f"{acc}/{phase}_t0").read())
    except (OSError, ValueError):
        return None


def lm_eval(acc, phase):
    """{metric: (score, n, lo, hi)} of the phase's lm-eval results file."""
    files = sorted(glob.glob(f"{acc}/{phase}/**/results*.json", recursive=True))
    if not files:
        return None
    data = json.load(open(files[-1]))
    out = {}
    for task, metrics in (data.get("results") or {}).items():
        ns = (data.get("n-samples") or {}).get(task) or {}
        n = ns.get("effective") or ns.get("original") or 0
        for key, value in metrics.items():
            if key.startswith("exact_match,") and isinstance(value, (int, float)):
                lo, hi = wilson(round(value * n), n)
                out[f"{task} {key.split(',', 1)[1]}"] = (value, n, lo, hi)
    return out


def kvv(acc):
    files = glob.glob(f"{acc}/kvv/**/kimi_vendor_report.json", recursive=True)
    if not files:
        compat = glob.glob(f"{acc}/kvv/**/results_kimi_vendor_*.json", recursive=True)
        if compat:
            r = json.load(open(compat[-1]))
            return {"error": json.dumps(r.get("integration_error") or r)[:300]}
        return None
    rep = json.load(open(files[-1]))
    res = rep.get("results") or []
    passed = sum(r.get("status") == "passed" for r in res)
    fails = [
        f"{r.get('suite')}:{r.get('line')} {r.get('mode')}: {' '.join(str(r.get('message') or '').split())[-200:]}"
        for r in res
        if r.get("status") != "passed"
    ]
    return {"passed": passed, "total": len(res), "fails": fails}


def niah(acc):
    try:
        text = open(f"{acc}/niah/niah8k.txt").read().strip()
    except OSError:
        return None
    return text.splitlines()[0] if text else ""


def sanity(acc):
    """sanity_eval.py's verdict: (verdict, right, total, the wrong answers), or None without its file."""
    try:
        d = json.load(open(f"{acc}/sanity/sanity.json"))
    except (OSError, ValueError):
        return None
    wrong = [
        f"{r['phase']} {r['prompt']!r} -> {r.get('error') or r.get('text')!r}"
        for r in d["rows"]
        if not r["right"] and r.get("gated", True)
    ]
    return d["verdict"], d["right"], d["total"], wrong


def al_runs(acc):
    """accuracy.sh's al phases, in run order: al1, al2, ..."""
    found = [os.path.basename(f)[: -len("_t0")] for f in glob.glob(f"{acc}/al*_t0")]
    return sorted((f for f in found if re.fullmatch(r"al\d+", f)), key=lambda f: int(f[2:]))


def al_requests(acc, phase):
    try:
        return json.load(open(f"{acc}/{phase}/al.json"))
    except (OSError, ValueError):
        return None


def summarize(out):
    acc = f"{out}/acc"
    s = {"dir": out, "phases": {}}
    for phase in ("sanity", "gsm", *al_runs(acc), "kvv", "niah"):
        if not os.path.exists(f"{acc}/{phase}_t0"):
            continue
        p = {"seconds": secs(acc, phase), "al": al(acc, phase)}
        if phase == "gsm":
            p["scores"] = lm_eval(acc, phase)
        elif phase == "kvv":
            p["kvv"] = kvv(acc)
        elif phase == "niah":
            p["niah"] = niah(acc)
        elif phase == "sanity":
            p["sanity"] = sanity(acc)
        else:
            p["requests"] = al_requests(acc, phase)
        s["phases"][phase] = p
    return s


def show(s):
    print(f"== {s['dir']}")
    for phase, p in s["phases"].items():
        al_txt = f"AL {p['al']:.3f}" if p.get("al") else "AL -"
        head = f"  {phase}: {p.get('seconds')} s, {al_txt}"
        if "scores" in p:
            if not p["scores"]:
                print(head + ", no results file")
            for name, (v, n, lo, hi) in (p["scores"] or {}).items():
                print(f"{head}, {name}: {v:.4f} (n={n}, 95% CI {lo:.4f}-{hi:.4f})")
        elif "kvv" in p:
            k = p["kvv"]
            if not k:
                print(head + ", no report")
            elif "error" in k:
                print(head + f", error {k['error']}")
            else:
                print(head + f", passed {k['passed']}/{k['total']}")
                for f in k["fails"]:
                    print(f"      FAIL {f}")
        elif "niah" in p:
            print(head + f", {p.get('niah')}")
        elif "sanity" in p:
            v = p["sanity"]
            print(head + (f", sanity {v[0]} {v[1]}/{v[2]}" if v else ", sanity: no sanity.json (FAIL)"))
            for w in v[3] if v else []:
                print(f"      wrong {w}")
        else:
            r = p.get("requests") or {}
            print(
                head
                + (
                    f", {r['requests']} requests, {r['errors']} errors ({r['source']})"
                    if r
                    else ", no al.json"
                )
            )


def _dirs(argv):
    """(directory, writable) in the order given: a directory after --against is read only."""
    out, against = [], False
    for arg in argv:
        if arg == "--against":
            against = True
            continue
        out.append((arg, not against))
        against = False
    return out


if __name__ == "__main__":
    dirs = _dirs(sys.argv[1:])
    runs = [summarize(d) for d, _ in dirs]
    for r in runs:
        show(r)
    for (directory, writable), run in zip(dirs, runs):
        if not writable:
            continue
        try:
            with open(os.path.join(directory, "acc", "summary.json"), "w") as f:
                json.dump(run, f, indent=1, default=str)
        except OSError as error:
            print(f"(summary.json not written: {error})")
