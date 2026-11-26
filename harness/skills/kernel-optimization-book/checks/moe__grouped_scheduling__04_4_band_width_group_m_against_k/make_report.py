"""Writes /shared/results/<order>.json from the kbcheck verdict lines (run after the 3 runs of every check)."""
import json, subprocess, sys
HERE = "/shared/checks/moe__grouped_scheduling__04_4_band_width_group_m_against_k"
ORDER = "moe__grouped_scheduling__04_4_band_width_group_m_against_k"


def lines(check):
    out = subprocess.run([sys.executable, "/exp/kbcheck.py", "verdict", f"{HERE}/{check}"], capture_output=True,
                         text=True).stdout
    return [l.strip() for l in out.splitlines() if l.startswith("[")]


c1, c2, c3 = lines("check_1.py"), lines("check_2.py"), lines("check_3.py")
nt_slices = [l for l in c1 if "layout=nt xcd_placement=slices" in l]
orig172 = [l for l in nt_slices if ("n=5760 k=2944" in l or "n=2944 k=5760" in l)]
deal = [l for l in c1 if "xcd_placement=deal" in l]
nn = [l for l in c1 if "layout=nn" in l] + [l for l in nt_slices if "n=5760 k=2944" in l or "n=2944 k=5760" in l]
ident = [l for l in c1 if "xcd_placement=identity" in l]
S = json.load(open(f"{HERE}/statements.json"))
for s in S:
    s["tested"] = {"170": nt_slices + ident, "172": nt_slices, "176": nt_slices + c2, "181": nn, "183": c3,
                   "187": deal}[str(s["line"])]
rep = {"order": ORDER, "page": "moe/grouped_scheduling.md", "section": "4. Band width (GROUP_M) against K",
       "statements": S, "found": json.load(open(f"{HERE}/found.json")), "minutes": int(sys.argv[1])}
json.dump(rep, open(f"/shared/results/{ORDER}.json", "w"), indent=1)
print("written", len(S), "statements;", sum(len(s["tested"]) for s in S), "tested lines")
