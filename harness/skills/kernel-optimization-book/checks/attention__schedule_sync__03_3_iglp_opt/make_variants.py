"""Write the arms of check_1/check_2: the delivered FlyDSL MLA-prefill short-sequence kernel (iglp_opt(1) in every
non-diagonal step) with the one line that calls iglp_opt replaced. Run once; the folders are kept beside the checks."""
import json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = "/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json"
LINE = "                    rocdl.iglp_opt(1)\n"
IND = "                    "
# strategy 1 (MFMASmallGemmOpt) as LLVM builds it: MFMACount*3 x {DS 2, MFMA 1}, sync id 0; the region holds the 12 S MFMAs
MIRROR = (IND + "for _ in range(36):\n" + IND + "    rocdl.sched_group_barrier(0x080, 2, 0)\n"
          + IND + "    rocdl.sched_group_barrier(0x008, 1, 0)\n")
# every class named: per MFMA one DS read/DS op pair, one TRANS (exp), two VALU
NAMED = (IND + "for _ in range(12):\n" + IND + "    rocdl.sched_group_barrier(0x008, 1, 0)\n"
         + IND + "    rocdl.sched_group_barrier(0x080, 2, 0)\n"
         + IND + "    rocdl.sched_group_barrier(0x400, 1, 0)\n"
         + IND + "    rocdl.sched_group_barrier(0x002, 2, 0)\n")
PV_AT = "                if const_expr(diagonal):\n                    pv = [_exp2(x - mrun) for x in sv]\n"
MOVE_AT = "                raw = []\n"   # after the K-fragment loads in source order, before the S MFMAs: same region

VARIANTS = {
    "iglp1": None,                                      # as delivered
    "none": IND + "pass\n",
    "iglp1_twice": LINE + LINE,
    "iglp0": IND + "rocdl.iglp_opt(0)\n",
    "iglp2": IND + "rocdl.iglp_opt(2)\n",
    "iglp3": IND + "rocdl.iglp_opt(3)\n",
    "hand_mirror1": MIRROR,
    "hand_named": NAMED,
    "hand_named_iglp1": NAMED + LINE,
    "hand_mirror1_iglp1": MIRROR + LINE,
}

def main():
    sources = {s["path"]: s["content"] for s in json.loads(Path(SRC).read_text())["kernel"]["sources"]}
    base = sources["short_attn.py"]
    assert base.count(LINE) == 1 and base.count(MOVE_AT) == 1 and base.count(PV_AT) == 1
    out = dict(VARIANTS)
    for name, repl in out.items():
        text = base if repl is None else base.replace(LINE, repl)
        write(name, sources, text)
    # moved: the call out of the step's head into its middle (still inside the non-diagonal guard's region)
    moved = base.replace(LINE, IND + "pass\n").replace(
        MOVE_AT, "                if const_expr(not diagonal):\n" + LINE + MOVE_AT)
    write("iglp1_moved", sources, moved)
    # a second call in the step's other region: the exp + PV block after the lazy-rescale branch
    for n in (1, 3):
        both = base.replace(PV_AT, "                if const_expr(not diagonal):\n" + IND + f"rocdl.iglp_opt({n})\n" + PV_AT)
        write(f"iglp1_pv{n}", sources, both)
    # a region cut (sched_barrier(0)) between the K loads and the S MFMAs, the call before it
    cut = base.replace(MOVE_AT, "                rocdl.sched_barrier(0)\n" + MOVE_AT)
    write("iglp1_cut", sources, cut)

def write(name, sources, text):
    d = HERE / "arms" / name
    d.mkdir(parents=True, exist_ok=True)
    for p, c in sources.items():
        (d / p).write_text(text if p == "short_attn.py" else c)

if __name__ == "__main__":
    main()
