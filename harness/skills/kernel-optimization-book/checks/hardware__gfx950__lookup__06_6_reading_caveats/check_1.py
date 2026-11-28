"""hardware/gfx950/lookup.md, section 6 "Reading caveats", line 257 (no evidence cited):
"Text only in images. grep cannot find what these figures carry; open them: cdna4/images/x276.png (block-scale
formula, ch07 7.2, page 64), x280.png (encoding of the scaled MFMA, ch07 7.2.1, page 64; no 13 Fields table
restates it), x346.png (buffer address equation, ch09 9.1.1, page 83), x359.png (Figure 4, buffer addressing,
ch09 9.1.5, page 87), x377.png (LDS and memory address of a buffer load to LDS, ch09 9.1.9, page 92) and
x393.png (legal data-format pairs, ch09 9.1.11, page 95)."

A pointer, not a GPU relation. This check reads the converted manual (no GPU): each figure exists, is
referenced once, under the heading and <!-- page N --> marker the page names, and the strings that only the
figure carries (read off the image by eye on 2026-11-27) are found by grep in no converted .md file.
Per figure: value 1 = place checked and holds, 0 = does not. Counts of grep hits are reported beside them.
"""
import glob, os, re, sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__lookup__06_6_reading_caveats", "page": "hardware/gfx950/lookup.md",
        "statements": [257]}

CDNA4 = "/exp/aklr/harness/skills/kernel-optimization-book/hardware/gfx950/cdna4"

# figure: (chapter file, heading prefix, PDF page, strings the figure carries that the text should not)
FIGS = {
    "x276": ("ch07", "## 7.2.", 64, [r"Ax\[1\] \* Bx\[2\]", r"Scales for B", r"Ax\[4\]"]),
    "x280": ("ch07", "### 7.2.1.", 64, [r"VOP3PX2", r"SCALE_SRC[01]", r"NEG_HI.*SCALE"]),
    "x346": ("ch09", "### 9.1.1.", 83, [r"\bbaseOffset\b", r"Inst_offset", r"Stride \* \(Vindex"]),
    "x359": ("ch09", "### 9.1.5.", 87, [r"inst_offset \+ vgpr_offset",
                                         r"const_stride \* \(vgpr_index"]),
    "x377": ("ch09", "### 9.1.9.", 92, [r"LDSbase \+ LDS_offset", r"idx_vgpr \+ TIDinWave",
                                         r"Base \+ mem_offset"]),
    "x393": ("ch09", "### 9.1.11.", 95, [r"SRGB", r"10_10_10_2.*SSCALED"]),
}


def run():
    mds = sorted(glob.glob(os.path.join(CDNA4, "*.md")))
    texts = {m: open(m).read() for m in mds}
    points, bad = [], []
    for fig, (chap, head, page, needles) in FIGS.items():
        exists = os.path.getsize(os.path.join(CDNA4, "images", fig + ".png")) > 0
        refs = [(m, i) for m in mds for i, l in enumerate(texts[m].splitlines(), 1) if f"images/{fig}.png" in l]
        placed = False
        if len(refs) == 1 and os.path.basename(refs[0][0]).startswith(chap):
            pg, h = None, None
            for i, l in enumerate(texts[refs[0][0]].splitlines(), 1):
                m = re.match(r"<!-- page (\d+) -->", l)
                if m: pg = int(m.group(1))
                if l.startswith("#"): h = l
                if i == refs[0][1]: break
            placed = pg == page and h is not None and h.startswith(head)
        hits = {n: sum(len(re.findall(n, t)) for t in texts.values()) for n in needles}
        only_image = all(v == 0 for v in hits.values())
        ok = exists and placed and only_image
        if not ok: bad.append(fig)
        place = {"op": "isa_doc", "figure": fig, "section": head.strip("# ."), "pdf_page": page}
        points.append(kb.value(place, [1.0 if ok else 0.0], what="figure exists, sits where named, its text "
                               "found by no grep", claimed=1.0, unit="count", tolerance_pct=0.0, original=True,
                               line=257, exists=exists, placed=placed, grep_hits=hits))
    # "no 13 Fields table restates" the scaled-MFMA encoding
    ch13 = "".join(t for m, t in texts.items() if os.path.basename(m).startswith("ch13"))
    n13 = len(re.findall(r"VOP3PX2|SCALE_SRC|0xD3AC|D3AC", ch13))
    points.append(kb.value({"op": "isa_doc", "figure": "x280", "section": "13 Fields tables"}, [float(n13)],
                           what="ch13 mentions of the scaled-MFMA encoding (VOP3PX2/SCALE_SRC/D3AC); the page says 0",
                           unit="count", line=257))
    # x359's "Full equations" (Index, Offset) and its ADDRESS line, which grep DOES find: 9.1.5.2 (swizzled)
    # restates them as text. Reported as a count; > 0 means "text only in images" is partly not so for x359.
    restated = [r"Index = \(inst_idxen \? vgpr_index : 0\)", r"Offset = \(inst_offen \? vgpr_offset : 0\) \+ inst_offset",
                r"const_base \+ sgpr_offset \+ buffer_offset"]
    nre = sum(1 for n in restated if any(re.search(n, t) for t in texts.values()))
    points.append(kb.value({"op": "isa_doc", "figure": "x359", "section": "9.1.5.2 text"}, [float(nre)],
                           what="of x359's 3 equations (Index, Offset, ADDRESS), how many grep finds as text",
                           unit="count", line=257))
    # control: a string the text does carry is found (the grep works)
    nctl = sum(len(re.findall(r"const_add_tid_enable", t)) for t in texts.values())
    points.append(kb.value({"op": "isa_doc", "figure": "control", "section": "9.1.5"}, [float(nctl)],
                           what="grep hits for a text-borne term (const_add_tid_enable), must be > 0", unit="count",
                           line=257, control=True))
    return {"points": points, "finding": ("all six figures exist where named and their own strings are in no "
                                          "converted file" if not bad else f"fails for {bad}")
            + f"; x359 equations also in text: {nre}/3; ch13 hits for the scaled-MFMA encoding: {n13}; control grep hits: {nctl}"}


if __name__ == "__main__":
    import json; print(json.dumps(run(), indent=1, default=str))
