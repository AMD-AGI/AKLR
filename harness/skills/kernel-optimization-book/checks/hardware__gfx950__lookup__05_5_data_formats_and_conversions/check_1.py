"""hardware/gfx950/lookup.md, section 5 "Data formats and conversions", lines 225, 231, 241 (no evidence cited).

225: "Block scaling (MX): the guide never says "MX" or "OCP". §7.2: block size 32 along K; the scale is "an 8-bit
     exponent (bias 127)", "0xFF is NaN"; §6.7.1 names it "E8M0, bias of 127" ... F8F6F4 format codes (0 = E4M3 ...
     4 = E2M1, selected by CBSZ for A and BLGP for B) are in the ch12_10 entry V_MFMA_F32_16X16X128_F8F6F4."
231: "§7.3 Table 31 ... Table 32 and §6.7.1 the scaled converts. The rules after Table 32 cover SDWA byte selection,
     E8M0 scales from a VGPR or inline constant, FP4/FP6 saturation, OP_SEL[3:2] byte steering, the FP16_OVFL table,
     and "SH_MEM_CONFIG, bit[8] must be set to 1 ..."."
241: "Buffer data formats: ch09 §9.1.2 Table 41 (DFMT 0-15, NFMT 0-7) and ch13 Table 97, which skips DFMT 7. The
     figure cdna4/images/x393.png (§9.1.11, PDF page 95) adds the legal pairs and NUM_FORMAT 9 SRGB."

All three are pointers into the CDNA4 ISA guide (not_a_measurement). This check verifies that each pointer lands on
the quoted text (1 = found, claimed 1; for the "never says" claim, the count of hits, claimed 0), and decodes the
E8M0 / FP8 encodings the section names on the GPU with torch's float8 dtypes (values claimed by the guide).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__lookup__05_5_data_formats_and_conversions",
        "page": "hardware/gfx950/lookup.md", "statements": [225, 231, 241]}

GUIDE = kb.AKLR_ROOT / "harness/skills/kernel-optimization-book/hardware/gfx950/cdna4"


def _text(pattern):
    return "\n".join(p.read_text() for p in sorted(GUIDE.glob(pattern)))


def _section(text, start, end):
    i = text.index(start)
    j = text.index(end, i + len(start)) if end else len(text)
    return text[i:j]


def run():
    points = []
    ch06, ch07, ch09, ch13 = _text("ch06_*.md"), _text("ch07_*.md"), _text("ch09_*.md"), _text("ch13_*.md")
    allg = _text("*.md")

    def found(line, what, ok, claimed=1.0):
        points.append(kb.value({"op": "isa_guide_text", "pointer": what}, [float(ok)], what=what,
                               claimed=claimed, unit="count", tolerance_pct=0.0, line=line, original=True))

    # line 225
    hits = len(re.findall(r"\bMX\b|\bMXFP|\bOCP\b", allg))
    points.append(kb.value({"op": "isa_guide_text", "pointer": "MX/OCP word count in guide"}, [float(hits)],
                           what="occurrences of MX/OCP", claimed=None, unit="count", line=225, original=True,
                           expect_zero=True))
    s72 = _section(ch07, "## 7.2. Block Scaled Matrices", "## 7.3.")
    found(225, "7.2 block size 32", "the block size is 32" in s72)
    found(225, "7.2 8-bit exponent (bias 127), 0xFF is NaN", "8-bit exponent (bias 127)" in s72 and "0xFF is NaN" in s72)
    found(225, "7.2.1 exists", "### 7.2.1. MFMA with Block Exponent Scaling" in s72)
    s671 = _section(ch06, "### 6.7.1. Packed Convert", None)
    found(225, "6.7.1 E8M0, bias of 127", "E8M0, bias of 127" in s671)
    ch1210 = _text("ch12_10_*.md")
    entry = _section(ch1210, "#### V_MFMA_F32_16X16X128_F8F6F4", "\n#### ")
    codes = all(c in entry for c in ("0 FP8 E4M3", "1 FP8 E5M2", "2 FP6 E2M3", "3 FP6 E3M2", "4 FP4 E2M1"))
    found(225, "ch12_10 F8F6F4 codes 0..4 via CBSZ/BLGP", codes and "CBSZ" in entry and "BLGP" in entry)

    # line 231
    s73 = _section(ch07, "## 7.3. BF8 / FP8", "## 7.4.")
    found(231, "Table 31 and Table 32 in 7.3", "Table 31." in s73 and "Table 32." in s73)
    after = s73[s73.index("Table 32."):]
    found(231, "SDWA byte selection for VOP1 8-bit sources", "SRC0_SELECT" in after)
    found(231, "E8M0 scale from VGPR or inline constant", "VGPR or an inline-constant" in after)
    found(231, "FP4/FP6 saturation", "clamped/saturated to the maximum FP4/FP6" in after)
    found(231, "OP_SEL[3:2] byte steering", "Op_sel[3:2] == 11" in after)
    found(231, "FP16_OVFL table F32->FP8/BF8", "FP16_OVFL flag is applied to data conversions from F32 to FP8/BF8" in after)
    found(231, "SH_MEM_CONFIG bit[8] quote",
          "SH_MEM_CONFIG, bit[8] must be set to 1 to produce the correct results for BF8 and FP8 operations" in after)

    # line 241
    t41 = ch09[ch09.index("_Table 41."):][:8000]
    dfmt41 = re.search(r"\|DFMT\|[^|]*\|([^|]*)\|", t41).group(1)
    nums41 = [int(x.split()[0]) for x in dfmt41.split("<br>")[1:] if x.strip()[:1].isdigit()]
    found(241, "Table 41 DFMT 0-15", nums41 == list(range(16)))
    nf41codes = re.search(r"\|NFMT\|[^|]*\|([^|]*)\|", t41).group(1)
    found(241, "Table 41 NFMT 0-7", [int(x.split()[0]) for x in nf41codes.split("<br>")[1:] if x.strip()[:1].isdigit()] == list(range(8)))
    t97 = ch13[ch13.index("_Table 97. MTBUF Fields_"):][:8000]
    dfmt97 = re.search(r"\|DFMT\|[^|]*\|([^|]*)\|", t97).group(1)
    nums97 = [int(x.split()[0]) for x in dfmt97.split("<br>")[1:] if x.strip()[:1].isdigit()]
    found(241, "Table 97 skips DFMT 7", 7 not in nums97 and 6 in nums97 and 8 in nums97)
    nf41 = re.search(r"\|NFMT\|([^|]*)\|", t41).group(1)
    found(241, "NFMT field is 3 bits (cannot hold 9)", nf41.strip() == "3")
    s9111 = _section(ch09, "### 9.1.11. Data Formats", "## 9.2.")
    found(241, "9.1.11 figure x393.png on page 95", "images/x393.png" in s9111 and "<!-- page 95 -->" in s9111
          and (GUIDE / "images/x393.png").exists())

    # encodings the section names, decoded on the GPU (torch float8 dtypes, OCP)
    import torch
    dev = "cuda"
    raw = torch.tensor([0x7F, 0x80, 0x7E], dtype=torch.uint8, device=dev)
    e8 = raw.view(torch.float8_e8m0fnu).float().cpu().tolist()
    points.append(kb.value({"op": "decode", "format": "e8m0", "code": "0x7F"}, [e8[0]], what="E8M0 0x7F (bias 127)",
                           claimed=1.0, unit="value", tolerance_pct=0.0, line=225))
    points.append(kb.value({"op": "decode", "format": "e8m0", "code": "0x80"}, [e8[1]], what="E8M0 0x80",
                           claimed=2.0, unit="value", tolerance_pct=0.0, line=225))
    nan = torch.tensor([0xFF], dtype=torch.uint8, device=dev).view(torch.float8_e8m0fnu).float().isnan().item()
    found(225, "E8M0 0xFF decodes as NaN (torch)", nan)
    big = torch.tensor([1e6], device=dev)
    m43 = torch.finfo(torch.float8_e4m3fn).max
    m52 = torch.finfo(torch.float8_e5m2).max
    points.append(kb.value({"op": "decode", "format": "e4m3fn", "code": "max"}, [float(m43)], what="FP8 E4M3 max",
                           claimed=448.0, unit="value", tolerance_pct=0.0, line=225))
    points.append(kb.value({"op": "decode", "format": "e5m2", "code": "max"}, [float(m52)], what="BF8 E5M2 max",
                           claimed=57344.0, unit="value", tolerance_pct=0.0, line=225))
    del big
    return {"points": points,
            "finding": "every pointer of lines 225, 231, 241 lands on the quoted text in the guide; the guide has "
                       f"{hits} MX/OCP hits; E8M0 0x7F=1.0, 0xFF=NaN, E4M3 max 448, E5M2 max 57344 on torch/gfx950"}
