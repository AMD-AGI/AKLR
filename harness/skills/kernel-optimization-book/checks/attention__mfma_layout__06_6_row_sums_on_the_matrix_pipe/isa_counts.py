"""Compile both arms of check_1 (delivered short_attn.py: VALU row sum; rowsum_mfma/short_attn.py: MFMA row sum) with
FlyDSL's ISA dump in a fresh cache and count, in each kernel's ISA, v_add_f32, v_permlane*_swap, MFMAs and the
.vgpr_count / spill lines. Not a timing: run it with nothing else measuring.  python3 isa_counts.py"""
import os, re, subprocess, sys, tempfile, json
HERE = os.path.dirname(os.path.abspath(__file__))
DELIVERED = "/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json"
CHILD = r'''
import sys, importlib.util, torch
sys.path.insert(0, "/exp"); 
spec = importlib.util.spec_from_file_location("sa", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
n, h = int(sys.argv[2]), 12
q = torch.randn(n, h*192, dtype=torch.bfloat16, device="cuda"); k = torch.randn_like(q); v = torch.randn(n, h*128, dtype=torch.bfloat16, device="cuda")
o = torch.empty_like(v); m.launcher(n, h, 192, 128, 0.0721)(q, k, v, o); torch.cuda.synchronize()
'''
def vregs(text):
    regs = set()
    for a, b in re.findall(r"\bv\[(\d+):(\d+)\]", text):
        regs.update(range(int(a), int(b) + 1))
    regs.update(int(x) for x in re.findall(r"\bv(\d+)\b", text))
    return regs


def gaps(body):
    """for each v_cvt_pk_bf16_f32: the instructions up to the first MFMA that reads its destination register"""
    out = []
    for i, l in enumerate(body):
        if not l.startswith("v_cvt_pk_bf16_f32"):
            continue
        dst = l.split()[1].rstrip(",")
        for j in range(i + 1, min(i + 40, len(body))):
            if body[j].startswith("v_mfma") and int(dst[1:]) in vregs(body[j].split(None, 1)[1].split(",", 1)[1]):
                out.append(body[i + 1:j])
                break
    # wait states between the pack and its first MFMA reader: instructions between them (an s_nop N counts N+1)
    ws = [sum(int(x.split()[1], 0) + 1 if x.startswith("s_nop") else 1 for x in g) for g in out]
    return {"packs_read_by_mfma": len(ws), "min_wait_states": min(ws) if ws else None,
            "under_2": [" ; ".join(x.split()[0] for x in g) or "(adjacent)" for g, w in zip(out, ws) if w < 2]}


def count(src, n=893):
    home = tempfile.mkdtemp(prefix="isa_")
    env = dict(os.environ, HOME=home, FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=home + "/dump", KBCHECK_NO_TRACER="1")
    subprocess.run([sys.executable, "-c", CHILD, src, str(n)], env=env, check=True, capture_output=True)
    out = {}
    for root, _, files in os.walk(home + "/dump"):
        for f in files:
            if not f.endswith(".s"): continue
            s = open(os.path.join(root, f)).read()
            body = [l.strip() for l in s.splitlines() if l.strip() and not l.strip().startswith((".", ";"))]
            out = {"v_add_f32": sum(1 for l in body if re.match(r"v_add_f32(_e32|_e64)?\s", l)),
                   "v_pk_add_f32": sum(1 for l in body if re.match(r"v_pk_add_f32\s", l)),
                   "permlane_swap": sum(1 for l in body if l.startswith("v_permlane") and "swap" in l.split()[0]),
                   "mfma": sum(1 for l in body if l.startswith("v_mfma")),
                   "vgpr_count": re.findall(r"\.vgpr_count:\s+(\d+)", s), "agpr_count": re.findall(r"\.agpr_count:\s+(\d+)", s),
                   "spill": re.findall(r"\.vgpr_spill_count:\s+(\d+)", s), "file": f,
                   "after_cvt_pk": gaps(body)}
    return out
if __name__ == "__main__":
    sys.path.insert(0, "/exp"); import kbcheck as kb
    d = str(kb.unpack_impl(DELIVERED, tempfile.mkdtemp(prefix="deliv_")))
    for label, src in (("VALU adds + permlane (delivered)", d + "/short_attn.py"),
                       ("MFMA all-ones row sum", HERE + "/rowsum_mfma/short_attn.py"),
                       ("MFMA all-ones row sum, inline-asm pack", HERE + "/rowsum_mfma_asmpack/short_attn.py")):
        for n in (893, 4096):
            print(label, "n_q", n, json.dumps(count(src, n)))
