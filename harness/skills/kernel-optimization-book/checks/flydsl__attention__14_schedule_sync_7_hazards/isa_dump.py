"""Compile one variant of the mla_prefill kernel with FLYDSL_DUMP_IR into a fresh cache, run it once, print the
final ISA's counts as JSON. Run as a subprocess by check_1.py (the dump env must be set before flydsl is imported)."""
import json, os, re, sys, tempfile
src, out = sys.argv[1], sys.argv[2]
os.environ["FLYDSL_DUMP_IR"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = out
os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, "/exp")
import kbcheck as kb
T = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_lse_prefix_no_causal_n_heads12_"
     "qk_head_dim192_v_head_dim128/e3e815430c8593a9.json")
task = kb.Task(kb.schema_text(T, workloads=[{"n_q": 3072, "n_kv": 66048, "n_offsets": 2}]))
k = kb.load_impl(T) if src == "delivered" else kb.load_dir(src)
acc = kb.accuracy(task, k.run, task.cases[0])
isa = open(os.path.join(out, "launch_flash_attn_dualwave_swp", "22_final_isa.s")).read()
ll = open(os.path.join(out, "launch_flash_attn_dualwave_swp", "21_llvm_ir.ll")).read()
body = [l for l in isa.splitlines() if re.match(r"\s+[sv]_\w+", l)]
print("ISA_JSON " + json.dumps({
    "v_cvt_pk_bf16_f32": sum("v_cvt_pk_bf16_f32" in l for l in body),
    "asm_blocks": isa.count(";;#ASMSTART"),
    "s_nop": sum(re.match(r"\s+s_nop\b", l) is not None for l in body),
    "instructions": len(body),
    "llvm_fptrunc": ll.count("fptrunc"),
    "llvm_asm_cvt_pk": ll.count('asm "v_cvt_pk_bf16_f32') + ll.count('asm sideeffect "v_cvt_pk_bf16_f32'),
    "vgpr_count": int(re.findall(r"\.vgpr_count:\s+(\d+)", isa)[0]),
    "output_snr_db": acc["output"]["snr_db"]}))
