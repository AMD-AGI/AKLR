"""Writes the aux-only variants this order's checks load: each folder is a delivered kernel's source with the
cache-policy bits of ONE store class (the C store, or the split-K plane store) set to one value; nothing else
changes. Run once; the folders are kept beside the checks. aux: 0 default, 1 sc0, 2 nt, 16 sc1, 17 sc0|sc1,
18 sc1|nt."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
G = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
# tag -> (delivered json, [(old, new with {X}, count)], aux values)
SPECS = {
    "n1536k128": (G + "gemm_n1536_k128/d04dde8be68a2a26.json", [("_C_STORE_SC1 = 16", "_C_STORE_SC1 = {X}", 1)], (0, 2, 16)),
    "n3072k512": (G + "gemm_n3072_k512/fa4e12923a15c59a.json", [("_C_STORE_AUX = 2 ", "_C_STORE_AUX = {X} ", 1)], (0, 2, 16)),
    "n7168k512s": (G + "gemm_n7168_k512/862651698bc1ad5b.json", [("_C_AUX = 16 ", "_C_AUX = {X} ", 1)], (0, 2, 16)),
    "n28672k512s": (G + "gemm_n28672_k512/9849ffb29977d6f1.json",
                    [("_bstore(v8, c_rsrc, row * n + col, C_AUX)", "_bstore(v8, c_rsrc, row * n + col, {X})", 1)], (0, 2, 16)),
    "n7168k512l": (G + "gemm_n7168_k512/869d8015b4aaff53.json",
                   [("_AUX_NT = 2 ", "_AUX_NT = {X} ", 1), ("_AUX_SC1 = 16 ", "_AUX_SC1 = {X} ", 1)], (0, 2, 16)),
    "n6144k1536": (G + "gemm_n6144_k1536/d98f240e6ff6c6bb.json", [("_AUX_SC1 = 16 ", "_AUX_SC1 = {X} ", 1)], (0, 1, 2, 16)),
    "n28672k512p": (G + "gemm_n28672_k512/1bb4b87c023603b1.json",
                    [("C_AUX = 16 if not HAS_NEXT and TM == _TM else _C_STORE_AUX", "C_AUX = {X}", 1)], (0, 2, 16)),
    "n2048k2048": (G + "gemm_n2048_k2048/5a9a1fa180113692.json",
                   [("aux=ir.IntegerAttr.get(_T.i32, 0)", "aux=ir.IntegerAttr.get(_T.i32, {X})", 1)], (0, 1, 2, 16)),
    "n3584k512": (G + "gemm_n3584_k512/ecae7e3c4af063b2.json", [("CAUX=_SC1,", "CAUX={X},", 5)], (0, 2, 16)),
    "n256k6144": (G + "gemm_n256_k6144/e144986609f2bd34.json",
                  [("packed, rsrc_c, _irv(goff), _irv(fx.Int32(0)), aux=_aux(_SC1)", "packed, rsrc_c, _irv(goff), _irv(fx.Int32(0)), aux=_aux({X})", 1),
                   ("_irv(goff), _irv(fx.Int32(0)), aux=_aux(0))", "_irv(goff), _irv(fx.Int32(0)), aux=_aux({X}))", 1)], (0, 2, 16)),
    "n144k7168": (G + "gemm_n144_k7168/f8ab3dbed316f795.json", [("_PLANE_AUX = 17 ", "_PLANE_AUX = {X} ", 1)], (0, 16, 17, 18)),
}

ONLY = sys.argv[1:]
for tag, (path, reps, auxes) in SPECS.items():
    if ONLY and tag not in ONLY:
        continue
    sources = {s["path"]: s["content"] for s in json.load(open(path))["kernel"]["sources"]}
    for x in auxes:
        folder = os.path.join(HERE, f"{tag}_aux{x}")
        os.makedirs(folder, exist_ok=True)
        for name, text in sources.items():
            if name == "kernel.py":
                for old, new, count in reps:
                    assert text.count(old) == count, (tag, old, text.count(old))
                    text = text.replace(old, new.format(X=x))
            os.makedirs(os.path.dirname(os.path.join(folder, name)) or folder, exist_ok=True)
            with open(os.path.join(folder, name), "w") as f:
                f.write(f"# VARIANT of {path}: C-store / plane aux set to {x}, nothing else changed\n" if name.endswith(".py") else "")
                f.write(text)
        print(tag, x, folder)
