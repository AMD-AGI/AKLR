"""MFMAs whose registers a build lets something overwrite while they may still read them, from the ISA, no GPU.

  fuse_kernel mfma-hazard --schema FILE|DIR [--schema ...] [--arch gfx950] [--out DIR] [--hints] [--json FILE]
  fuse_kernel mfma-hazard --isa FILE|DIR [--isa ...] [--hints] [--json FILE]

Every v_mfma_* and v_smfmac_* of the ISA is read; the scaled ones (v_mfma_scale_*) and the others are counted apart,
with gfx950's passes from LLVM's scheduling model (PASSES). Three levels:

  FAIL  c-written      an instruction writes the MFMA's C (a smfmac's index) sooner than passes - 1 wait states
                       after it (2: 1, 4: 3, 8: 7, 16: 15), the writer's own issue counted: the one read-after-issue
                       rule LLVM's hazard recognizer keeps for gfx940 / gfx950 (checkMAIVALUHazards), for VALU, DS
                       and VMEM writers alike; A, B and the scales it treats as read at issue. Over K3.1's 2,474
                       distinct ISAs (1,973 from schemas validated on a card), aiter's served FP4 MoE and
                       MiniMax-M3.1's table: one, on a branch path of an FP8 x FP4 MoE (5 wait states where 7).
  WARN  c-shifted-in   (empirical, one case) an unscaled MFMA's result starts inside its C, and a VALU wrote that C
                       within its 4 x passes wait states before it from another of its result registers (an online
                       softmax's rescale shifting the accumulator down: `v_pk_mul_f32 v[2:3], v[4:5], ...` before
                       `v_mfma ... v[2:5], ..., v[0:3]`). The only evidence: MiniMax-M3.1's attention back half's v3
                       at 8 rows had it in each of its four builds wrong on a card, none of its three right ones.
  WARN  scale-written  (empirical, refuted as a cause) a VALU writes a scaled MFMA's scale within SCALE_WAIT (4) wait
                       states after it. Kimi-K3.1's layer_post, validated on a card, overwrites a scale 1-2 wait
                       states after its MFMA with an address (`v_mad_u64_u32 v[2:3], ...`): the hardware reads the
                       scales at issue. Kept as a warning to compare two builds, no more.
  hint                 (--hints) a result on the MFMA's A, B, scale or partly on C, and any write to a source within
                       the whole time it holds the pipe (4 x passes wait states): what LLVM schedules every day
                       (375 of aiter's 408 scaled MFMAs, most of every kernel's).

Only a FAIL fails the check. An instruction counts one wait state, `s_nop N` N+1; an MFMA that reads this one's
result waits for it and ends the window. The path follows branches (a loop's back edge back to its top).

--schema: each FlyDSL or Triton schema's kernel run at each of its workloads on the CPU (inputs drawn on the CPU,
the dispatch validate takes, torch.cuda's and HIP's device queries answered as the card of --arch would, FlyDSL
compiling with COMPILE_ONLY (FlyDSL 0.5.3's name for it) and Triton with every launch made a warm-up, nothing
launched), its ISA dumped under --out and scanned. Run it from the checkout the schemas belong to (the contract is
read from it), with FlyDSL, Triton and torch importable; where the image has no aiter, a stand-in for the modules
the kernel's host code imports goes on PYTHONPATH (compile-check's way). A schema in another language is named and
left out: give its ISA with --isa (hipcc writes a kernel's .s with --save-temps).

--isa: assembly text (.s, .amdgcn; a kernel per non-local label) or a code object (an ELF: .hsaco, .co, .o),
disassembled with llvm-objdump for --arch.

Each kernel prints its scaled MFMAs and its other MFMAs, the ones failed, warned and hinted at of each, and every
failure's and warning's line and instruction (the hints, with --hints, cut at 12 a kernel). Exit 1 on a FAIL, 2 when
a schema or an ISA cannot be read or compiled, 0 otherwise. --json writes what a gate reads (summary(): the rules
failed or warned at and the hints, by kind, the findings' lines, what could not be read, the exit code); run_scan() is
that run from another process (the forge's keep gate, pr-lint, pack-tree), on a tree's schemas with no device visible.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

MFMA = re.compile(r"^(v_mfma|v_smfmac)\w*")
# An MFMA's passes on gfx950, as LLVM's scheduling model for it (SISchedule.td, SIDPGFX950FullSpeedModel) classes
# the opcodes, first match taken; the f8f6f4 forms (scaled or not) take the longer count when either operand is FP8
# or BF8 (cbsz / blgp 0 or 1, the default), the shorter for FP6 / FP4 on both sides. A form not listed: 16.
# A scaled MFMA's scale register written by a VALU sooner than this many wait states after it: a warning only. The
# attention back half's first build (wrong on a card) did at 1-3, aiter's served FP4 MoE never sooner than 5, but
# Kimi-K3.1's layer_post, right on a card, writes over a scale 1-2 after: the scales are read at issue.
SCALE_WAIT = 4
LEVELS = (("FAIL", "failed"), ("WARN", "warned"), ("hint", "hinted"))
# The rules a gate holds a kernel on (MODES' gate): LLVM's own (GCNHazardRecognizer's checkMAIVALUHazards). The
# empirical two are warnings: scale-written fell to Kimi-K3.1's layer_post at 5 and 10 rows (15 files whose scales
# are rewritten 1-2 wait states after the MFMA issues, right on validate at 25 / 45 dB), c-shifted-in has one op's
# builds behind it.
HOLDING = ("c-written",)
# a gate's modes: gate (the default) holds on HOLDING alone, a known exception (EXCEPTIONS) let through and said; log
# says and records everything and holds nothing. Over 1,973 ISAs right on a card c-written read no false positive
# and one true one (EXCEPTIONS' first), which validate's 20 dB bound passed at 35-38 dB
MODES = ("log", "gate")
DEFAULT_MODE = "gate"
# the known exceptions: a finding a gate lets through and says, each with why and what to do before it is served; an
# entry matches a finding of its rule in a kernel whose name starts with its kernel, read from a schema of its
# scenario (the scenario's folder names the scan's output, which a finding's source is under)
EXCEPTIONS = Path(__file__).resolve().with_name("mfma_hazard_exceptions.json")
PASSES = [
    (r"^v_mfma(_scale)?_.32_16x16x128_f8f6f4", (8, 4)),
    (r"^v_mfma(_scale)?_.32_32x32x64_f8f6f4", (16, 8)),
    (r"^v_mfma_.64_4x4x", 4),
    (r"^v_mfma_.64_16x16x", 16),
    (r"^v_mfma_.32_4x4x", 2),
    (r"^v_mfma_.32_16x16x(8_?x|16|32|64)", 4),
    (r"^v_mfma_.32_16x16x[14](_\d+b)?_?[fbi]", 8),
    (r"^v_mfma_.32_32x32x(4_?xf|8|16|32_)", 8),
    (r"^v_mfma_.32_32x32x[124](_\d+b)?_?[fbi]", 16),
    (r"^v_smfmac_.32_16x16x", 4),
    (r"^v_smfmac_.32_32x32x", 8),
]


def passes(text: str) -> int:
    """The passes of the MFMA `text` (an instruction with its modifiers)."""
    mnemonic = text.split(None, 1)[0]
    for pattern, count in PASSES:
        if re.match(pattern, mnemonic):
            if isinstance(count, tuple):
                fmt = dict(re.findall(r"(cbsz|blgp):(\d+)", text))  # 0 FP8, 1 BF8, 2-3 FP6 / BF6, 4 FP4
                fp8 = int(fmt.get("cbsz", 0)) < 2 or int(fmt.get("blgp", 0)) < 2
                return count[0] if fp8 else count[1]
            return count
    return 16


REG = re.compile(r"^([vas])\[(\d+):(\d+)\]$|^([vas])(\d+)$")
LOCAL_LABEL = re.compile(r"^(\.L[\w.$]+|BB[\w.$]+):")
KERNEL_LABEL = re.compile(r"^([A-Za-z_][\w.$]*):")
OBJDUMP_FUNC = re.compile(r"^[0-9a-fA-F]+ <([^>]+)>:")
OBJDUMP_ADDR = re.compile(r"//\s*([0-9A-Fa-f]+):")
OBJDUMP_TARGET = re.compile(r"<([^>+]+)\+0x([0-9a-fA-F]+)>")
BRANCH = re.compile(r"^s_(c?branch\S*)\s+(\S+)")
NO_VGPR_RESULT = ("s_", "v_cmp_", "v_readlane", "v_readfirstlane", "exp", "v_mfma", "v_smfmac")
MEMORY = ("buffer_", "global_", "flat_", "scratch_", "ds_")
STORE = re.compile(r"(store|write)")


def registers(operand: str) -> frozenset:
    """The (file, number) pairs of a register operand: v5, v[4:11], a[0:3]; nothing for an SGPR, a constant."""
    m = REG.match(operand.strip())
    if not m:
        return frozenset()
    if m[1]:
        file, lo, hi = m[1], int(m[2]), int(m[3])
    else:
        file, lo, hi = m[4], int(m[5]), int(m[5])
    if file == "s":  # an SGPR is read at issue, never in passes
        return frozenset()
    return frozenset((file, i) for i in range(lo, hi + 1))


def operands(text: str) -> list[str]:
    """An instruction's operands, its modifiers (op_sel_hi:[..], cbsz:..) left out."""
    parts = text.split(None, 1)
    if len(parts) < 2:
        return []
    out, depth, cur = [], 0, ""
    for ch in parts[1]:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    # the last operand carries the modifiers after a space: "v3 op_sel_hi:[0,0,0]"
    out[-1] = out[-1].split(" ")[0]
    return out


def written(text: str) -> frozenset:
    """The VGPRs / AGPRs an instruction (not an MFMA) writes: its first operand, where it has a vector result."""
    mnemonic = text.split(None, 1)[0]
    if mnemonic.startswith(NO_VGPR_RESULT):
        return frozenset()
    if mnemonic.startswith(MEMORY):
        if "_lds" in mnemonic or re.search(r"\slds(\s|$)", text):
            return frozenset()  # loads into LDS: the first operand is an address
        if mnemonic.startswith("ds_"):
            if not re.search(r"read|load|permute|swizzle|rtn|append|consume", mnemonic):
                return frozenset()
        elif "atomic" in mnemonic:
            if not re.search(r"\b(glc|sc0)\b", text):
                return frozenset()  # an atomic without return writes no register
        elif STORE.search(mnemonic):
            return frozenset()
    ops = operands(text)
    if mnemonic.startswith("v_swap") and len(ops) > 1:
        return registers(ops[0]) | registers(ops[1])
    return registers(ops[0]) if ops else frozenset()


def wait_states(text: str) -> int:
    m = re.match(r"^s_nop\s+(\d+)", text)
    return int(m[1]) + 1 if m else 1


@dataclass
class Hit:
    line: int  # 1-based, in the kernel's file
    kind: (
        str  # c-written | scale-written | c-shifted-in (failures); result-on-source | source-written (hints)
    )
    mfma: str
    detail: str
    by: str = ""  # a write's: "VALU" or "a load" (a load's data lands later than a VALU's result)
    scaled: bool = True  # a v_mfma_scale_*, else another MFMA
    level: str = "FAIL"  # FAIL (fails the check), WARN (printed, does not fail) or hint (--hints)


@dataclass
class Kernel:
    name: str
    source: str
    scaled: int = 0  # v_mfma_scale_* instructions
    other: int = 0  # the other v_mfma_* and v_smfmac_*
    hits: list = field(default_factory=list)

    def hit(self, scaled: bool, level: str = "FAIL") -> int:
        """MFMAs with a finding of `level`, of the scaled ones or of the others."""
        return len({h.line for h in self.hits if h.scaled == scaled and h.level == level})


@dataclass
class Inst:
    text: str
    line: int


def _strip(raw: str) -> str:
    return raw.split(";", 1)[0].split("//", 1)[0].strip()


def kernels_of_text(text: str) -> list[tuple[str, list[Inst], dict]]:
    """(kernel name, instructions, label -> index) of assembly text: llvm's .s / Triton's .amdgcn (a kernel per
    non-local label, the metadata left out), or llvm-objdump's disassembly (a function per `ADDR <name>:` line, a
    branch's target its `<name+0xOFF>`, as an address)."""
    out: list[tuple[str, list[Inst], dict]] = []
    name, insts, labels, start = None, [], {}, 0
    objdump = bool(re.search(r"^[0-9a-fA-F]+ <[^>]+>:", text, re.M))
    metadata = False

    def close():
        if name is not None and any(i.text.startswith(("s_", "v_")) for i in insts):
            out.append((name, insts, labels))

    for number, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if objdump:
            m = OBJDUMP_FUNC.match(stripped)
            if m:
                close()
                name, insts, labels = m[1], [], {}
                start = int(stripped.split()[0], 16)
                continue
            body = _strip(raw)
            if name is None or not body or not re.match(r"^[a-z_]", body):
                continue
            address = OBJDUMP_ADDR.search(raw)
            if address:
                labels[f"@{int(address[1], 16)}"] = len(insts)
            target = OBJDUMP_TARGET.search(raw)
            if target and BRANCH.match(body):
                body = f"{body.split()[0]} @{start + int(target[2], 16)}"
            insts.append(Inst(body, number))
            continue
        if stripped.startswith(".amdgpu_metadata"):
            metadata = True
        if metadata:
            metadata = not stripped.startswith(".end_amdgpu_metadata")
            continue
        if not stripped or stripped.startswith((";", "//")):
            continue
        local = LOCAL_LABEL.match(stripped)
        if local:
            labels[local[1]] = len(insts)
            continue
        if stripped.startswith("."):
            continue
        m = KERNEL_LABEL.match(stripped)
        if m and not stripped.startswith(("s_", "v_")):
            close()
            name, insts, labels = m[1], [], {}
            continue
        body = _strip(raw)
        if body and name is not None:
            insts.append(Inst(body, number))
    close()
    return out


def _successors(insts: list[Inst], labels: dict, i: int) -> list[int]:
    text = insts[i].text
    if text.startswith(("s_endpgm", "s_setpc", "s_trap")):
        return []
    m = BRANCH.match(text)
    if not m:
        return [i + 1] if i + 1 < len(insts) else []
    target = labels.get(m[2])
    nxt = [] if m[1] == "branch" else ([i + 1] if i + 1 < len(insts) else [])
    return nxt + ([target] if target is not None and target < len(insts) else [])


def sources_of(mnemonic: str, ops: list[str]) -> tuple[frozenset, dict] | None:
    """(result, {name: registers}) an MFMA reads, by its form: v_mfma_scale_* dst, A, B, C, scale A, scale B;
    v_smfmac_* dst, A, B, index (it accumulates on dst, its C); any other v_mfma_* dst, A, B, C."""
    regs = [registers(o) for o in ops]
    if mnemonic.startswith("v_mfma_scale"):
        names = ("A", "B", "C", "scale A", "scale B")
    elif mnemonic.startswith("v_smfmac"):
        names = ("A", "B", "index")
    else:
        names = ("A", "B", "C")
    if len(regs) < len(names) + 1:
        return None
    sources = dict(zip(names, regs[1:]))
    if mnemonic.startswith("v_smfmac"):
        sources["C"] = regs[0]
    return regs[0], sources


def shifted_into_c(insts: list[Inst], i: int, dst: frozenset, c: frozenset, window: int) -> str:
    """An empirical rule, no hardware timing behind it: an unscaled MFMA whose result sits partly on its C, where a
    VALU wrote C within `window` wait states before it from another of the MFMA's result registers (an accumulator
    shifted down into C, as a rescale `v_pk_mul_f32 v[0:1], v[2:3], ...` before `v_mfma ... v[2:5], ..., v[0:3]`).
    MiniMax-M3.1's attention back half had one at 8 rows in each of its four builds wrong on a card and none in its
    three right ones; the 12,642 unscaled MFMAs of the release's other kernels have none. What it says, or ""."""
    spent, j = 0, i - 1
    while j >= 0 and spent < window:
        text = insts[j].text
        if text.startswith(("s_branch", "s_endpgm", "s_setpc")):
            break  # the block before does not fall through into this one
        if not MFMA.match(text) and not text.startswith(MEMORY):
            moved = frozenset().union(*(registers(o) for o in operands(text)[1:])) & dst
            if written(text) & c and moved - written(text):
                return (
                    f"its result sits partly on C, and C was written {spent + 1} wait states before it from its "
                    f"result registers at line {insts[j].line}: {text[:60]} (an empirical rule)"
                )
        spent += wait_states(text)
        j -= 1
    return ""


def scan_kernel(name: str, insts: list[Inst], labels: dict, source: str) -> Kernel:
    kernel = Kernel(name, source)
    for i, inst in enumerate(insts):
        if not MFMA.match(inst.text):
            continue
        mnemonic = inst.text.split(None, 1)[0]
        scaled = mnemonic.startswith("v_mfma_scale")
        if scaled:
            kernel.scaled += 1
        else:
            kernel.other += 1
        found = sources_of(mnemonic, operands(inst.text))
        if found is None:
            continue
        dst, sources = found
        short = re.split(r" (?:op_sel|cbsz|abid|blgp)", inst.text)[0]
        count = passes(inst.text)

        def add(kind, detail, level, by="", line=inst.line, mfma=short, scaled=scaled):
            kernel.hits.append(Hit(line, kind, mfma, detail, by, scaled, level))

        c = sources.get("C", frozenset())
        on = [n for n, regs in sources.items() if n != "C" and dst & regs]
        if on:
            add("result-on-source", f"its result is on its {', '.join(on)}", "hint")
        if c and dst & c and dst != c:
            add("result-on-source", "its result is partly on C", "hint")
            if not scaled:
                shifted = shifted_into_c(insts, i, dst, c, 4 * count)
                if shifted:
                    add("c-shifted-in", shifted, "WARN")
        # the path from the MFMA on, every branch taken and not, for as long as it holds the pipe
        window, read = 4 * count, frozenset().union(*sources.values())
        seen: dict[int, int] = {}
        stack = [(j, 0) for j in _successors(insts, labels, i)]
        failed = warned = hinted = False
        while stack and not (failed and warned and hinted):
            j, spent = stack.pop()
            if spent >= window or seen.get(j, -1) >= window - spent:
                continue
            seen[j] = window - spent
            text = insts[j].text
            if MFMA.match(text):
                if any(dst & registers(o) for o in operands(text)[1:]):
                    continue  # it waits for this one's result: the sources were read long before
            else:
                hit = written(text) & read
                which = [n for n, regs in sources.items() if regs & hit]
                by = "a load" if text.startswith(MEMORY) else "VALU"
                # LLVM's count: the writer's own issue counts, `spent` the wait states between
                where = f"{spent + 1} wait states after it at line {insts[j].line}: {text[:70]}"
                if hit & (c | sources.get("index", frozenset())) and spent + 1 < count - 1:
                    if not failed:
                        add("c-written", f"its C written {where} (LLVM's rule: {count - 1})", "FAIL", by)
                    failed = True
                elif scaled and by == "VALU" and spent < SCALE_WAIT and any("scale" in n for n in which):
                    if not warned:
                        add(
                            "scale-written",
                            f"its {', '.join(which)} written {where} (an empirical rule)",
                            "WARN",
                            by,
                        )
                    warned = True
                elif hit:
                    if not hinted:
                        add(
                            "source-written",
                            f"its {', '.join(which)} written {where} (window {window})",
                            "hint",
                            by,
                        )
                    hinted = True
            stack += [(k, spent + wait_states(text)) for k in _successors(insts, labels, j)]
    return kernel


def scan_text(text: str, source: str) -> list[Kernel]:
    return [scan_kernel(n, insts, labels, source) for n, insts, labels in kernels_of_text(text)]


def objdump_tool() -> str | None:
    found = shutil.which("llvm-objdump")
    if found:
        return found
    roots = [Path(os.environ.get("ROCM_PATH", "/opt/rocm")), *Path("/opt").glob("rocm*")]
    try:
        import _rocm_sdk_devel  # the ROCm wheels' toolchain

        roots.append(Path(_rocm_sdk_devel.__file__).parent)
    except ImportError:
        pass
    found = [r / "llvm" / "bin" / "llvm-objdump" for r in roots]
    return next((str(f) for f in found if f.exists()), None)


def scan_file(path: Path, arch: str = "gfx950") -> list[Kernel]:
    """A .s / .amdgcn file's kernels, or a code object's (ELF) through llvm-objdump."""
    data = path.read_bytes()
    if data[:4] == b"\x7fELF":
        tool = objdump_tool()
        if not tool:
            raise RuntimeError(f"{path}: a code object, and no llvm-objdump to disassemble it")
        text = subprocess.run(
            [tool, "-d", f"--mcpu={arch}", str(path)], check=True, capture_output=True, text=True
        ).stdout
    else:
        text = data.decode(errors="replace")
    return scan_text(text, str(path))


ISA_SUFFIXES = (".s", ".amdgcn", ".asm", ".hsaco", ".co", ".o")


def isa_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    found = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in ISA_SUFFIXES)
    finals = [p for p in found if p.name.endswith("final_isa.s")]
    text = [p for p in found if p.suffix in (".s", ".amdgcn", ".asm")]
    # FlyDSL's dump: only the final ISA, not the IR stages; Triton's cache: the .amdgcn, not its .hsaco again
    return finals or text or found


# --- a schema's kernel compiled with no GPU


# the device a kernel's host code asks about when it picks a plan: gfx950 is MI355X (256 CUs on 8 XCDs)
DEVICE = {"gfx950": {"name": "AMD Instinct MI355X", "cus": 256, "xcds": 8}}
HIP_ATTRIBUTES = {10018: "xcds"}  # hipDeviceAttributeNumberOfXccs


class _Stream:
    cuda_stream = 0
    stream_id = 0
    device = None

    def synchronize(self):
        return None

    def wait_stream(self, other):
        return None

    def record_event(self, event=None):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _HipAttribute:
    """hipDeviceGetAttribute's stand-in: the device's value through the pointer, else HIP's error."""

    argtypes = restype = None

    def __init__(self, device: dict):
        self.device = device

    def __call__(self, pointer, attribute, index=0):
        key = HIP_ATTRIBUTES.get(int(getattr(attribute, "value", attribute)))
        if key is None:
            return 1
        pointer._obj.value = self.device[key]
        return 0


_CARD: list = []  # card(): torch.cuda.is_available() as this process first read it


def card() -> bool:
    """Whether a card is visible, read once, before no_device's answers: with PYTORCH_NVML_BASED_CUDA_CHECK=1 (vLLM's
    image sets it) torch.cuda.is_available() asks device_count(), which no_device answers 1 for, and every schema
    after the first was drawn on a card there is none of (hipErrorNoDevice; mxfp8_linear's 384-row forge, 12-15)."""
    if not _CARD:
        import torch

        _CARD.append(torch.cuda.is_available())
    return _CARD[0]


def no_device(arch: str) -> None:
    """torch.cuda's and HIP's answers on a machine with no GPU, as the card of `arch` gives them: its properties, a
    stream of 0 (nothing is launched), its XCD count. Only for a compile with nothing launched."""
    import ctypes
    import types

    import torch

    if card():
        return
    device = DEVICE[arch]  # a card of another arch is not stood in for as gfx950's
    props = types.SimpleNamespace(
        name=device["name"],
        gcnArchName=f"{arch}:sramecc+:xnack-",
        multi_processor_count=device["cus"],
        warp_size=64,
        total_memory=288 << 30,
        L2_cache_size=4 << 20,
        major=9,
        minor=5,
    )
    torch.cuda.get_device_properties = lambda device=None: props
    torch.cuda.get_device_name = lambda device=None: props.name
    torch.cuda.current_device = lambda: 0
    torch.cuda.device_count = lambda: 1
    torch.cuda.device = lambda device=None: _Stream()
    torch.cuda.current_stream = lambda device=None: _Stream()
    torch.cuda.default_stream = lambda device=None: _Stream()
    torch.cuda.Stream = lambda *a, **k: _Stream()
    torch.cuda.stream = lambda s=None: _Stream()
    torch.cuda.synchronize = lambda device=None: None
    torch.cuda.is_current_stream_capturing = lambda: False
    torch._C._cuda_getCurrentRawStream = lambda index=None: 0
    real = ctypes.CDLL

    class _CDLL:
        def __init__(self, name, *a, **k):
            self._hip = "amdhip64" in str(name)
            self._lib = None if self._hip else real(name, *a, **k)

        def __getattr__(self, attr):
            if self._hip:
                if attr == "hipDeviceGetAttribute":
                    return _HipAttribute(device)
                raise AttributeError(attr)
            return getattr(self._lib, attr)

    ctypes.CDLL = _CDLL


def triton_no_device(arch: str, out: Path) -> None:
    """Triton with no GPU: the target is `arch`'s, every launch only compiles (an autotuner's configs each compiled,
    none timed), and each kernel's .amdgcn lands in its cache under `out`."""
    os.environ.update(TRITON_CACHE_DIR=str(out), TRITON_ALWAYS_COMPILE="1")
    from triton.backends.compiler import GPUTarget
    from triton.runtime import autotuner, driver
    from triton.runtime.jit import JITFunction

    target = GPUTarget("hip", arch, 64)

    class _Driver:  # what a launch asks of the driver before it compiles
        def get_current_target(self):
            return target

        def get_current_device(self):
            return 0

        def get_current_stream(self, device=None):
            return 0

        def get_active_torch_device(self):
            import torch

            return torch.device("cpu")

        def is_active(self):
            return True

    driver.set_active(_Driver())
    if not getattr(JITFunction.run, "_compile_only", False):
        real_run = JITFunction.run

        def run(self, *args, grid, warmup, **kwargs):
            return real_run(self, *args, grid=grid, warmup=True, **kwargs)

        run._compile_only = True
        JITFunction.run = run

        def bench_once(kernel_call, quantiles=None):
            kernel_call()
            return [0.0, 0.0, 0.0]

        autotuner.Autotuner.do_bench = property(lambda self: bench_once)


def load_schemas(paths: list[Path]):
    from aklr.core.contract.registry import ContractRegistry

    registry = ContractRegistry.default()
    files = []
    for path in paths:
        files += sorted(path.rglob("*.json")) if path.is_dir() else [path]
    schemas = []
    for file in files:
        schemas.append((file, registry.parse_schema(file.read_bytes(), str(file))))
    return schemas


COMPILED_ON: set = set()  # where this process's --schema compiles ran: "cuda" (a card) or "cpu"


def schema_ranks(schema) -> int:
    """The ranks `schema`'s op runs on at its first workload (its contract's ranks attr; 1 where it has none). A
    multi-rank op's build joins a process group, which a scan's single process has not: it is said, not scanned."""
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    return ContractWorkload.of(schema, schema.workloads[0].axes).ranks


def compile_schema(schema, arch: str, out: Path) -> list[Path]:
    """`schema`'s kernel run at each workload, FlyDSL or Triton compiling for `arch`: on the card where one is
    visible (a host code that asks for a device's tensors, as an op on serving's MoE inputs, builds only there; a
    Triton launch runs), else on the CPU with every device query answered and nothing launched; the ISA files it
    wrote under `out` (FlyDSL's a workload's directory each: a dump is named by its kernel, and two specializations of
    one name would share it). Raises what the build or the trace raises."""
    import torch

    from aklr.core.validation.validators.bench._measure._built_kernel import BuiltKernel
    from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if card() else "cpu"
    COMPILED_ON.add(device)
    if schema.kernel.language == "triton" and device == "cpu":
        triton_no_device(arch, out)
    elif schema.kernel.language == "triton":  # the card's own compile, its .amdgcn in the cache under out
        os.environ.update(TRITON_CACHE_DIR=str(out), TRITON_ALWAYS_COMPILE="1")
    os.environ.update(
        FLYDSL_GPU_ARCH=arch,
        COMPILE_ONLY="1",
        FLYDSL_COMPILE_ONLY="1",
        FLYDSL_DUMP_IR="1",
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
    )
    no_device(arch)
    # the path validate takes: the builder's kernel behind the op's dispatch key, its outputs allocated by it
    built = BuiltKernel.build(schema, device)
    for k, workload in enumerate(schema.workloads):
        os.environ["FLYDSL_DUMP_DIR"] = str(out / f"w{k}")
        with torch.no_grad():
            inputs = ContractWorkload.of(schema, workload.axes, None).draw(f"mfma-hazard {k}", device, 0)
            built.bind(inputs, workload.axes)()
    return isa_files(out)


def render(kernel: Kernel, hints: bool = False, limit: int = 12) -> str:
    """The kernel's line, every failure and warning, and with `hints` its first `limit` hints."""

    def part(scaled):
        n = kernel.scaled if scaled else kernel.other
        counts = ", ".join(f"{kernel.hit(scaled, level)} {word}" for level, word in LEVELS)
        return f"{n} {'scaled' if scaled else 'other'} MFMAs: {counts}"

    head = f"{kernel.name}: {part(True)}; {part(False)}"
    if not kernel.scaled and not kernel.other:
        head += " (no MFMA)"
    lines = [head + f"  ({kernel.source})"]
    shown = [h for h in kernel.hits if h.level != "hint"]
    hinted = [h for h in kernel.hits if h.level == "hint"] if hints else []
    for h in shown + hinted[:limit]:
        lines.append(f"  line {h.line} {h.level} {h.kind}: {h.mfma}\n      {h.detail}")
    if len(hinted) > limit:
        lines.append(f"  ... {len(hinted) - limit} more hints")
    return "\n".join(lines)


def exceptions() -> list[dict]:
    """The known exceptions (EXCEPTIONS); none where the file is not beside this one."""
    return json.loads(EXCEPTIONS.read_text()) if EXCEPTIONS.is_file() else []


def exception_for(kernel: str, source: str, rule: str, known: list[dict]) -> dict | None:
    """The known exception a finding of `rule` in `kernel` (read from `source`) matches, if one does."""
    for entry in known:
        if entry["rule"] == rule and kernel.startswith(entry["kernel"]) and entry["scenario"] in source:
            return entry
    return None


def summary(kernels: list[Kernel], problems: list[str], rc: int) -> dict:
    """What --json writes: the MFMAs failed, warned and hinted at, in all and by rule or kind (an MFMA a line; "rules"
    the FAIL and WARN rules, "hints" the hints'), the first findings that are no hint (kernel, line, rule, level,
    instruction), the schemas or ISA that could not be read, the exit code."""

    def by_kind(levels: tuple) -> dict:
        lines: dict = {}
        for k in kernels:
            for h in k.hits:
                if h.level in levels:
                    lines.setdefault(h.kind, set()).add((k.source, k.name, h.line))
        return {kind: len(found) for kind, found in sorted(lines.items())}

    def mfmas(level: str) -> int:
        return sum(k.hit(True, level) + k.hit(False, level) for k in kernels)

    known = exceptions()
    findings, excepted, matched = [], {}, []
    for k in kernels:
        for h in k.hits:
            if h.level == "hint":
                continue
            entry = exception_for(k.name, k.source, h.kind, known)
            finding = {"kernel": k.name, "source": k.source, "line": h.line, "rule": h.kind, "level": h.level}
            finding["mfma"] = h.mfma
            if entry:
                finding["exception"] = f"{entry['scenario']} {entry['kernel']}"
                excepted.setdefault(h.kind, set()).add((k.source, k.name, h.line))
                matched += [] if entry in matched else [entry]
            findings.append(finding)
    failures = sorted(findings, key=lambda f: f["level"] != "FAIL")  # the failures first, then the warnings
    return {
        "rc": rc,
        "kernels": len(kernels),
        "mfmas": sum(k.scaled + k.other for k in kernels),
        "failed": mfmas("FAIL"),
        "warned": mfmas("WARN"),
        "hinted": mfmas("hint"),
        "rules": by_kind(("FAIL", "WARN")),
        "hints": by_kind(("hint",)),
        "failures": failures[:50],
        "excepted": {kind: len(found) for kind, found in sorted(excepted.items())},
        "compiled_on": sorted(COMPILED_ON),
        "exceptions": matched,
        "problems": problems,
    }


def describe(result: dict) -> str:
    """One line of a summary(): what failed by rule, what was hinted at by kind, what was not read."""

    def kinds(counts: dict) -> str:
        return ", ".join(f"{kind} {n}" for kind, n in counts.items())

    rules = result.get("rules", {})
    text = f"{result.get('kernels', 0)} kernels, {result.get('mfmas', 0)} MFMAs: {result.get('failed', 0)} failed"
    failed = {kind: n for kind, n in rules.items() if kind in HOLDING}
    if failed:
        text += f" ({kinds(failed)})"
    warned = {kind: n for kind, n in rules.items() if kind not in HOLDING}
    text += f", {result.get('warned', sum(warned.values()))} warned"
    if warned:
        text += f" ({kinds(warned)})"
    text += f", {result.get('hinted', 0)} hinted"
    if result.get("hints"):
        text += f" ({kinds(result['hints'])})"
    if result.get("problems"):
        text += f"; not read: {' | '.join(result['problems'][:3])}"
    return text


SCANNABLE = re.compile(r"^aklr/.+/impls/(flydsl|triton)/.+\.json$")  # a schema file --schema compiles


def scannable(files: list[str]) -> list[str]:
    """The FlyDSL and Triton schema files among `files` (repository paths)."""
    return [f for f in files if SCANNABLE.match(f)]


def _rule_lines(result: dict, holding: bool, shown: int, excepted: bool = False) -> list[str]:
    """A rule a line (HOLDING's or the others', its MFMAs with no known exception, or with one), then the first
    findings' lines."""
    known = result.get("excepted", {})
    rules = {
        r: (known.get(r, 0) if excepted else n - known.get(r, 0))
        for r, n in result.get("rules", {}).items()
        if (r in HOLDING) == holding
    }
    rules = {r: n for r, n in rules.items() if n}
    word = "KNOWN" if excepted else "FAIL" if holding else "WARN"
    lines = [f"{word} {rule}: {n} MFMAs" for rule, n in rules.items()]
    found = [
        f for f in result.get("failures", []) if f["rule"] in rules and bool(f.get("exception")) == excepted
    ]
    return lines + [
        f"{f['source']} {f['kernel']} line {f['line']} {f['rule']}: {f['mfma']}" for f in found[:shown]
    ]


def held(result: dict, shown: int = 10) -> list[str]:
    """What a gate holds a summary()'s kernels on, a line each: each HOLDING rule failed with no known exception, its
    count and its first failures' lines. Empty: none (known exceptions, warnings and hints never hold; what could not
    be read is unread()'s)."""
    return _rule_lines(result, True, shown)


def known(result: dict, shown: int = 10) -> list[str]:
    """The HOLDING failures a known exception lets through, a line each, then each exception's why and what to do
    before it is served."""
    lines = _rule_lines(result, True, shown, excepted=True)
    for entry in result.get("exceptions", []):
        lines += [f"known exception {entry['scenario']} {entry['kernel']}: {entry['why']} {entry['before']}"]
    return lines


def warned(result: dict, shown: int = 10) -> list[str]:
    """The empirical rules a summary()'s kernels fail, said and recorded, never held: each with its count and its
    first failures' lines."""
    return _rule_lines(result, False, shown)


def unread(result: dict) -> list[str]:
    """The schemas or ISA a summary() could not read, and why, a line each (the compile's error; its trace is in the
    scan's log). A gate run where the image is not the card's (a stand-in for a library) says them and holds
    nothing on them; one where it is (the forge's container) holds them."""
    return [f"not read: {p.removesuffix(' (the trace above)')}" for p in result.get("problems", [])]


def gate_lines(result: dict, mode: str, allow: str = "") -> tuple[list[str], list[str]]:
    """A gate's reading of a summary() in `mode` (MODES): (the lines it holds on: held()'s in the gate mode with no
    `allow`, else none; the lines it says and holds nothing on: the known exceptions, a HOLDING failure in the log
    mode or let through by `allow`, the warnings, what could not be read)."""
    holding = held(result)
    excepted = known(result)
    said = [f"{line} (a known exception: not held)" for line in excepted[:1]] + excepted[1:]
    if holding and mode != "gate":
        said += [f"{line} (mode {mode}: said, not held)" for line in holding[:1]] + holding[1:]
        holding = []
    elif holding and allow:
        said += [f"{line} (allowed: {allow})" for line in holding[:1]] + holding[1:]
        holding = []
    said += [f"{line} (a warning: never held)" for line in warned(result)[:1]] + warned(result)[1:]
    said += [f"{line} (said, not held)" for line in unread(result)]
    return holding, said


def run_scan(
    tree: Path, schemas: list, out: Path, python: str = sys.executable, path: str = "", timeout: int = 3600
) -> dict:
    """This scan of `schemas` (paths in `tree`, the checkout they belong to) in a process of its own (a compile
    patches torch's device queries), `python` (one with FlyDSL, Triton and torch) with the tree then `path` on its
    PYTHONPATH and no device visible, as the scan was calibrated; its summary(), and a run that wrote none read as
    rc 2 with its output's end."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result = out / "result.json"
    result.unlink(missing_ok=True)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in (str(tree), path) if p),
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
    }
    command = [python, str(Path(__file__).resolve())]
    for schema in schemas:  # --schema takes one path a time
        command += ["--schema", str(schema)]
    command += ["--out", str(out / "isa"), "--json", str(result)]
    try:
        done = subprocess.run(command, cwd=tree, env=env, capture_output=True, text=True, timeout=timeout)
        rc, text = done.returncode, done.stdout + done.stderr
    except subprocess.TimeoutExpired:
        rc, text = 2, f"the scan took more than {timeout} s"
    (out / "scan.log").write_text(text)
    if result.is_file():
        return json.loads(result.read_text())
    tail = [line.strip() for line in text.splitlines() if line.strip()][-3:]
    return {
        "rc": 2,
        "kernels": 0,
        "mfmas": 0,
        "failed": 0,
        "hinted": 0,
        "rules": {},
        "hints": {},
        "failures": [],
        "problems": tail or [f"the scan wrote no result (rc {rc})"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fuse_kernel mfma-hazard", description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--schema", type=Path, action="append", default=[], help="a schema file or a directory of them"
    )
    ap.add_argument(
        "--isa", type=Path, action="append", default=[], help=".s / .amdgcn / code object, or a directory"
    )
    ap.add_argument(
        "--arch",
        default="gfx950",
        choices=sorted(DEVICE),
        help="the passes and the device are gfx950's (only)",
    )
    ap.add_argument("--hints", action="store_true", help="list the hints too, not only the failures")
    ap.add_argument(
        "--out", type=Path, default=Path("mfma_hazard"), help="where --schema's compiles dump their ISA"
    )
    ap.add_argument("--json", type=Path, help="the run's summary() here, what a gate reads")
    args = ap.parse_args(argv)
    if not args.schema and not args.isa:
        ap.error("give --schema or --isa")
    kernels: list[Kernel] = []
    problems: list[str] = []
    rc = _scan(args, kernels, problems)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary(kernels, problems, rc), indent=1) + "\n")
    return rc


def _scan(args, kernels: list, problems: list) -> int:
    """main's run: the kernels read into `kernels`, what could not be read into `problems`; the exit code."""

    def broke(line: str) -> None:
        print(line)
        problems.append(line)

    for path in args.isa:
        files = isa_files(path)
        if not files:
            broke(f"NO_ISA under {path}")
        for file in files:
            try:
                kernels += scan_file(file, args.arch)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as e:
                broke(f"UNREADABLE {file}: {e}")
    if args.schema:
        try:
            schemas = load_schemas(args.schema)
        except (OSError, ValueError, KeyError) as e:
            broke(f"UNREADABLE schema: {e}")
            return 2
        compiled = set()  # kernels compiled earlier in this run: compiled once a process
        for file, schema in schemas:
            language = schema.kernel.language if schema.kernel is not None else None
            if not schema.kernel or not schema.kernel.sources:
                print(f"{file}: no kernel sources (a definition): left out")
                continue
            if language not in ("flydsl", "triton"):
                print(f"{file}: {language}: left out (give its ISA with --isa)")
                continue
            ranks = schema_ranks(schema)
            if ranks > 1:  # its build joins a process group of that many devices: one process has none
                broke(f"MULTI_RANK {file}: a multi-rank op ({ranks} ranks), not scanned")
                continue
            out = args.out / f"{file.parent.name}_{file.stem[:8]}"
            try:
                isas = compile_schema(schema, args.arch, out.resolve())
            except Exception as e:  # noqa: BLE001 -- the compile's own error is the finding
                traceback.print_exc()
                broke(f"COMPILE_FAILED {file}: {type(e).__name__}: {str(e)[:200]} (the trace above)")
                continue
            if not isas and schema.kernel.content_hash in compiled:
                print(f"{file}: the same kernel as a schema above, compiled once: read there")
                continue
            if not isas:
                broke(f"COMPILE_FAILED {file}: no ISA under {out}")
                continue
            compiled.add(schema.kernel.content_hash)
            print(f"{file}: {len(schema.workloads)} workloads, {len(isas)} ISA files")
            for isa in isas:
                kernels += scan_file(isa, args.arch)
    for kernel in kernels:
        print(render(kernel, args.hints))
    failed = sum(k.hit(True) + k.hit(False) for k in kernels)
    print(
        f"{len(kernels)} kernels: "
        + "; ".join(
            f"{sum(k.scaled if scaled else k.other for k in kernels)} {'scaled' if scaled else 'other'} MFMAs: "
            + ", ".join(f"{sum(k.hit(scaled, level) for k in kernels)} {word}" for level, word in LEVELS)
            for scaled in (True, False)
        )
    )
    if problems:
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
