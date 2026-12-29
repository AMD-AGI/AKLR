# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Turn an AMD GPU code object (.co, .hsaco) into the assembly of an asm kernel.

An asm kernel's file holds assembly as text, not a code object. Use this for a kernel that exists only as
a code object, such as one aiter ships.

The assembly is written only if it assembles back into the same code object: the same instructions, the
same kernel descriptors and the same metadata, compared byte for byte, and kernels of the same names. An
instruction ROCm's assembler does not give the same bytes back for is written as its words, if
static_check allows that of it (ASM_WRITTEN_AS_WORDS). Anything else is refused, with the reason.

Not handled: data other than the kernels' descriptors, and a kernel whose entry is not at the start of
its function.

Usage: python3 scripts/code_object_to_asm.py <code object> <assembly.s>
"""

import hashlib
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from aklr.core.platform.versions import rocm_llvm_bin
from aklr.evaluation.tasks.static_check.kernel_asm import ASM_WRITTEN_AS_WORDS

# .amdhsa_code_object_version, by the ABI version in the code object's header
CODE_OBJECT_VERSIONS = {1: 3, 2: 4, 3: 5, 4: 6}
DESCRIPTOR_BYTES = 64
# a line of llvm-objdump's disassembly: the instruction, its address, its words
INSTRUCTION = re.compile(r"\t(?P<text>.*?)\s*//\s*(?P<address>[0-9A-F]+):(?P<words>(?: [0-9A-F]{8})+)\s*$")
LABEL = re.compile(r"<(.+)>:")
# The directives of a descriptor that are always written: the assembler's default for them is not 0, or
# depends on the target. The others are written where they are set: some targets refuse them.
ALWAYS_WRITTEN = (
    *("group_segment_fixed_size", "private_segment_fixed_size", "kernarg_size", "user_sgpr_count"),
    *("next_free_vgpr", "reserve_vcc", "accum_offset"),
    *("float_round_mode_32", "float_round_mode_16_64", "float_denorm_mode_32", "float_denorm_mode_16_64"),
    *("dx10_clamp", "ieee_mode"),
)
INDENT = "    "


def run_tool(tool: str, *arguments: str) -> str:
    """Run a tool of ROCm's LLVM.

    Args:
        tool: The tool's name, such as llvm-objdump.
        arguments: Its arguments.

    Returns:
        What it printed.

    Raises:
        ValueError: ROCm's LLVM is not found, or the tool failed: with what it wrote.
    """
    llvm = rocm_llvm_bin()
    if llvm is None:
        raise ValueError("ROCm's LLVM tools are not found")
    done = subprocess.run([str(llvm / tool), *arguments], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise ValueError(f"{tool}: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout


def section(code_object: Path, name: str) -> tuple[int, bytes]:
    """Read a section of a code object.

    Args:
        code_object: The code object's file.
        name: The section's name, such as .text.

    Returns:
        The section's address and its bytes.

    Raises:
        ValueError: The code object has no such section.
    """
    fields = rf"\s*\[\s*\d+\]\s+{re.escape(name)}\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)"
    for line in run_tool("llvm-readelf", "--sections", "--wide", str(code_object)).splitlines():
        found = re.match(fields, line)
        if found:
            address, offset, size = (int(value, 16) for value in found.groups())
            return address, code_object.read_bytes()[offset : offset + size]
    raise ValueError(f"the code object has no section {name}")


def symbols(code_object: Path, table: str = "--symbols") -> list[tuple[int, str, str]]:
    """Read the symbols of a code object.

    Args:
        code_object: The code object's file.
        table: --symbols for every symbol, the labels among them; --dyn-syms for those the runtime finds
            a kernel by, the kernels and their descriptors.

    Returns:
        Each symbol's address, type (FUNC, OBJECT, NOTYPE) and name.
    """
    found = []
    for line in run_tool("llvm-readelf", table, "--wide", str(code_object)).splitlines():
        fields = line.split()
        if len(fields) == 8 and fields[0].rstrip(":").isdigit():
            found.append((int(fields[1], 16), fields[3], fields[7]))
    return found


def metadata(code_object: Path) -> str:
    """Read the metadata of a code object, as YAML: its kernels, their arguments.

    Args:
        code_object: The code object's file.

    Returns:
        The YAML, from its first line (---) to its last (...); empty if the code object has none.
    """
    notes = run_tool("llvm-readelf", "--notes", "--wide", str(code_object))
    return notes[notes.index("---") : notes.index("\n...") + 4].strip("\n") if "---" in notes else ""


def assemble(assembly: str, arch: str, code_object: Path) -> None:
    """Assemble and link assembly into a code object, as AKLR does an asm kernel's.

    Args:
        assembly: The assembly.
        arch: The GPU architecture it is for, such as gfx942.
        code_object: The file to write.
    """
    source, linked = code_object.with_suffix(".s"), code_object.with_suffix(".o")
    source.write_text(assembly)
    target = ["-target", "amdgcn-amd-amdhsa", f"-mcpu={arch}"]
    run_tool("clang", "-x", "assembler", *target, "-c", str(source), "-o", str(linked))
    run_tool("ld.lld", "-shared", str(linked), "-o", str(code_object))


def descriptor_fields(descriptor: bytes) -> dict[str, int]:
    """Read the fields of a kernel descriptor that have a directive.

    Args:
        descriptor: The descriptor's 64 bytes.

    Returns:
        Each field's value by the directive's name, without its .amdhsa_ prefix. Not next_free_sgpr: how
        it is encoded depends on the target.
    """
    group, private, kernarg = struct.unpack_from("<III", descriptor, 0)
    rsrc3, rsrc1, rsrc2, properties, preload = struct.unpack_from("<IIIHH", descriptor, 44)

    def bits(value: int, low: int, width: int = 1) -> int:
        return (value >> low) & ((1 << width) - 1)

    return {
        "group_segment_fixed_size": group,
        "private_segment_fixed_size": private,
        "kernarg_size": kernarg,
        "user_sgpr_count": bits(rsrc2, 1, 5),
        "user_sgpr_private_segment_buffer": bits(properties, 0),
        "user_sgpr_dispatch_ptr": bits(properties, 1),
        "user_sgpr_queue_ptr": bits(properties, 2),
        "user_sgpr_kernarg_segment_ptr": bits(properties, 3),
        "user_sgpr_dispatch_id": bits(properties, 4),
        "user_sgpr_flat_scratch_init": bits(properties, 5),
        "user_sgpr_kernarg_preload_length": bits(preload, 0, 7),
        "user_sgpr_kernarg_preload_offset": bits(preload, 7, 9),
        "user_sgpr_private_segment_size": bits(properties, 6),
        "wavefront_size32": bits(properties, 10),
        "uses_dynamic_stack": bits(properties, 11),
        "enable_private_segment": bits(rsrc2, 0),
        "system_sgpr_workgroup_id_x": bits(rsrc2, 7),
        "system_sgpr_workgroup_id_y": bits(rsrc2, 8),
        "system_sgpr_workgroup_id_z": bits(rsrc2, 9),
        "system_sgpr_workgroup_info": bits(rsrc2, 10),
        "system_vgpr_workitem_id": bits(rsrc2, 11, 2),
        "next_free_vgpr": (bits(rsrc1, 0, 6) + 1) * 8,
        "reserve_vcc": 0,
        "accum_offset": (bits(rsrc3, 0, 6) + 1) * 4,
        "float_round_mode_32": bits(rsrc1, 12, 2),
        "float_round_mode_16_64": bits(rsrc1, 14, 2),
        "float_denorm_mode_32": bits(rsrc1, 16, 2),
        "float_denorm_mode_16_64": bits(rsrc1, 18, 2),
        "dx10_clamp": bits(rsrc1, 21),
        "ieee_mode": bits(rsrc1, 23),
        "fp16_overflow": bits(rsrc1, 26),
        "tg_split": bits(rsrc3, 16),
        "exception_fp_ieee_invalid_op": bits(rsrc2, 24),
        "exception_fp_denorm_src": bits(rsrc2, 25),
        "exception_fp_ieee_div_zero": bits(rsrc2, 26),
        "exception_fp_ieee_overflow": bits(rsrc2, 27),
        "exception_fp_ieee_underflow": bits(rsrc2, 28),
        "exception_fp_ieee_inexact": bits(rsrc2, 29),
        "exception_int_div_zero": bits(rsrc2, 30),
    }


def descriptor_block(kernel: str, descriptor: bytes, head: list[str], arch: str, scratch: Path) -> list[str]:
    """Write a kernel descriptor as its .amdhsa_kernel block.

    The block is assembled, beside a kernel of one instruction, to find the next_free_sgpr that gives the
    descriptor's bytes.

    Args:
        kernel: The kernel's name.
        descriptor: The descriptor's 64 bytes.
        head: The assembly's first lines, which name the target.
        arch: The GPU architecture.
        scratch: A file to assemble into.

    Returns:
        The block's lines.

    Raises:
        ValueError: No block gives the descriptor's bytes.
    """
    fields = descriptor_fields(descriptor)
    written = {name: value for name, value in fields.items() if value or name in ALWAYS_WRITTEN}
    directives = [f"{INDENT * 2}.amdhsa_{name} {value}" for name, value in written.items()]
    function = [f"{INDENT}.text", f"{INDENT}.globl {kernel}", f"{kernel}:", f"{INDENT}s_endpgm"]
    refused = ""
    for next_free_sgpr in range(113):
        block = [
            f"{INDENT}.amdhsa_kernel {kernel}",
            *directives,
            f"{INDENT * 2}.amdhsa_next_free_sgpr {next_free_sgpr}",
            f"{INDENT}.end_amdhsa_kernel",
        ]
        stub = [*head, *function, f"{INDENT}.rodata", f"{INDENT}.p2align 6", *block]
        try:
            assemble("\n".join(stub) + "\n", arch, scratch)
        except ValueError as e:
            refused = str(e)  # the target refuses this value, or a directive whatever the value
            continue
        rebuilt = section(scratch, ".rodata")[1]
        # all but the entry's offset, bytes 16 to 23, which is the stub's
        if rebuilt[:16] == descriptor[:16] and rebuilt[24:] == descriptor[24:]:
            return block
    why = f": the assembler said {refused}" if refused else ""
    raise ValueError(f"no .amdhsa_kernel block gives the descriptor of {kernel}{why}")


def file_header(code_object: Path) -> dict[str, str]:
    """Read the header of a code object.

    Args:
        code_object: The code object's file.

    Returns:
        Each field's value by its name, as llvm-readelf prints them: Flags is the GPU architecture and
        its features, ABI Version tells the code object version.
    """
    lines = run_tool("llvm-readelf", "--file-header", str(code_object)).splitlines()
    return {name.strip(): value.strip() for name, _, value in (line.partition(":") for line in lines)}


def target(code_object: Path) -> tuple[str, int]:
    """Read what a code object is built for.

    Args:
        code_object: The code object's file.

    Returns:
        The GPU architecture, such as gfx942, and the code object version, as .amdhsa_code_object_version
        has it.
    """
    header = file_header(code_object)
    return re.search(r"gfx\w+", header["Flags"])[0], CODE_OBJECT_VERSIONS[int(header["ABI Version"])]


def instruction_lines(code_object: Path, as_words: frozenset[int]) -> tuple[list[str], dict[int, str]]:
    """Write the instructions of a code object, with their labels.

    Args:
        code_object: The code object's file.
        as_words: The addresses of the instructions to write as their words.

    Returns:
        The lines, and each instruction's name by its address.
    """
    text_at, text = section(code_object, ".text")
    found = symbols(code_object)
    functions = {name for _, kind, name in found if kind == "FUNC"}
    # Every label by its address. The disassembly shows one name at an address, and none at the end of
    # the instructions, but an instruction may name any of them.
    labels: dict[int, list[str]] = {}
    for address, kind, name in found:
        if kind == "NOTYPE" and text_at <= address <= text_at + len(text):
            labels.setdefault(address, []).append(name)

    lines, names, written = [], {}, set()
    disassemble = ["-d", "--no-leading-addr", "--symbolize-operands"]  # the branches' targets as labels
    for line in run_tool("llvm-objdump", *disassemble, str(code_object)).splitlines():
        label, instruction = LABEL.fullmatch(line.strip()), INSTRUCTION.match(line)
        if label and label[1] in functions:
            lines += [f"{INDENT}.protected {label[1]}", f"{INDENT}.globl {label[1]}"]
            lines += [f"{INDENT}.type {label[1]},@function", f"{label[1]}:"]
        elif label:
            lines.append(f"{label[1]}:")
            written.add(label[1])
        elif instruction:
            address = int(instruction["address"], 16)
            names[address] = instruction["text"].split()[0]
            lines += [f"{name}:" for name in labels.get(address, []) if name not in written]
            written.update(labels.get(address, []))
            if address in as_words:
                words = ", ".join(f"0x{word}" for word in instruction["words"].split())
                lines.append(f"{INDENT}.long {words}  ; {instruction['text']}")
            else:
                lines.append(f"{INDENT}{instruction['text']}")
    lines += [f"{name}:" for name in labels.get(text_at + len(text), []) if name not in written]
    return lines, names


def descriptor_lines(code_object: Path, head: list[str], arch: str, scratch: Path) -> list[str]:
    """Write the kernel descriptors of a code object, each as its .amdhsa_kernel block.

    Args:
        code_object: The code object's file.
        head: The assembly's first lines, which name the target.
        arch: The GPU architecture.
        scratch: A file to assemble into.

    Returns:
        The lines.

    Raises:
        ValueError: The code object holds what is not handled.
    """
    rodata_at, rodata = section(code_object, ".rodata")
    found = symbols(code_object)
    functions = {name: at for at, kind, name in found if kind == "FUNC"}
    descriptors = {name: at for at, kind, name in found if kind == "OBJECT" and name.endswith(".kd")}
    if len(rodata) != DESCRIPTOR_BYTES * len(descriptors):
        raise ValueError("it holds data other than its kernels' descriptors")
    lines = []
    for name, address in sorted(descriptors.items(), key=lambda item: item[1]):
        kernel = name.removesuffix(".kd")
        descriptor = rodata[address - rodata_at : address - rodata_at + DESCRIPTOR_BYTES]
        entry = address + struct.unpack_from("<q", descriptor, 16)[0]
        if entry != functions.get(kernel):
            raise ValueError(f"the entry of {kernel} is not at the start of its function")
        lines += descriptor_block(kernel, descriptor, head, arch, scratch)
    return lines


def to_assembly(code_object: Path, scratch: Path, as_words: frozenset[int]) -> tuple[str, dict[int, str]]:
    """Write a code object as assembly.

    Args:
        code_object: The code object's file.
        scratch: A file to assemble into.
        as_words: The addresses of the instructions to write as their words.

    Returns:
        The assembly, and each instruction's name by its address.

    Raises:
        ValueError: The code object holds what is not handled.
    """
    arch, version = target(code_object)
    digest = hashlib.sha256(code_object.read_bytes()).hexdigest()
    head = [
        f'{INDENT}.amdgcn_target "amdgcn-amd-amdhsa--{arch}"',
        f"{INDENT}.amdhsa_code_object_version {version}",
    ]
    instructions, names = instruction_lines(code_object, as_words)
    descriptors = descriptor_lines(code_object, head, arch, scratch)
    lines = [f"; from the code object {code_object.name}, sha256 {digest}", *head]
    lines += ["", f"{INDENT}.text", f"{INDENT}.p2align 8", *instructions]
    lines += ["", f"{INDENT}.rodata", f"{INDENT}.p2align 6", *descriptors]
    yaml = metadata(code_object)
    if yaml:
        lines += ["", f"{INDENT}.amdgpu_metadata", yaml, f"{INDENT}.end_amdgpu_metadata"]
    return "\n".join(lines) + "\n", names


def differences(code_object: Path, rebuilt: Path) -> list[str]:
    """Tell what of a rebuilt code object differs from the original.

    Args:
        code_object: The original.
        rebuilt: The one assembled from the assembly.

    Returns:
        The parts that differ, among the instructions, the kernel descriptors, the metadata, the
        kernels' names and the target, which is the GPU architecture, its features and the code object
        version; none when the two are the same.
    """

    def kernel_names(path: Path) -> list[tuple[str, str]]:
        return sorted((kind, name) for _, kind, name in symbols(path, "--dyn-syms"))

    parts = {
        "the instructions": lambda path: section(path, ".text")[1],
        "the kernel descriptors": lambda path: section(path, ".rodata")[1],
        "the metadata": metadata,
        "the kernels' names": kernel_names,
        "the target": lambda path: [file_header(path)[field] for field in ("Flags", "ABI Version")],
    }
    return [part for part, read in parts.items() if read(code_object) != read(rebuilt)]


def differing_instructions(code_object: Path, rebuilt: Path, addresses: list[int]) -> frozenset[int]:
    """Find the instructions whose bytes a rebuilt code object does not have as the original has them.

    Args:
        code_object: The original.
        rebuilt: The one assembled from the assembly.
        addresses: The address of each instruction, in order.

    Returns:
        The addresses of those instructions; none where the two differ in length, which is no matter of
        single instructions.
    """
    text_at, original = section(code_object, ".text")
    again = section(rebuilt, ".text")[1]
    if len(again) != len(original):
        return frozenset()
    words = range(0, len(original), 4)
    differing = [text_at + at for at in words if original[at : at + 4] != again[at : at + 4]]
    return frozenset(max(address for address in addresses if address <= at) for at in differing)


def convert(code_object: Path) -> tuple[str, list[str]]:
    """Write a code object as assembly that assembles back into it.

    Args:
        code_object: The code object's file.

    Returns:
        The assembly, and the names of the instructions written as their words.

    Raises:
        ValueError: The assembly does not assemble back into the code object, or the code object holds
            what is not handled.
    """
    arch, _ = target(code_object)
    with tempfile.TemporaryDirectory() as directory:
        scratch, rebuilt = Path(directory, "scratch.co"), Path(directory, "rebuilt.co")
        assembly, names = to_assembly(code_object, scratch, frozenset())
        assemble(assembly, arch, rebuilt)
        as_words = differing_instructions(code_object, rebuilt, sorted(names))
        if as_words:
            refused = sorted({names[address] for address in as_words} - set(ASM_WRITTEN_AS_WORDS))
            if refused:
                raise ValueError(
                    f"the assembler does not give back the bytes of {', '.join(refused)}, and static_check"
                    " does not allow them to be written as words (ASM_WRITTEN_AS_WORDS)"
                )
            assembly, names = to_assembly(code_object, scratch, as_words)
            assemble(assembly, arch, rebuilt)
        different = differences(code_object, rebuilt)
        if different:
            raise ValueError(f"the assembly does not assemble back into it: {', '.join(different)} differ")
    return assembly, sorted({names[address] for address in as_words})


def main(arguments: list[str]) -> int:
    """Convert a code object and report what was done.

    Args:
        arguments: The code object's file and the file to write the assembly to.

    Returns:
        The process exit code: 0 if the assembly was written, 1 if the code object was refused, 2 if the
        arguments are wrong.
    """
    if len(arguments) != 2:
        sys.stderr.write(f"{__doc__}\n")
        return 2
    code_object, out = Path(arguments[0]), Path(arguments[1])
    try:
        assembly, as_words = convert(code_object)
    except ValueError as e:
        sys.stderr.write(f"{code_object}: {e}\n")
        return 1
    out.write_text(assembly)
    lines = len(assembly.splitlines())
    sys.stdout.write(f"{out}: {lines} lines, which assemble back into {code_object.name}\n")
    if as_words:
        sys.stdout.write(f"written as their words: {', '.join(as_words)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
