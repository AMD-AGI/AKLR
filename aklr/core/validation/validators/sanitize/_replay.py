# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Final

__all__ = ["REPLAYED", "ReplayLauncher"]

REPLAYED: Final = "AKLR_REPLAY_OK kernel="
COMPILE_SECONDS: Final = 300
_SOURCE: Final = r"""
// Replays one kernel launch from a capsule: loads its code object, fills its arrays from their blobs (zeros
// without one), patches their device addresses into the kernel arguments and launches it once.
#include <hip/hip_runtime.h>

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

[[noreturn]] void fail(const std::string &what) {
    std::fprintf(stderr, "AKLR_REPLAY_ERROR %s\n", what.c_str());
    std::exit(1);
}

#define CHECK(call)                                                                                    \
    do {                                                                                               \
        hipError_t error = (call);                                                                     \
        if (error != hipSuccess) fail(std::string(#call) + ": " + hipGetErrorString(error));           \
    } while (0)

struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    double number = 0;
    std::string text;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> fields;

    const Json &operator[](const std::string &name) const {
        static const Json null;
        for (const auto &field : fields)
            if (field.first == name) return field.second;
        return null;
    }
    unsigned long long integer() const {
        if (kind != Number || number < 0) fail("capsule: a non-negative number expected");
        return static_cast<unsigned long long>(number);
    }
};

struct Parser {
    const std::string &text;
    size_t at = 0;

    void space() {
        while (at < text.size() && std::isspace(static_cast<unsigned char>(text[at]))) ++at;
    }
    bool take(char c) {
        space();
        if (at < text.size() && text[at] == c) {
            ++at;
            return true;
        }
        return false;
    }
    void utf8(std::string &out, unsigned code) {
        if (code < 0x80) {
            out += static_cast<char>(code);
        } else if (code < 0x800) {
            out += static_cast<char>(0xC0 | (code >> 6));
            out += static_cast<char>(0x80 | (code & 0x3F));
        } else {
            out += static_cast<char>(0xE0 | (code >> 12));
            out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (code & 0x3F));
        }
    }
    std::string string() {
        if (!take('"')) fail("capsule: a string expected at byte " + std::to_string(at));
        std::string out;
        while (at < text.size() && text[at] != '"') {
            char c = text[at++];
            if (c != '\\') {
                out += c;
                continue;
            }
            if (at >= text.size()) fail("capsule: a truncated escape");
            char escaped = text[at++];
            switch (escaped) {
            case 'n': out += '\n'; break;
            case 't': out += '\t'; break;
            case 'r': out += '\r'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'u':
                if (at + 4 > text.size()) fail("capsule: a truncated escape");
                utf8(out, static_cast<unsigned>(std::stoul(text.substr(at, 4), nullptr, 16)));
                at += 4;
                break;
            default: out += escaped;
            }
        }
        if (at >= text.size()) fail("capsule: an unterminated string");
        ++at;
        return out;
    }
    Json value() {
        space();
        if (at >= text.size()) fail("capsule: truncated");
        Json parsed;
        char c = text[at];
        if (c == '{') {
            ++at;
            parsed.kind = Json::Object;
            if (take('}')) return parsed;
            do {
                std::string name = string();
                if (!take(':')) fail("capsule: ':' expected at byte " + std::to_string(at));
                parsed.fields.emplace_back(name, value());
            } while (take(','));
            if (!take('}')) fail("capsule: '}' expected at byte " + std::to_string(at));
        } else if (c == '[') {
            ++at;
            parsed.kind = Json::Array;
            if (take(']')) return parsed;
            do parsed.items.push_back(value());
            while (take(','));
            if (!take(']')) fail("capsule: ']' expected at byte " + std::to_string(at));
        } else if (c == '"') {
            parsed.kind = Json::String;
            parsed.text = string();
        } else if (text.compare(at, 4, "true") == 0 || text.compare(at, 5, "false") == 0) {
            parsed.kind = Json::Bool;
            parsed.number = text[at] == 't';
            at += text[at] == 't' ? 4 : 5;
        } else if (text.compare(at, 4, "null") == 0) {
            at += 4;
        } else {
            char *end = nullptr;
            parsed.number = std::strtod(text.c_str() + at, &end);
            if (end == text.c_str() + at) fail("capsule: a value expected at byte " + std::to_string(at));
            parsed.kind = Json::Number;
            at = static_cast<size_t>(end - text.c_str());
        }
        return parsed;
    }
};

std::string read_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot read " + path);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 2) fail("usage: aklr_replay CAPSULE");
    const std::string text = read_file(argv[1]);
    Parser parser{text};
    const Json capsule = parser.value();
    const std::string kernel = capsule["kernel"].text;
    hipModule_t module;
    hipFunction_t function;
    CHECK(hipModuleLoad(&module, capsule["code_object_path"].text.c_str()));
    CHECK(hipModuleGetFunction(&function, module, kernel.c_str()));
    std::map<std::string, char *> bases;
    for (const Json &array : capsule["arrays"].items) {
        const size_t size = array["size_bytes"].integer();
        void *base = nullptr;
        CHECK(hipMalloc(&base, size ? size : 1));
        CHECK(hipMemset(base, 0, size ? size : 1));
        if (array["blob_path"].kind == Json::String) {
            const std::string blob = read_file(array["blob_path"].text);
            if (blob.size() > size) fail("the blob of " + array["name"].text + " is larger than its array");
            CHECK(hipMemcpy(base, blob.data(), blob.size(), hipMemcpyHostToDevice));
        }
        bases[array["name"].text] = static_cast<char *>(base);
    }
    const std::string hex = capsule["kernarg_hex"].text;
    std::vector<unsigned char> kernarg(hex.size() / 2 + 8);
    for (size_t i = 0; i < hex.size() / 2; ++i)
        kernarg[i] = static_cast<unsigned char>(std::stoul(hex.substr(2 * i, 2), nullptr, 16));
    size_t size = hex.size() / 2;
    for (const Json &patch : capsule["pointer_patches"].items) {
        const auto found = bases.find(patch["array"].text);
        if (found == bases.end()) fail("no array " + patch["array"].text + " to patch in");
        const size_t offset = patch["offset"].integer();
        if (offset + sizeof(void *) > size) fail("a pointer patch past the kernel arguments");
        char *address = found->second + patch["byte_offset"].integer();
        std::memcpy(kernarg.data() + offset, &address, sizeof address);
    }
    const Json &grid = capsule["grid"], &block = capsule["block"];
    if (grid.items.size() != 3 || block.items.size() != 3) fail("capsule: a grid and a block of three");
    void *config[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, kernarg.data(), HIP_LAUNCH_PARAM_BUFFER_SIZE, &size,
                      HIP_LAUNCH_PARAM_END};
    CHECK(hipModuleLaunchKernel(function, grid.items[0].integer(), grid.items[1].integer(), grid.items[2].integer(),
                                block.items[0].integer(), block.items[1].integer(), block.items[2].integer(),
                                capsule["dynamic_shared_bytes"].integer(), nullptr, nullptr, config));
    CHECK(hipDeviceSynchronize());
    std::printf("AKLR_REPLAY_OK kernel=%s\n", kernel.c_str());
    return 0;
}
"""


class ReplayLauncher:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.Lock()
        self._built: tuple[str | None, str] | None = None

    def built(self) -> tuple[str | None, str]:
        with self._lock:
            if self._built is None:
                self._built = self._build()
            return self._built

    def _build(self) -> tuple[str | None, str]:
        self._directory.mkdir(parents=True, exist_ok=True)
        source, binary = self._directory / "aklr_replay.cpp", self._directory / "aklr_replay"
        source.write_text(_SOURCE, encoding="utf-8")
        rocm = Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
        compilers = (
            ("g++", ["-std=c++17", "-O1", "-D__HIP_PLATFORM_AMD__", f"-I{rocm / 'include'}"],
             [f"-L{rocm / 'lib'}", f"-Wl,-rpath,{rocm / 'lib'}", "-lamdhip64"]),
            ("hipcc", ["-std=c++17", "-O1"], []),
        )  # fmt: skip
        failures = []
        for name, flags, libraries in compilers:
            compiler = shutil.which(name)
            if compiler is None:
                failures.append(f"{name} is not on PATH")
                continue
            try:
                done = subprocess.run(
                    [compiler, *flags, "-o", str(binary), str(source), *libraries],
                    capture_output=True,
                    text=True,
                    timeout=COMPILE_SECONDS,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as e:
                failures.append(f"{name}: {e}")
                continue
            if done.returncode == 0 and binary.is_file():
                return str(binary), ""
            said = (done.stderr.strip() or done.stdout.strip()).splitlines()
            failures.append(f"{name} exited {done.returncode}" + (f": {said[-1]}" if said else ""))
        return None, "no-launcher: the replay launcher did not build: " + "; ".join(failures)
