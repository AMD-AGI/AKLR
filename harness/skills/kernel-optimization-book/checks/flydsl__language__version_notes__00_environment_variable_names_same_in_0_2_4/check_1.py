"""flydsl/language/version_notes.md, section "Environment variable names (same in 0.2.4 – 0.3.2)".

line 31: "| compile, do not launch | `COMPILE_ONLY` | `FLYDSL_COMPILE_ONLY` |" (and the rows beside it: compile target
  from `ARCH`, not `FLYDSL_COMPILE_ARCH`; get_rocm_arch() from `FLYDSL_GPU_ARCH`, then `HSA_OVERRIDE_GFX_VERSION`,
  then rocm_agent_enumerator, else a built-in default that is not gfx950, never `ARCH`; dumps from `FLYDSL_DUMP_IR`
  / `FLYDSL_DUMP_DIR`, not `FLYDSL_DEBUG_DUMP_IR`).
line 36 (E1): "`FLYDSL_COMPILE_ONLY=1 FLYDSL_COMPILE_ARCH=gfx950` left `compile_only=False arch=''`, and `ARCH=gfx950`
  alone left `get_rocm_arch()` at its built-in default, not gfx950 ...: for a compile-only run away from an MI355X set
  `COMPILE_ONLY=1 ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950` (S3)."

No timing: each place is one fresh Python process started under one set of environment variables (FlyDSL's own
variables and ARCH / COMPILE_ONLY / HSA_OVERRIDE_GFX_VERSION cleared first, kernel cache off). env_probe.py prints
what FlyDSL read, then compiles and calls a one-store kernel, and reports whether the kernel ran, what was dumped
and the gfx target named in the dumped IR/ISA. "Away from an MI355X" is simulated by a PATH without any
rocm_agent_enumerator (the GPU is still there, so get_rocm_arch() falls to its built-in default). Each value is
1.0 when the observation is what the page says and 0.0 otherwise; the observation itself is in `observed`.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__language__version_notes__00_environment_variable_names_same_in_0_2_4",
        "page": "flydsl/language/version_notes.md", "statements": [31, 36]}
HERE = Path(__file__).resolve().parent
CLEARED = ("ARCH", "COMPILE_ONLY", "HSA_OVERRIDE_GFX_VERSION")


def probe(env_set: dict, off_card: bool) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLYDSL_") and k not in CLEARED}
    env["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
    if off_card:
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                      if p and not (Path(p) / "rocm_agent_enumerator").exists())
    with tempfile.TemporaryDirectory() as tmp:
        dump_dir = Path(tmp) / "dump"
        env.update({k: v.replace("{dump}", str(dump_dir)) for k, v in env_set.items()})
        env.setdefault("FLYDSL_DUMP_DIR", str(Path(tmp) / "default_dump"))  # keep stray dumps out of $HOME
        # HSA_OVERRIDE_GFX_VERSION retargets the HIP runtime too (9.4.2 on this gfx950 card: "device kernel image
        # is invalid" at the first torch op), so under it only what FlyDSL reads is probed, nothing is compiled
        mode = "read" if "HSA_OVERRIDE_GFX_VERSION" in env_set else "compile"
        done = subprocess.run([sys.executable, str(HERE / "env_probe.py"), mode, str(dump_dir)], env=env,
                              cwd=tmp, capture_output=True, text=True, timeout=300)
    line = [l for l in done.stdout.splitlines() if l.startswith("PROBE ")]
    if not line:
        raise RuntimeError(f"probe failed under {env_set}: {done.stderr[-1500:]}")
    return json.loads(line[-1][len("PROBE "):])


# (name, env set, off card, {observed key: what the page says it is})
PLACES = [
    ("none set (control)", {}, False,
     {"compile_only": False, "arch": "", "ran": True, "target": "gfx950", "get_rocm_arch": "gfx950"}),
    ("FLYDSL_COMPILE_ONLY=1 FLYDSL_COMPILE_ARCH=gfx942", {"FLYDSL_COMPILE_ONLY": "1", "FLYDSL_COMPILE_ARCH": "gfx942"},
     False, {"compile_only": False, "arch": "", "ran": True, "target": "gfx950"}),
    ("COMPILE_ONLY=1", {"COMPILE_ONLY": "1"}, False, {"compile_only": True, "ran": False}),
    ("COMPILE_ONLY=1 ARCH=gfx942 FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR",
     {"COMPILE_ONLY": "1", "ARCH": "gfx942", "FLYDSL_DUMP_IR": "1", "FLYDSL_DUMP_DIR": "{dump}"}, False,
     {"compile_only": True, "arch": "gfx942", "ran": False, "target": "gfx942", "get_rocm_arch": "gfx950",
      "dumped": True, "dump_targets": ["gfx942"]}),
    ("FLYDSL_DEBUG_DUMP_IR=1 FLYDSL_DEBUG_DUMP_DIR", {"FLYDSL_DEBUG_DUMP_IR": "1", "FLYDSL_DEBUG_DUMP_DIR": "{dump}"},
     False, {"dump_ir": False, "dumped": False, "ran": True}),
    ("off card, none set", {}, True, {"get_rocm_arch_is_gfx950": False, "target_is_gfx950": False}),
    ("off card, COMPILE_ONLY=1", {"COMPILE_ONLY": "1"}, True,
     {"compile_only": True, "ran": False, "get_rocm_arch_is_gfx950": False, "target_is_gfx950": False}),
    ("off card, ARCH=gfx950", {"ARCH": "gfx950", "COMPILE_ONLY": "1"}, True,
     {"get_rocm_arch_is_gfx950": False, "target": "gfx950"}),
    ("off card, FLYDSL_GPU_ARCH=gfx950", {"FLYDSL_GPU_ARCH": "gfx950", "COMPILE_ONLY": "1"}, True,
     {"get_rocm_arch": "gfx950", "target": "gfx950"}),
    ("off card, HSA_OVERRIDE_GFX_VERSION=9.5.0", {"HSA_OVERRIDE_GFX_VERSION": "9.5.0", "COMPILE_ONLY": "1"}, True,
     {"get_rocm_arch": "gfx950"}),
    ("off card, FLYDSL_GPU_ARCH=gfx950 over HSA_OVERRIDE_GFX_VERSION=9.4.2",
     {"FLYDSL_GPU_ARCH": "gfx950", "HSA_OVERRIDE_GFX_VERSION": "9.4.2", "COMPILE_ONLY": "1"}, True,
     {"get_rocm_arch": "gfx950"}),
    ("off card, COMPILE_ONLY=1 ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950 (S3 recipe)",
     {"COMPILE_ONLY": "1", "ARCH": "gfx950", "FLYDSL_GPU_ARCH": "gfx950", "FLYDSL_DUMP_IR": "1",
      "FLYDSL_DUMP_DIR": "{dump}"}, True,
     {"compile_only": True, "ran": False, "target": "gfx950", "get_rocm_arch": "gfx950", "dumped": True,
      "dump_targets": ["gfx950"]}),
]


def run():
    points, seen = [], {}
    for name, env_set, off_card, expect in PLACES:
        got = probe(env_set, off_card)
        got.setdefault("dump_files", None)
        got.setdefault("dump_targets", None)
        got.setdefault("ran", None)
        got.setdefault("error", None)
        got["dumped"] = bool(got["dump_files"])
        got["get_rocm_arch_is_gfx950"] = got["get_rocm_arch"] == "gfx950"
        got["target_is_gfx950"] = got["target"] == "gfx950"
        seen[name] = {k: got[k] for k in ("compile_only", "arch", "dump_ir", "get_rocm_arch", "target", "ran",
                                         "dump_files", "dump_targets", "error")}
        for key, want in expect.items():
            line = 36 if name.startswith(("FLYDSL_COMPILE_ONLY", "off card, ARCH=", "off card, COMPILE_ONLY")) else 31
            points.append(kb.value({"op": "flydsl_env", "env": name, "off_card": off_card, "read": key},
                                   [1.0 if got[key] == want else 0.0], what=f"{key} is as the page says",
                                   claimed=1.0, unit="agrees", observed=got[key], page_says=want,
                                   flydsl=got["version"], line=line, control=name.startswith("none set")))
    held = sum(p["median"] for p in points)
    return {"points": points, "observed": seen,
            "finding": f"{held:.0f} of {len(points)} observations match the page on FlyDSL {got['version']}"}


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
