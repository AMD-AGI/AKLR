import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
SCRIPTS = REPOSITORY / "harness/automations/shepherd/scripts"
RETURNED = ("result.json", "changes.patch", "log_tail.txt")
API_KEY, SAFE_KEY = "sk-anthropic-must-not-be-logged", "safe-user-key-must-not-leak"
MAIN_SHA = "0123456789abcdef0123456789abcdef01234567"

# The test's user plays root: `id -u` says 0 unless setpriv dropped to another user; setpriv records its
# arguments beside the stubs, takes the uid it is given unless `ignore-reuid` is there, and runs the rest, but,
# as the campaign's user could not, refuses to start in or name anything under the tree `root-only` names;
# env records its arguments; chown changes nothing; the pod has as many GPUs as `gpus` says, in group 44.
STUBS = {
    "id": 'if [[ $1 == -u ]]; then echo "${FAKE_UID:-0}"; else exec /usr/bin/id "$@"; fi',
    "setpriv": (
        'echo "$*" >> "${0%/*}/../setpriv.log"\n'
        'root_only=$(cat "${0%/*}/../root-only")\n'
        'for arg in "$(pwd -P)" "$@"; do\n'
        '  [[ $arg != "$root_only"* ]] || { echo "setpriv: $arg is root\'s alone" >&2; exit 126; }\n'
        "done\n"
        "while [[ $1 == --* ]]; do\n"
        "  [[ $1 == --reuid=* && ! -e ${0%/*}/../ignore-reuid ]] && export FAKE_UID=${1#--reuid=}\n"
        "  [[ $1 == *=* || $1 == --no-new-privs || $1 == --clear-groups ]] && shift || shift 2\n"
        "done\n"
        'exec "$@"'
    ),
    "env": 'echo "$*" >> "${0%/*}/../env.log"\nexec /usr/bin/env "$@"',
    "chown": "exit 0",
    "find": (
        'case " $* " in *" -printf "*) echo 44; echo 0;; *) gpus=$(cat "${0%/*}/../gpus"); '
        "for ((n = 0; n < gpus; n++)); do echo /dev/dri/renderD$((128 + n)); done;; esac"
    ),
}

# A campaign that returns its spec and environment in result.json, or links its output directory to the
# victim's, and ends with the exit code its spec asks for.
ENTRYPOINT = """\
#!/usr/bin/env bash
python3 - "$INPUT_DIR/spec.json" "$OUTPUT_DIR" <<'EOF'
import json, os, sys
spec, out = json.load(open(sys.argv[1])), sys.argv[2]
if "victim" in spec:
    os.rmdir(out)
    os.symlink(spec["victim"], out)
    sys.exit(0)
json.dump({"spec": spec, "env": dict(os.environ)}, open(os.path.join(out, "result.json"), "w"))
open(os.path.join(out, "changes.patch"), "w").write("patch\\n")
open(os.path.join(out, "log_tail.txt"), "w").write("tail\\n")
EOF
read -r id code < <(python3 -c 'import json, sys; s = json.load(open(sys.argv[1])); print(s["id"], s.get("exit", 0))' "$INPUT_DIR/spec.json")
echo "campaign $id ran"
exit "$code"
"""


def prepare_pod(tmp_path, specs, gpus=1):
    """A pod's /root/shepherd as the transport leaves it: the scripts, and the run's campaign/."""
    shepherd = tmp_path / "root/shepherd"
    shutil.copytree(SCRIPTS, shepherd / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (shepherd / "scripts/campaign/runtime/entrypoint.sh").write_text(ENTRYPOINT)
    campaign = shepherd / "campaign"
    campaign.mkdir()
    (campaign / "container.env").write_text(f"MAIN_SHA={MAIN_SHA}\nEFFORT=high\n")
    for index, spec in enumerate(specs):
        folder = campaign / str(index) if len(specs) > 1 else campaign
        folder.mkdir(exist_ok=True)
        (folder / "spec.json").write_text(json.dumps(spec))
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, body in STUBS.items():
        (stubs / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (stubs / name).chmod(0o755)
    (tmp_path / "gpus").write_text(str(gpus))
    (tmp_path / "root-only").write_text(str(shepherd))
    (tmp_path / "tmp").mkdir()
    # The pod's own environment, as its first process has it: the image's runtime and SaFE's key.
    (tmp_path / "environ").write_bytes(
        b"".join(
            f"{entry}\0".encode()
            for entry in (
                f"PATH={stubs}:{os.environ['PATH']}",
                "ROCM_PATH=/opt/rocm",
                "LD_LIBRARY_PATH=/opt/rocm/lib",
                "HSA_FORCE_FINE_GRAIN_PCIE=1",
                f"USER_APIKEY={SAFE_KEY}",
                "HF_TOKEN=hf-secret",
                "AITER_API_KEY=aiter-secret",
                "LD_PRELOAD=/tmp/evil.so",
            )
        )
    )
    return shepherd


def run_in_pod(tmp_path, shepherd, **overrides):
    env = {
        "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        "TMPDIR": str(tmp_path / "tmp"),
        "SHEPHERD_IMAGE_ENVIRON": str(tmp_path / "environ"),
        "ANTHROPIC_API_KEY": API_KEY,
        "ANTHROPIC_BASE_URL": "https://llm.example",
        "GITHUB_TOKEN": "ghs-runner-token",
        **overrides,
    }
    return subprocess.run(
        ["bash", str(shepherd / "scripts/safe/run_in_pod.sh")],
        cwd=shepherd,
        env={name: value for name, value in env.items() if value is not None},
        capture_output=True,
        text=True,
        timeout=120,
    )


def returned(directory):
    return sorted(path.name for path in directory.iterdir()) if directory.exists() else []


def test_one_campaign_runs_as_nobody_with_only_the_allowed_environment(tmp_path):
    shepherd = prepare_pod(tmp_path, [{"id": "c1"}])
    ran = run_in_pod(tmp_path, shepherd)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "campaign c1 ran" in ran.stdout.splitlines()
    out = shepherd / "campaign/out"
    assert returned(out) == sorted(RETURNED)
    env = json.loads((out / "result.json").read_text())["env"]
    # The image's runtime and the campaign's own values reach it; no key of SaFE's, the runner's or any other.
    assert env["ROCM_PATH"] == "/opt/rocm" and env["LD_LIBRARY_PATH"] == "/opt/rocm/lib"
    assert env["HSA_FORCE_FINE_GRAIN_PCIE"] == "1" and env["HIP_VISIBLE_DEVICES"] == "0"
    assert env["ANTHROPIC_API_KEY"] == API_KEY and env["ANTHROPIC_BASE_URL"] == "https://llm.example"
    assert env["MAIN_SHA"] == MAIN_SHA and env["EFFORT"] == "high" and env["FAKE_UID"] == "65534"
    leaked = ("USER_APIKEY", "HF_TOKEN", "AITER_API_KEY", "LD_PRELOAD", "GITHUB_TOKEN", "TMPDIR")
    assert [name for name in leaked if name in env] == []
    assert not any(name.startswith("SHEPHERD_") and name != "SHEPHERD_GPU_LOCK_FILE" for name in env)
    pod_dir = Path(env["HOME"])
    assert pod_dir.parent == tmp_path / "tmp"
    assert (env["INPUT_DIR"], env["OUTPUT_DIR"]) == (f"{pod_dir}/campaign", f"{pod_dir}/out")
    # The uid the campaign's setpriv gives, as root's alone; the tree the campaign never sees stays root's.
    uid = shepherd / "uid"
    assert uid.read_text() == "65534\n"
    assert stat.S_IMODE(uid.stat().st_mode) == 0o600
    calls = (tmp_path / "setpriv.log").read_text().splitlines()
    [campaign_call] = [call for call in calls if call.endswith("/campaign/entrypoint.sh")]
    for option in (
        "--reuid=65534",
        "--regid=65534",
        "--groups=65534,44",
        "--bounding-set=-all",
        "--no-new-privs",
    ):
        assert option in campaign_call.split()
    assert any(call.endswith(" id -u") and "--groups=65534,44" in call for call in calls)
    # The outputs were read through the real read_output.py, as the campaign's user, outside root's tree.
    assert sum(" -I - " in call for call in calls) == len(RETURNED)
    # A key is in no process's arguments, where any user could read it, and in no log.
    commands = [log.read_text() for log in (tmp_path / "setpriv.log", tmp_path / "env.log") if log.exists()]
    for secret in (API_KEY, SAFE_KEY):
        assert all(secret not in text for text in (*commands, ran.stdout, ran.stderr))


def test_several_campaigns_share_the_pod_and_keep_a_failing_exit(tmp_path):
    shepherd = prepare_pod(tmp_path, [{"id": "c1-0"}, {"id": "c1-1", "exit": 3}, {"id": "c1-2"}])
    ran = run_in_pod(tmp_path, shepherd)
    assert ran.returncode == 3, ran.stdout + ran.stderr
    lines = ran.stdout.splitlines()
    for index in range(3):
        assert f"{index} | campaign c1-{index} ran" in lines
        out = shepherd / "campaign/out" / str(index)
        assert returned(out) == sorted(RETURNED)
        result = json.loads((out / "result.json").read_text())
        assert result["spec"]["id"] == f"c1-{index}"
        assert Path(result["env"]["RUNTIME_DIR"]).name == "runtime"
        assert Path(result["env"]["SHEPHERD_GPU_LOCK_FILE"]).name == "gpu.lock"
    assert (shepherd / "uid").read_text() == "65534\n"


def test_a_campaign_pointing_its_output_at_roots_files_returns_none_of_them(tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    for name in RETURNED:
        (victim / name).write_text("root's\n")
    shepherd = prepare_pod(tmp_path, [{"id": "c1", "victim": str(victim)}])
    ran = run_in_pod(tmp_path, shepherd)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert returned(shepherd / "campaign/out") == []
    assert all((victim / name).read_text() == "root's\n" for name in RETURNED)


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("ignore-reuid", "uid"),
        ("two-gpus", "GPUs"),
        ("no-key", "ANTHROPIC_API_KEY"),
        ("no-container-env", "container.env"),
        ("no-spec", "spec.json"),
        ("not-root", "root"),
    ],
)
def test_a_pod_that_cannot_keep_the_campaign_in_bounds_runs_none(tmp_path, setup, message):
    shepherd = prepare_pod(tmp_path, [{"id": "c1"}], gpus=2 if setup == "two-gpus" else 1)
    (shepherd / "uid").write_text("65534\n")
    overrides = {}
    if setup == "ignore-reuid":
        (tmp_path / "ignore-reuid").touch()
    elif setup == "no-key":
        overrides["ANTHROPIC_API_KEY"] = None
    elif setup == "no-container-env":
        (shepherd / "campaign/container.env").unlink()
    elif setup == "no-spec":
        (shepherd / "campaign/spec.json").unlink()
    elif setup == "not-root":
        overrides["FAKE_UID"] = "1000"
    ran = run_in_pod(tmp_path, shepherd, **overrides)
    assert ran.returncode != 0
    assert message in ran.stdout + ran.stderr
    assert "campaign c1 ran" not in ran.stdout
    assert not (shepherd / "uid").exists()
    assert returned(shepherd / "campaign/out") == []
    assert not (tmp_path / "setpriv.log").exists() or all(
        not call.endswith("entrypoint.sh") for call in (tmp_path / "setpriv.log").read_text().splitlines()
    )
