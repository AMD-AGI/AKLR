import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
SCRIPTS = REPOSITORY / "harness/automations/shepherd/scripts"
RETURNED = ("result.json", "changes.patch", "log_tail.txt")
API_KEY, SAFE_KEY = "sk-anthropic-must-not-be-logged", "safe-user-key-must-not-leak"
MAIN_SHA = "0123456789abcdef0123456789abcdef01234567"
SCHEMA = "aklr/ops/toy/impls/toy/toy.json"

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

ENTRYPOINT = """\
#!/usr/bin/env bash
calls=${HOME%/*}/calls.log
if [[ ${1:-} == bootstrap ]]; then
  echo "start bootstrap $TIMEOUT_MINUTES $(date +%s%N)" >> "$calls"
  sleep 0.2
  echo "end bootstrap $TIMEOUT_MINUTES $(date +%s%N)" >> "$calls"
  code=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("bootstrap_exit", 0))' "$INPUT_DIR/spec.json")
  ((code)) && echo "bootstrap said $ANTHROPIC_API_KEY"
  exit "$code"
fi
read -r id code < <(python3 -c 'import json, sys; s = json.load(open(sys.argv[1])); print(s["id"], s.get("exit", 0))' "$INPUT_DIR/spec.json")
echo "start $id $TIMEOUT_MINUTES $(date +%s%N)" >> "$calls"
pids=${HOME%/*}/pids
for pid in $(cut -d' ' -f1 "$pids" 2> /dev/null); do
  [[ -e /proc/$pid ]] && grep -q "^$pid $(cut -d' ' -f22 /proc/$pid/stat)$" "$pids" && echo "$id saw $pid" >> "${HOME%/*}/seen"
done
case $id in
  *leave*)
    record() { echo "$1 $(cut -d' ' -f22 /proc/$1/stat)" >> "$pids"; }
    export INNER=$pids.inner
    timeout -k 0.3 0.5 bash -c 'timeout 60 bash -c "trap \\"\\" TERM; sleep 60 & echo \\$! > \\"\\$INNER\\"; wait"' &
    nested=$!
    setsid bash -c 'sleep 60' &
    record $!
    setsid bash -c 'sleep 60' > /dev/null 2>&1 < /dev/null &
    record $!
    wait "$nested"
    record "$(cat "$pids.inner")"
    ;;
  *orphan*)
    mapfile -d '' argv < "/proc/$PPID/cmdline"
    [[ ${argv[3]:-} == */scripts/campaign/runtime/reap.py ]] && kill -KILL "$PPID"
    ;;
esac
sleep 0.2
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
echo "end $id $TIMEOUT_MINUTES $(date +%s%N)" >> "$calls"
echo "campaign $id ran"
exit "$code"
"""


def prepare_pod(tmp_path, specs, gpus=1, timeout_minutes=300):
    shepherd = tmp_path / "root/shepherd"
    shutil.copytree(SCRIPTS, shepherd / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (shepherd / "scripts/campaign/runtime/entrypoint.sh").write_text(ENTRYPOINT)
    campaign = shepherd / "campaign"
    campaign.mkdir()
    (campaign / "container.env").write_text(
        f"MAIN_SHA={MAIN_SHA}\nEFFORT=high\nTIMEOUT_MINUTES={timeout_minutes}\n"
    )
    for index, spec in enumerate(specs):
        folder = campaign / str(index) if len(specs) > 1 else campaign
        folder.mkdir(exist_ok=True)
        (folder / "spec.json").write_text(json.dumps({"target": {"schema": SCHEMA}, **spec}))
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, body in STUBS.items():
        (stubs / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (stubs / name).chmod(0o755)
    (tmp_path / "gpus").write_text(str(gpus))
    (tmp_path / "root-only").write_text(str(shepherd))
    (tmp_path / "tmp").mkdir()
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
        ["bash", str(shepherd / "scripts/campaign/run_in_pod.sh")],
        cwd=shepherd,
        env={name: value for name, value in env.items() if value is not None},
        capture_output=True,
        text=True,
        timeout=120,
    )


def returned(directory):
    return sorted(path.name for path in directory.iterdir()) if directory.exists() else []


def read_calls(tmp_path):
    [log] = (tmp_path / "tmp").glob("*/calls.log")
    calls = {}
    for line in log.read_text().splitlines():
        edge, name, minutes, nanoseconds = line.split()
        calls.setdefault(name, {"minutes": int(minutes)})[edge] = int(nanoseconds)
    return calls


def test_campaign_runs_as_nobody_with_allowed_env(tmp_path):
    shepherd = prepare_pod(tmp_path, [{"id": "c1"}])
    ran = run_in_pod(tmp_path, shepherd)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "campaign c1 ran" in ran.stdout.splitlines()
    out = shepherd / "campaign/out"
    assert returned(out) == sorted(RETURNED)
    env = json.loads((out / "result.json").read_text())["env"]
    assert env["ROCM_PATH"] == "/opt/rocm" and env["LD_LIBRARY_PATH"] == "/opt/rocm/lib"
    assert env["HSA_FORCE_FINE_GRAIN_PCIE"] == "1" and env["HIP_VISIBLE_DEVICES"] == "0"
    assert env["ANTHROPIC_API_KEY"] == API_KEY and env["ANTHROPIC_BASE_URL"] == "https://llm.example"
    assert env["MAIN_SHA"] == MAIN_SHA and env["EFFORT"] == "high" and env["FAKE_UID"] == "65534"
    leaked = ("USER_APIKEY", "HF_TOKEN", "AITER_API_KEY", "LD_PRELOAD", "GITHUB_TOKEN", "TMPDIR")
    assert [name for name in leaked if name in env] == []
    assert not any(name.startswith("SHEPHERD_") for name in env)
    assert env["TIMEOUT_MINUTES"] in ("299", "300") and "RUNTIME_DIR" not in env
    pod_dir = Path(env["HOME"])
    assert pod_dir.parent == tmp_path / "tmp"
    assert (tmp_path / "tmp/calls.log").read_text().split()[::4] == ["start", "end"]
    assert (env["INPUT_DIR"], env["OUTPUT_DIR"]) == (f"{pod_dir}/campaign", f"{pod_dir}/out")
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
    assert sum(" -I - " in call for call in calls) == len(RETURNED)
    commands = [log.read_text() for log in (tmp_path / "setpriv.log", tmp_path / "env.log") if log.exists()]
    for secret in (API_KEY, SAFE_KEY):
        assert all(secret not in text for text in (*commands, ran.stdout, ran.stderr))


def test_shared_pod_keeps_failing_exit_code(tmp_path):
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
        assert not any(name.startswith("SHEPHERD_") for name in result["env"])
    assert (shepherd / "uid").read_text() == "65534\n"


def test_shared_pod_installs_first_then_runs_campaigns_one_at_a_time(tmp_path):
    shepherd = prepare_pod(tmp_path, [{"id": f"c1-{n}"} for n in range(3)])
    ran = run_in_pod(tmp_path, shepherd)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    calls = read_calls(tmp_path)
    order = sorted(calls, key=lambda name: calls[name]["start"])
    assert order == ["bootstrap", "c1-0", "c1-1", "c1-2"]
    for earlier, later in zip(order, order[1:]):
        assert calls[earlier]["end"] <= calls[later]["start"]
    assert 299 <= calls["bootstrap"]["minutes"] <= 300
    for index, (low, high) in enumerate([(99, 100), (149, 150), (298, 300)]):
        assert low <= calls[f"c1-{index}"]["minutes"] <= high
    for secret in (API_KEY, SAFE_KEY):
        assert secret not in (tmp_path / "setpriv.log").read_text() + ran.stdout + ran.stderr


def read_unstarted(out):
    assert returned(out) == sorted(RETURNED)
    result = json.loads((out / "result.json").read_text())
    assert result["stage"] == "started" and result["target"] == {"schema": SCHEMA}
    assert result["start"] == MAIN_SHA and (out / "changes.patch").read_text() == ""
    empty = {"ended": None, "head": None, "changed_files": [], "validate_tail": None, "stress_tail": None}
    empty |= {
        "knowledge_commit": None,
        "report": None,
        "checks": dict.fromkeys(("export-check", "validate", "stress")),
    }
    assert {name: result[name] for name in empty} == empty
    return result["id"], (out / "log_tail.txt").read_text()


def test_shared_pod_whose_install_failed_starts_no_campaign_and_says_why(tmp_path):
    specs = [{"id": "c1-0", "bootstrap_exit": 4}, {"id": "c1-1"}]
    shepherd = prepare_pod(tmp_path, specs)
    ran = run_in_pod(tmp_path, shepherd)
    assert ran.returncode == 4, ran.stdout + ran.stderr
    assert list(read_calls(tmp_path)) == ["bootstrap"]
    for index in range(2):
        campaign_id, log_tail = read_unstarted(shepherd / "campaign/out" / str(index))
        assert campaign_id == f"c1-{index}" and "shared install failed" in log_tail
        assert "bootstrap said [redacted]" in log_tail and API_KEY not in log_tail
    assert API_KEY not in ran.stdout + ran.stderr


def test_shared_pod_out_of_time_starts_no_campaign(tmp_path):
    shepherd = prepare_pod(tmp_path, [{"id": f"c1-{n}"} for n in range(3)], timeout_minutes=1)
    ran = run_in_pod(tmp_path, shepherd)
    assert ran.returncode != 0, ran.stdout + ran.stderr
    assert set(read_calls(tmp_path) if list((tmp_path / "tmp").glob("*/calls.log")) else {}) <= {"bootstrap"}
    for index in range(3):
        _, log_tail = read_unstarted(shepherd / "campaign/out" / str(index))
        assert "time" in log_tail


def test_campaign_processes_end_before_the_next_campaign_starts(tmp_path):
    shepherd = prepare_pod(tmp_path, [{"id": "c1-leave"}, {"id": "c1-next"}])
    started = time.monotonic()
    ran = run_in_pod(tmp_path, shepherd)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert time.monotonic() - started < 30
    [pod_dir] = (tmp_path / "tmp").glob("shepherd-campaign.*")
    pids = (pod_dir / "pids").read_text().splitlines()
    assert len(pids) == 3 and not (pod_dir / "seen").exists()
    for line in pids:
        pid, started_at = line.split()
        stat = Path(f"/proc/{pid}/stat")
        assert not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[19] != started_at


def test_campaign_whose_supervisor_died_stops_the_pod(tmp_path):
    shepherd = prepare_pod(tmp_path, [{"id": "c1-orphan"}, {"id": "c1-next"}])
    ran = run_in_pod(tmp_path, shepherd)
    assert ran.returncode != 0, ran.stdout + ran.stderr
    assert "c1-next" not in read_calls(tmp_path)
    campaign_id, log_tail = read_unstarted(shepherd / "campaign/out/1")
    assert campaign_id == "c1-next" and "could not be shown to have ended" in log_tail


def test_symlinked_output_returns_no_root_files(tmp_path):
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
def test_unsafe_pod_runs_no_campaign(tmp_path, setup, message):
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
