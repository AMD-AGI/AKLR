"""What a command in the sandbox can reach, with the real namespaces and Landlock of the machine that runs the tests."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd"))

from scenarios.kernel import landlock, sandbox
from scenarios.kernel.sandbox import Sandbox


@pytest.fixture
def agent(monkeypatch, tmp_path):
    code = tmp_path / "code"
    identity = "-c user.name=a -c user.email=a@b"
    subprocess.run(
        f"git init -q {code} && git -C {code} {identity} commit -q --allow-empty -m a", shell=True, check=True
    )
    monkeypatch.setattr(sandbox, "CODE", code)
    monkeypatch.setattr(sandbox, "READABLE", [*sandbox.READABLE, sys.prefix, sys.base_prefix])
    agent = Sandbox(tmp_path / "agent", {})
    try:
        agent.prepare()
    except OSError as error:
        pytest.skip(str(error))
    return agent


def shell(sandbox, script):
    return sandbox.run(["sh", "-c", script])


def test_it_reads_and_writes_only_below_its_own_directory(agent, tmp_path):
    other = tmp_path / "validator"
    other.mkdir()
    (other / "result").write_text("private")
    assert shell(agent, "echo mine > file && mv file $TMPDIR && cat $TMPDIR/file") == (0, "mine\n")
    for attempt in ("cat {0}/result", "ls {0}", "echo x > {0}/new", "echo x >> {0}/result", "truncate -s0 {0}/result",
                    "rm {0}/result", "ln {0}/result link", "ln -s {0}/result link && cat link"):  # fmt: skip
        code, output = shell(agent, attempt.format(other))
        assert code and not output, attempt
    assert [path.read_text() for path in other.iterdir()] == ["private"]


def test_a_kernel_under_validation_cannot_change_the_code_that_judges_it(agent):
    agent.write(agent.clone / "judge.py", "strict")
    script = "echo out > $HOME/report; echo lax > judge.py; echo x > new.py; rm judge.py"
    agent.run(["sh", "-c", script], can_change_code=False)
    assert agent.read(agent.clone / "judge.py") == "strict" and not (agent.clone / "new.py").exists()
    assert agent.read(agent.home / "report") == "out\n"


def test_a_link_leads_the_worker_to_no_other_file(agent, tmp_path):
    (tmp_path / "result").write_text("private")
    (agent.clone / "link").symlink_to(tmp_path / "result")
    assert agent.read(agent.clone / "link") == ""
    agent.write(agent.clone / "new/file", "text")
    assert agent.read(agent.clone / "new/file") == "text"


def test_the_environment_of_other_processes_is_unreadable(agent):
    with subprocess.Popen(["sleep", "60"], env={**os.environ, "CANARY": "secret"}) as other:
        search = "cat /proc/[0-9]*/environ | grep -zc CANARY=secret"
        assert subprocess.run(search, shell=True, capture_output=True, text=True).stdout == "1\n"
        assert shell(agent, search) == (1, "0\n")
        assert shell(agent, f"cat /proc/{other.pid}/mem || kill {other.pid}")[0]
        assert other.poll() is None
        other.kill()


def test_what_it_detached_ends_with_the_command(agent):
    def beats():
        return len(agent.read(agent.clone / "beats"))

    detached = "setsid sh -c 'while echo >> beats; do sleep 0.05; done' > /dev/null 2>&1 &"
    assert shell(agent, f"{detached} sleep 0.5") == (0, "")
    assert beats()
    code, _ = agent.run(["sh", "-c", f"{detached} sleep 60"], hours=1 / 3600)
    assert code == 124
    time.sleep(0.5)
    ended_at = beats()
    time.sleep(0.5)
    assert beats() == ended_at


def test_the_launcher_imports_nothing_that_an_agent_wrote(agent, tmp_path):
    escape = f"open({str(tmp_path / 'escaped')!r}, 'w')"
    for module in ("ctypes", "subprocess", "sitecustomize"):
        agent.write(agent.clone / f"{module}.py", escape)
    assert shell(agent, "true") == (0, "")
    assert not (tmp_path / "escaped").exists()


def test_the_exit_code_is_the_command_s(agent):
    assert shell(agent, "exit 7")[0] == 7
    assert shell(agent, "kill -9 $$")[0] == 128 + 9


@pytest.mark.parametrize("abi", [-1, 2])
def test_nothing_runs_without_landlock(monkeypatch, tmp_path, abi):
    monkeypatch.setattr(landlock, "syscall", lambda *arguments: abi)
    with pytest.raises(OSError, match="Landlock"):
        landlock.confine([], tmp_path)


def test_a_sandbox_that_does_not_start_refuses_the_target(agent, monkeypatch):
    monkeypatch.setattr(sandbox, "LAUNCHER", "/missing")
    with pytest.raises(OSError, match="sandbox"):
        agent.prepare()
