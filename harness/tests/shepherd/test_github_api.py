import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"


@pytest.mark.parametrize("script", ["wake.py", "safe/launcher.py", "campaign/manager.py"])
def test_a_script_runs_isolated_from_any_working_directory(tmp_path, script):
    done = subprocess.run(
        [sys.executable, "-I", "-B", str(SCRIPTS / script), "--help"],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0 and "usage:" in done.stdout, done.stderr
