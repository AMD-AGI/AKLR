import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"


@pytest.mark.parametrize("script", ["wake_preflight.py", "safe/workload.py", "campaign/manager.py"])
def test_script_runs_isolated_from_any_directory(tmp_path, script):
    process_result = subprocess.run(
        [sys.executable, "-I", "-B", str(SCRIPTS / script), "--help"],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process_result.returncode == 0 and "usage:" in process_result.stdout, process_result.stderr
