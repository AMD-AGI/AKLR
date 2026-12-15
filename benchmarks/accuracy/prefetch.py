# SPDX-License-Identifier: MIT
"""Prepare the evaluation client before any server starts: lm-eval at its pinned commit, in a venv of its own,
and the pinned datasets, downloaded once into the work directory.

The evaluations then run with HF_DATASETS_OFFLINE and HF_HUB_OFFLINE, so lm-eval reads only what was
fetched here. The venv sees the image's packages (transformers for the model's tokenizer) but installs into
itself, so the server's environment is never changed.
"""

from __future__ import annotations

import json
import site
import subprocess
import sys
from pathlib import Path

from utils.server import execution_env

# InferenceX's constraint: keeps lm-eval from moving huggingface-hub past what transformers 5.x accepts.
CONSTRAINTS = ("huggingface-hub>=1.5,<2",)
DOWNLOAD = r"""
import json, sys
import datasets, nltk
gsm8k, essays = json.loads(sys.argv[1])
for name, repo, revision in (("main", *gsm8k), (None, *essays)):
    data = datasets.load_dataset(repo, name, revision=revision)
    print(repo, revision, {split: len(rows) for split, rows in data.items()})
if not nltk.download("punkt_tab", quiet=True):
    raise SystemExit("nltk punkt_tab download failed")
import lm_eval.tasks.ruler.prepare_niah  # noqa: F401  (wonderwords and nltk are present)
"""
VERSIONS = r"""
import importlib.metadata as m, json
print(json.dumps({name: m.version(name) for name in ("lm_eval", "datasets", "transformers")}))
"""


def run(argv: list[str], env: dict[str, str], log: Path, timeout: float) -> None:
    with log.open("a") as output:
        output.write(f"$ {' '.join(argv)}\n")
        output.flush()
        done = subprocess.run(
            argv, env=env, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, check=False
        )
    if done.returncode:
        raise RuntimeError(f"{argv[0]} {argv[1]} failed with exit code {done.returncode}; see {log}")


def client_env(work: Path) -> dict[str, str]:
    """The evaluations' environment: offline, reading the datasets and NLTK data fetched here.

    The client's HF hub cache is its own, in the work directory: the weights' cache is mounted read-only,
    and the client reads the tokenizer from the weights' snapshot path."""
    return {
        **execution_env(),
        "HF_HUB_CACHE": str(work / "hub"),
        "HF_DATASETS_CACHE": str(work / "datasets"),
        "NLTK_DATA": str(work / "nltk_data"),
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }


def image_site_packages() -> list[str]:
    """The image's own package directories. Its python may itself be a venv (sglang's /opt/venv), whose
    packages a nested --system-site-packages venv would not see: that reaches only the base interpreter's."""
    return [path for path in site.getsitepackages() if Path(path).is_dir()]


def prepare(work: Path, client: dict, suites: dict, log: Path) -> dict:
    """Install lm-eval and fetch the datasets, reusing a complete earlier setup; return the venv's python
    and the client versions.

    The venv sees the image's packages through a .pth file, after its own: lm-eval and what it pins win,
    and the rest (transformers for the tokenizer) is the image's, never changed."""
    lm_eval = client["lm_eval"]
    venv = work / f"lm-eval-{lm_eval['sha'][:12]}"
    python = venv / "bin" / "python"
    env = {**client_env(work), "HF_DATASETS_OFFLINE": "0", "HF_HUB_OFFLINE": "0"}
    image_site = image_site_packages()
    installed = json.dumps({"sha": lm_eval["sha"], "image_site": image_site})
    marker = venv / ".installed"
    if not marker.is_file() or marker.read_text().strip() != installed:
        run([sys.executable, "-m", "venv", "--clear", "--system-site-packages", str(venv)], env, log, 600)
        own = subprocess.run(
            [str(python), "-c", "import site; print(site.getsitepackages()[0])"],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        ).stdout.strip()
        Path(own, "aklr_image_site.pth").write_text("".join(f"{path}\n" for path in image_site))
        package = f"lm-eval[api,ruler] @ https://github.com/{lm_eval['repo']}/archive/{lm_eval['sha']}.tar.gz"
        run(
            [str(python), "-m", "pip", "install", "-q", "--no-cache-dir", package, *CONSTRAINTS],
            env,
            log,
            3600,
        )
        marker.write_text(installed + "\n")
    datasets = [
        [suites[name]["dataset"]["repo"], suites[name]["dataset"]["revision"]] for name in ("gsm8k", "niah")
    ]
    marker = work / "datasets" / ".fetched"
    if not marker.is_file() or json.loads(marker.read_text()) != datasets:
        (work / "datasets").mkdir(parents=True, exist_ok=True)
        run([str(python), "-c", DOWNLOAD, json.dumps(datasets)], env, log, 3600)
        marker.write_text(json.dumps(datasets))
    done = subprocess.run(
        [str(python), "-c", VERSIONS], env=env, capture_output=True, text=True, timeout=120, check=False
    )
    if done.returncode:
        with log.open("a") as output:
            output.write(done.stderr)
        raise RuntimeError(f"reading the client versions failed: {done.stderr.strip().splitlines()[-1:]}")
    return {"python": str(python), "versions": json.loads(done.stdout)}
