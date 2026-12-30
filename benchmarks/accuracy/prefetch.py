# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Prepare the evaluation client before any server starts: lm-eval at its pinned commit with the pinned
packages NIAH's generator uses, in a venv of its own, and the pinned datasets and punkt_tab, downloaded once
into a directory of the work directory that holds only those pins.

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

from utils.files import sha256_json
from utils.server import execution_env

# InferenceX's constraint: keeps lm-eval from moving huggingface-hub past what transformers 5.x accepts.
CONSTRAINTS = ("huggingface-hub>=1.5,<2",)
# Each suite's dataset and the configuration its loader names.
DATASETS = (("gsm8k", "main"), ("niah", None))
DOWNLOAD = r"""
import hashlib, io, json, os, sys, urllib.request, zipfile
import datasets
pins = json.loads(sys.argv[1])
for name, repo, revision in pins["datasets"]:
    data = datasets.load_dataset(repo, name, revision=revision)
    print(repo, revision, {split: len(rows) for split, rows in data.items()})
with urllib.request.urlopen(pins["punkt_tab"]["url"], timeout=600) as response:
    archive = response.read()
if hashlib.sha256(archive).hexdigest() != pins["punkt_tab"]["sha256"]:
    raise SystemExit("punkt_tab.zip does not match its pinned sha256")
nltk_data = os.environ["NLTK_DATA"]
zipfile.ZipFile(io.BytesIO(archive)).extractall(os.path.join(nltk_data, "tokenizers"))
# nltk reads no data another account could write, whatever the umask made of it.
for root, _, files in os.walk(nltk_data):
    for path in (root, *(os.path.join(root, name) for name in files)):
        os.chmod(path, os.stat(path).st_mode & ~0o022)
import nltk
nltk.data.find("tokenizers/punkt_tab/english/")
import lm_eval.tasks.ruler.prepare_niah  # noqa: F401  (finds punkt_tab here, so downloads nothing)
"""
VERSIONS = r"""
import importlib.metadata as m, json
names = ("lm_eval", "datasets", "transformers", "wonderwords", "nltk")
print(json.dumps({name: m.version(name) for name in names}))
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


def data_pins(client: dict, suites: dict) -> dict:
    """The data the evaluations read: each suite's dataset and nltk_data's punkt_tab."""
    nltk_data = client["nltk_data"]
    return {
        "datasets": [
            [name, suites[suite]["dataset"]["repo"], suites[suite]["dataset"]["revision"]]
            for suite, name in DATASETS
        ],
        "punkt_tab": {
            "url": (
                f"https://raw.githubusercontent.com/{nltk_data['repo']}/{nltk_data['sha']}"
                "/packages/tokenizers/punkt_tab.zip"
            ),
            "sha256": nltk_data["punkt_tab_sha256"],
        },
    }


def data_dir(work: Path, client: dict, suites: dict) -> Path:
    """The caches of one set of data pins. Offline, datasets loads a dataset's latest cached revision
    whatever revision it is asked for, so no other pins' data may be cached beside them."""
    return work / "data" / sha256_json(data_pins(client, suites))[:16]


def client_env(data: Path) -> dict[str, str]:
    """The evaluations' environment: offline, reading the datasets and NLTK data fetched into data.

    The client's HF hub cache is its own, in the work directory: the weights' cache is mounted read-only,
    and the client reads the tokenizer from the weights' snapshot path."""
    return {
        **execution_env(),
        "HF_HUB_CACHE": str(data / "hub"),
        "HF_DATASETS_CACHE": str(data / "datasets"),
        "NLTK_DATA": str(data / "nltk_data"),
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }


def image_site_packages() -> list[str]:
    """The image's own package directories. Its python may itself be a venv (sglang's /opt/venv), whose
    packages a nested --system-site-packages venv would not see: that reaches only the base interpreter's."""
    return [path for path in site.getsitepackages() if Path(path).is_dir()]


def prepare(work: Path, client: dict, suites: dict, log: Path) -> dict:
    """Install lm-eval and fetch the datasets, reusing a complete earlier setup; return the venv's python,
    the evaluations' environment and the client versions.

    The venv sees the image's packages through a .pth file, after its own: lm-eval and what it pins win,
    and the rest (transformers for the tokenizer) is the image's, never changed."""
    lm_eval = client["lm_eval"]
    venv = work / f"lm-eval-{lm_eval['sha'][:12]}"
    python = venv / "bin" / "python"
    data = data_dir(work, client, suites)
    env = {**client_env(data), "HF_DATASETS_OFFLINE": "0", "HF_HUB_OFFLINE": "0"}
    image_site = image_site_packages()
    packages = client["packages"]
    installed = json.dumps({"sha": lm_eval["sha"], "packages": packages, "image_site": image_site})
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
            [str(python), "-m", "pip", "install", "-q", "--no-cache-dir", package, *packages, *CONSTRAINTS],
            env,
            log,
            3600,
        )
        marker.write_text(installed + "\n")
    pins = data_pins(client, suites)
    marker = data / ".fetched"
    if not marker.is_file() or json.loads(marker.read_text()) != pins:
        data.mkdir(parents=True, exist_ok=True)
        run([str(python), "-c", DOWNLOAD, json.dumps(pins)], env, log, 3600)
        marker.write_text(json.dumps(pins))
    done = subprocess.run(
        [str(python), "-c", VERSIONS], env=env, capture_output=True, text=True, timeout=120, check=False
    )
    if done.returncode:
        with log.open("a") as output:
            output.write(done.stderr)
        raise RuntimeError(f"reading the client versions failed: {done.stderr.strip().splitlines()[-1:]}")
    return {"python": str(python), "env": client_env(data), "versions": json.loads(done.stdout)}
