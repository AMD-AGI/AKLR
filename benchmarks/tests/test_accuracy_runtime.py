# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The runtime: its phases and AKLR switches, rebuilding a stale reference, and the GSM8K and NIAH suites it
runs (lm-eval command lines, task files, result parsing and NIAH concurrency), and the sweep's summary of
its results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from accuracy.model_config import group_path, load_config
from accuracy.runtime import pending_results, rebuild_stale_reference, switches
from accuracy.suites import gsm8k, niah
from accuracy.sweep import summarize
from accuracy_results import GROUP, REFERENCE, make_plan, results_with
from utils.files import read_json

SUITES = load_config()["suites"]


def lm_eval_results(out: Path, results: dict, samples: dict) -> None:
    path = out / "served-model" / "results_2026-12-02T08-00-00.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "results": results,
                "n-samples": {k: {"original": v, "effective": v} for k, v in samples.items()},
            }
        )
    )


@pytest.fixture
def planned(tmp_path):
    make_plan(tmp_path / "plan")
    return tmp_path


def test_phases_switch_aklr_off_for_the_reference_and_on_for_daily(planned):
    planned_group = read_json(planned / "plan" / group_path(*GROUP) / "plan.json")
    results = pending_results(planned_group, {"id": "7"})
    assert list(results["phases"]) == ["reference", "daily"]
    assert results["phases"]["reference"]["switches"] == switches("sglang", "disabled")
    assert switches("sglang", "disabled") == {
        "AKLR_PLUGIN": "0",
        "AKLR_PLUGIN_SGLANG": "0",
        "AKLR_PLUGIN_AITER": "0",
    }
    assert results["phases"]["daily"]["repeats"] == 1 and results["phases"]["reference"]["repeats"] == 3


@pytest.mark.parametrize(
    ("mode", "reference", "rebuilt"),
    [
        ("auto", {"weights": {"repo": "r", "revision": "a" * 40}}, False),
        ("auto", {"weights": {"repo": "r", "revision": "b" * 40}}, True),
        ("auto", {"key": "published before revisions were recorded"}, True),
        ("daily", {"weights": {"repo": "r", "revision": "b" * 40}}, False),
    ],
    ids=["same-revision", "other-revision", "unrecorded", "daily-never-builds"],
)
def test_mode_auto_rebuilds_a_reference_served_on_other_weights(planned, mode, reference, rebuilt):
    """The hub cache holds one unpinned copy of the weights; a reference on another copy judges nothing."""
    group = read_json(planned / "plan" / group_path(*GROUP) / "plan.json")
    group.update(mode=mode, reference=reference, phases=[{"name": "daily", "mode": "enabled", "repeats": 1}])
    results = pending_results(group, {"id": "7"})
    rebuild_stale_reference(group, results, "a" * 40)
    expected = ["reference", "daily"] if rebuilt else ["daily"]
    assert [phase["name"] for phase in group["phases"]] == expected and list(results["phases"]) == expected
    if rebuilt:
        assert results["phases"]["reference"]["repeats"] == 3
        assert results["phases"]["reference"]["switches"] == switches("sglang", "disabled")


def test_niah_concurrency_follows_the_kv_capacity():
    suite = SUITES["niah"]
    assert niah.concurrency(4_000_000, 131072, suite) == 8
    assert niah.concurrency(1_000_000, 131072, suite) == 6
    assert niah.concurrency(100_000, 131072, suite) == 1
    assert niah.concurrency(None, 8192, suite) == 1


def test_kv_capacity_is_read_from_either_framework_log():
    assert niah.kv_tokens("x max_total_num_tokens=4602880, chunked_prefill_size=4096", "sglang") == 4602880
    log = "GPU KV cache size: 5,000,000 tokens\nGPU KV cache size: 6,500,000 tokens"
    assert niah.kv_tokens(log, "vllm") == 11_500_000
    assert niah.kv_tokens("nothing", "vllm") is None


def test_gsm8k_runs_inferencex_task_on_the_pinned_dataset_through_chat_completions(tmp_path):
    inferencex = tmp_path / "infx"
    (inferencex / gsm8k.TASK_FILE).parent.mkdir(parents=True)
    (inferencex / gsm8k.TASK_FILE).write_text(
        "task: gsm8k\ndataset_path: elsewhere/gsm8k\ndataset_name: main\n"
    )
    task = gsm8k.write_task(inferencex, tmp_path / "tasks", SUITES["gsm8k"])
    assert yaml.safe_load(task.read_text()) == {
        "task": "gsm8k",
        "dataset_path": "openai/gsm8k",
        "dataset_name": "main",
        "dataset_kwargs": {"revision": SUITES["gsm8k"]["dataset"]["revision"]},
    }
    argv = gsm8k.argv("py", "http://h:1", "zai/GLM", task, 48, 131072, tmp_path / "out", SUITES["gsm8k"])
    assert argv[:5] == ["py", "-m", "lm_eval", "--model", "local-chat-completions"]
    assert argv[argv.index("--tasks") + 1] == str(task)
    args = argv[argv.index("--model_args") + 1]
    assert "base_url=http://h:1/v1/chat/completions" in args and "num_concurrent=48" in args
    assert argv[argv.index("--gen_kwargs") + 1] == "max_tokens=16384,temperature=0"
    assert argv[argv.index("--num_fewshot") + 1] == "5"


def test_gsm8k_scores_the_judged_filter_and_needs_every_question(tmp_path):
    lm_eval_results(
        tmp_path,
        {"gsm8k": {"exact_match,strict-match": 0.9613, "exact_match,flexible-extract": 0.9651}},
        {"gsm8k": 1319},
    )
    assert gsm8k.parse(tmp_path, SUITES["gsm8k"]) == {
        "score": 96.13,
        "other": {"flexible-extract": 96.51},
        "samples": 1319,
    }
    short = tmp_path / "short"
    lm_eval_results(
        short,
        {"gsm8k": {"exact_match,strict-match": 1.0, "exact_match,flexible-extract": 1.0}},
        {"gsm8k": 10},
    )
    with pytest.raises(ValueError, match="10 of 1319"):
        gsm8k.parse(short, SUITES["gsm8k"])


class Loader(yaml.SafeLoader):
    pass


Loader.add_constructor("!function", lambda loader, node: f"!function {loader.construct_scalar(node)}")


def test_niah_tasks_declare_only_their_length(tmp_path):
    directory = niah.write_tasks(tmp_path, SUITES["niah"], 32768)
    assert (directory / "aklr_ruler.py").is_file()
    tasks = sorted(path.name for path in directory.glob("*.yaml"))
    assert tasks == ["aklr_niah_multikey_2.yaml", "aklr_niah_multivalue.yaml", "aklr_niah_single_2.yaml"]
    task = yaml.load((directory / "aklr_niah_single_2.yaml").read_text(), Loader=Loader)
    assert task["task"] == "aklr_niah_single_2"
    assert task["custom_dataset"] == "!function aklr_ruler.niah_single_2"
    assert [m["metric"] for m in task["metric_list"]] == ["32768"]
    assert task["doc_to_text"] == "{{input}}" and task["generation_kwargs"]["max_gen_toks"] == 128
    argv = niah.argv(
        "py", "http://h:1", "m", "/hub/m", 6, 131072, directory, 32768, tmp_path / "out", SUITES["niah"]
    )
    # lm-eval's --tasks takes one name per argument (nargs="*"); a comma-joined value is one unknown task.
    start = argv.index("--tasks") + 1
    assert argv[start : start + 4] == [
        "aklr_niah_single_2",
        "aklr_niah_multikey_2",
        "aklr_niah_multivalue",
        "--metadata",
    ]
    assert json.loads(argv[argv.index("--metadata") + 1]) == {
        "max_seq_lengths": [32768],
        "num_samples": 100,
        "haystack_repo": "baber/paul_graham_essays",
        "haystack_revision": SUITES["niah"]["dataset"]["revision"],
    }
    assert "base_url=http://h:1/v1/completions" in argv[argv.index("--model_args") + 1]


def test_niah_score_is_the_mean_of_its_tasks(tmp_path):
    names = [f"aklr_{task}" for task in SUITES["niah"]["tasks"]]
    lm_eval_results(
        tmp_path,
        {name: {"8192,none": value} for name, value in zip(names, (1.0, 0.97, 0.94))},
        dict.fromkeys(names, 100),
    )
    parsed = niah.parse(tmp_path, SUITES["niah"], 8192)
    assert parsed["score"] == pytest.approx(97.0)
    assert parsed["tasks"]["niah_multikey_2"] == 97.0 and parsed["samples"] == 300


def test_the_client_keeps_its_data_in_a_work_directory_of_its_own_pins(tmp_path):
    """The weights' hub cache is mounted read-only; datasets fetched by the client must not go there. Offline,
    datasets loads the latest cached revision whatever revision it is asked for: another pin's data never
    shares the directory."""
    from accuracy import prefetch

    client = load_config()["client"]
    data = prefetch.data_dir(tmp_path, client, SUITES)
    env = prefetch.client_env(data)
    assert data.parent == tmp_path / "data"
    assert env["HF_HUB_CACHE"] == str(data / "hub") and env["HF_DATASETS_CACHE"] == str(data / "datasets")
    assert env["NLTK_DATA"] == str(data / "nltk_data")
    assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == "1"
    moved = {
        **SUITES,
        "niah": {**SUITES["niah"], "dataset": {**SUITES["niah"]["dataset"], "revision": "0" * 40}},
    }
    assert prefetch.data_dir(tmp_path, client, moved) != data
    unpinned = {**client, "nltk_data": {**client["nltk_data"], "sha": "1" * 40}}
    assert prefetch.data_dir(tmp_path, unpinned, SUITES) != data


def test_the_reports_keep_lm_eval_results_but_not_its_samples(tmp_path):
    """Per-sample logs hold every NIAH prompt, hundreds of MB, so they stay in the work directory; the reports
    keep only lm-eval's results, which come back in the uploaded results artifact."""
    from accuracy.runtime import keep_results

    raw, kept = tmp_path / "work", tmp_path / "reports"
    lm_eval_results(raw, {"niah_single_2": {"8192,none": 1.0}}, {"niah_single_2": 100})
    (raw / "served-model" / "samples_niah_single_2_2026-12-02T08-00-00.jsonl").write_text("{}\n")
    keep_results(raw, kept)
    assert [path.name for path in kept.rglob("*") if path.is_file()] == ["results_2026-12-02T08-00-00.json"]


def test_sweep_summary_counts_each_phase(planned, capsys):
    results_with(planned, reference=REFERENCE, daily=(None, [99.0, 97.0, 93.0]))
    out = planned / "results" / group_path(*GROUP)
    assert summarize(out, 0) == 0
    text = capsys.readouterr().out
    assert "Partial success" in text
    assert (
        "| reference | AKLR disabled | 12 | 0 | 0 |" in text
        and "| daily | AKLR enabled | 3 | 1 | 0 |" in text
    )
