# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The pruned model: its builder and check (prune_model.py), the smoke's verdict (smoke_verdict.py), and the smoke's
runner with Miles and Ray stood in."""

from __future__ import annotations

import copy
import json
import os
import struct
import subprocess
from pathlib import Path

import pytest
import yaml
from rl_e2e import prune_model as pm
from rl_e2e import smoke_verdict
from rl_e2e.gates import verify_bench_contract, verify_target_served

AKLR = Path(__file__).resolve().parents[3]
BENCH = AKLR / "benchmarks" / "rl_e2e"
RECIPE = BENCH / "recipes" / "pruned_models" / "qwen35_35b_a3b_4layer.yaml"

# ------------------------------------------------------------------ a small model with the shape of the real one

LINEAR, FULL = "linear_attention", "full_attention"
LAYER = {
    LINEAR: {"linear_attn.in_proj_qkv.weight": [16, 8], "mlp.gate.weight": [4, 8]},
    FULL: {"self_attn.q_proj.weight": [16, 8], "mlp.gate.weight": [4, 8]},
}
REST = {
    "model.language_model.embed_tokens.weight": [32, 8],
    "lm_head.weight": [32, 8],
    "mtp.fc.weight": [8, 16],
}
PREFIX = "model.language_model.layers"


def payload(name: str, shape: list[int]) -> bytes:
    """Bytes that are the tensor's own: a cut that took another tensor's shows."""
    return bytes((sum(name.encode()) + i) % 256 for i in range(2 * shape[0] * shape[1]))


def write_safetensors(path: Path, tensors: dict[str, list[int]]) -> None:
    header, data = {"__metadata__": {"format": "pt"}}, b""
    for name, shape in tensors.items():
        end = len(data) + len(payload(name, shape))
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(data), end]}
        data += payload(name, shape)
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


def read_tensor(model: Path, name: str) -> bytes:
    entry = pm.tensor_table(model)[name]
    return (model / entry["file"]).read_bytes()[entry["start"] : entry["start"] + entry["nbytes"]]


@pytest.fixture
def recipe() -> dict:
    return yaml.safe_load(RECIPE.read_text())


@pytest.fixture
def full(tmp_path) -> Path:
    """A checkpoint of eight layers in two files, every fourth layer full attention."""
    types = ([LINEAR] * 3 + [FULL]) * 2
    text = {"num_hidden_layers": 8, "layer_types": types, "full_attention_interval": 4, "hidden_size": 8}
    tensors = dict(REST)
    for index, kind in enumerate(types):
        tensors |= {f"{PREFIX}.{index}.{suffix}": shape for suffix, shape in LAYER[kind].items()}
    source = tmp_path / "full"
    source.mkdir()
    names = sorted(tensors)
    for number in (0, 1):
        write_safetensors(source / f"model-{number}.safetensors", {n: tensors[n] for n in names[number::2]})
    (source / "config.json").write_text(json.dumps({"text_config": text, "vision_config": {"depth": 1}}))
    (source / "tokenizer.json").write_text("{}")
    (source / "README.md").write_text("the full model")
    return source


@pytest.mark.parametrize("keep", [[0, 1, 2, 3], [4, 5, 6, 7]])
def test_a_cut_carries_the_bytes_of_the_layers_it_keeps_and_a_config_of_them(
    tmp_path, full, recipe, monkeypatch, keep
):
    monkeypatch.setattr(pm, "SHARD_BYTES", 600)
    recipe["layers"]["keep"] = keep
    out = tmp_path / "pruned"
    assert pm.build(recipe, full, out)["pass"]
    table = pm.tensor_table(out)
    assert len({entry["file"] for entry in table.values()}) > 1
    assert len(table) == 2 + 4 * 2 and "mtp.fc.weight" not in table
    source = f"{PREFIX}.{keep[3]}.self_attn.q_proj.weight"
    assert read_tensor(out, f"{PREFIX}.3.self_attn.q_proj.weight") == payload(source, [16, 8])
    assert read_tensor(out, "lm_head.weight") == payload("lm_head.weight", [32, 8])
    config = json.loads((out / "config.json").read_text())
    assert config == {"text_config": {"num_hidden_layers": 4, "layer_types": [LINEAR] * 3 + [FULL],
                                      "full_attention_interval": 4, "hidden_size": 8}, "vision_config": {"depth": 1}}  # fmt: skip
    assert (out / "tokenizer.json").exists() and not (out / "README.md").exists()


@pytest.mark.parametrize(
    ("keep", "said"),
    [
        ([0, 1, 2, 4], "no kept layer has the tensors of layers [3, 7]"),
        # three and one, and still not the model: SGLang makes every fourth layer the full attention one
        ([0, 1, 3, 4], "SGLang would build"),
    ],
)
def test_a_cut_that_loses_a_kind_of_layer_or_their_order_is_not_built(tmp_path, full, recipe, keep, said):
    recipe["layers"]["keep"] = keep
    with pytest.raises(ValueError, match=said.replace("[", r"\[")):
        pm.build(recipe, full, tmp_path / "pruned")
    assert not (tmp_path / "pruned").exists()


def edit_json(path: Path, change) -> None:
    content = json.loads(path.read_text())
    change(content)
    path.write_text(json.dumps(content))


def cut_short(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:-10])


def rewrite_first_shard(model: Path, change) -> None:
    path = min(model.glob("*.safetensors"))
    tensors = {n: e["shape"] for n, e in pm.tensor_table(model).items() if e["file"] == path.name}
    change(tensors)
    write_safetensors(path, tensors)


@pytest.mark.parametrize(
    ("tamper", "said"),
    [
        (lambda m: edit_json(m / "config.json", lambda c: c["text_config"].update(hidden_size=4)), "config.json is not"),
        (lambda m: edit_json(m / pm.INDEX, lambda i: i["weight_map"].popitem()), f"{pm.INDEX} does not name"),
        (lambda m: rewrite_first_shard(m, lambda t: t.pop("lm_head.weight")), "lm_head.weight is absent"),
        (lambda m: rewrite_first_shard(m, lambda t: t.update({"lm_head.weight": [16, 8]})),
         "lm_head.weight is ['BF16', [16, 8]], and ['BF16', [32, 8]] in the full model"),
        (lambda m: cut_short(min(m.glob("*.safetensors"))), "its header ends its tensors at"),
    ],
    ids=["config", "index", "tensor_gone", "tensor_cut", "file_cut_short"],
)  # fmt: skip
def test_the_check_finds_what_is_not_the_full_models(tmp_path, full, recipe, capsys, tamper, said):
    model = tmp_path / "pruned"
    pm.build(recipe, full, model)
    assert pm.main(["check", "--model", str(model)]) == 0
    tamper(model)
    capsys.readouterr()
    assert pm.main(["check", "--model", str(model)]) == 1
    assert said in "\n".join(json.loads(capsys.readouterr().out)["problems"])


def test_the_megatron_arguments_of_the_cut_are_the_full_models_but_for_the_layers(recipe):
    line = "--spec a.b get_spec --num-layers 8 --moe-layer-freq [0,1,1,1,1,1,1,1] --gate --mtp-num-layers 1\n"
    assert (
        pm.miles_args(recipe, line) == "--spec a.b get_spec --num-layers 4 --moe-layer-freq [0,1,1,1] --gate"
    )
    with pytest.raises(ValueError, match="have no"):
        pm.miles_args(recipe, "--hidden-size 8")


# ------------------------------------------------------------------ the smoke's verdict

ROUTES = ",".join(verify_target_served.REQUIRED_ROUTES)
GEMM_SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k4096/87d35e92dce4692c.json"
GEMM_KERNEL = {
    "language": "flydsl",
    "entry_point": "gemm",
    "sources": [{"path": "gemm.py", "content": "pass"}],
}
GEMM_REF = f"flydsl:gemm_n2048_k4096:{verify_bench_contract.kernel_hash(GEMM_KERNEL)[:12]}"
RUNTIME = {
    "expect_served": {"stack": [{"schema": GEMM_SCHEMA, "workloads": ["m=1", "m=2", "m=16"]}], "image": []},
    "red_lines": {"train_rollout_logprob_abs_diff": 0.010, "train_rollout_kl": 0.0005},
}
COMPARED = "[WeightChecker] handle action=compare allow_quant_error=False skip_tensor_list=['visual']"
FELL_BACK = (
    "[aklr op] pid=41 contract=gdn_decode@1.0 scenario=- point=- result=fallback kernel=- reason=no_workload"
)


@pytest.fixture
def checkout(tmp_path) -> Path:
    """An AKLR checkout with the GEMM schema: m=1 and m=2 qualified, m=16 measured slower."""
    schema = {"contract_id": "gemm@1.0", "name": "gemm_n2048_k4096", "kernel": GEMM_KERNEL,
              "axes": {"m": {"type": "var"}, "n": {"type": "const", "value": 2048}, "k": {"type": "const", "value": 4096}},
              "workloads": [{"axes": {"m": m}, "accuracy": "passed", "speedup": speedup}
                            for m, speedup in ((1, 1.574), (2, 1.559), (16, 0.969))]}  # fmt: skip
    path = tmp_path / "aklr" / GEMM_SCHEMA
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(schema))
    return tmp_path / "aklr"


def op(m: int, *, pid: int = 41, kernel: str = GEMM_REF) -> str:
    return (f"[aklr op] pid={pid} contract=gemm@1.0 scenario=gemm_n2048_k4096 point=m={m},n=2048,k=4096 "
            f"result=served kernel={kernel} reason=-")  # fmt: skip


def step(n: int, **metrics) -> str:
    said = {
        "loss": 0.5,
        "train_rollout_logprob_abs_diff": 0.004,
        "train_rollout_kl": 0.0001,
        "grad_norm": 0.73,
        **metrics,
    }
    body = ", ".join(f"'train/{name}': {value}" for name, value in said.items())
    return f"[2026-12-18 09:00:0{n}] log_utils.py:596 - step {n}: {{{body}}}"


SERVED = (op(1), op(2))
STEPS = (step(0), step(0), step(1), step(1))  # Miles logs a step twice


def smoke_log(*more: str, ops=SERVED, steps=STEPS, compared: str = COMPARED, early: str = "") -> str:
    applied = "aklr applied 8/8 sglang hooks on sglang 1.0.1.dev99; role={} pid={} targets=" + ROUTES
    asks = ("aklr aiter_provider status; role=scheduler pid=41 aiter_plugin=1 enabled=aklr asks_aklr=true "
            "kill_switch=false config_source=api eligible_ops=gemm_a16w16:1")  # fmt: skip
    lines = [
        early,
        asks,
        applied.format("engine", 40),
        applied.format("scheduler", 41),
        FELL_BACK,
        *ops,
        compared,
    ]
    return "\n".join([*lines, *steps, *more, ""])


def judge(log: str, checkout: Path, *, rc: int = 0, registered="as the recipe") -> dict:
    runtime = copy.deepcopy(RUNTIME)
    if registered is None:
        del runtime["expect_served"]["stack"]
    elif registered != "as the recipe":
        runtime["expect_served"]["stack"] = registered
    return smoke_verdict.judge(log, rc=rc, runtime=runtime, aklr_root=str(checkout), aiter_mode="stack")


def failed(result: dict) -> list[str]:
    return [name for name, check in result["checks"].items() if not check["pass"]]


def test_a_smoke_with_everything_it_must_show_passes(checkout):
    result = judge(smoke_log(), checkout)
    assert result["pass"] and failed(result) == []
    expected = result["checks"]["expected_ops"]
    # the workload the checkout measures slower is registered, not qualified, and not asked for
    assert (expected["registered"], expected["qualified"], expected["qualified_and_served"]) == (3, 2, 2)


@pytest.mark.parametrize(
    ("log", "checks"),
    [
        (smoke_log("Traceback (most recent call last):"), ["ran"]),
        (smoke_log(steps=STEPS[:2]), ["ran"]),
        (smoke_log(compared=""), ["weight_update_equal"]),
        (smoke_log("Exception: check tensor equality failed: name=x"), ["weight_update_equal"]),
        (smoke_log(steps=(*STEPS, step(1, grad_norm=0.0))), ["grad_norm"]),
        (smoke_log(steps=(*STEPS, step(1, grad_norm="nan"))), ["finite_metrics", "grad_norm"]),
        (smoke_log(steps=(*STEPS, step(1, train_rollout_logprob_abs_diff=0.010))), ["red_lines"]),
        (smoke_log(steps=(*STEPS, step(1, train_rollout_kl=0.0009))), ["red_lines"]),
        (smoke_log("x - rollout 1: {'rollout/log_probs': nan}"), ["finite_metrics"]),
        (smoke_log("  check_for_nan_in_loss_and_grad ....... True"), []),
        # SGLang logs this one and carries on
        (
            smoke_log(
                "[2026-01-01 00:00:00] post-warmup freeze_gc failed\nTraceback (most recent call last):"
            ),
            [],
        ),
        (smoke_log().replace("asks_aklr=true", "asks_aklr=false"), ["startup_guard"]),
    ],
)
def test_each_thing_a_smoke_must_show_fails_it_when_it_is_missing(checkout, log, checks):
    assert failed(judge(log, checkout)) == checks


def test_a_runner_that_ended_nonzero_fails_whatever_its_log_says(checkout):
    assert failed(judge(smoke_log(), checkout, rc=1)) == ["ran"]


@pytest.mark.parametrize("written", ["nan", "NaN", "-inf", "Infinity", "tensor(nan)", "np.float64(nan)", "float('nan')",
                                     "tensor(inf, device='cuda:0')"])  # fmt: skip
def test_a_metric_that_is_not_finite_is_found_however_it_is_written(checkout, written):
    assert failed(judge(smoke_log(steps=(*STEPS, step(1, loss=written))), checkout)) == ["finite_metrics"]


@pytest.mark.parametrize(
    ("log", "said"),
    [
        (smoke_log(ops=(op(1),)), "m=2,n=2048,k=4096"),
        (smoke_log(ops=(op(1), op(2, pid=40))), "m=2,n=2048,k=4096"),  # the engine's process
        (smoke_log(ops=(op(1),), early=op(2)), "m=2,n=2048,k=4096"),  # before the hooks were confirmed
        (smoke_log(ops=(op(1), op(2, kernel="flydsl:gemm_n2048_k4096:000000000000"))), "other_kernel"),
        (
            smoke_log(op(1).replace("gemm@1.0", "fused_moe@1.0")),
            "['fused_moe@1.0'], which the recipe does not register",
        ),
    ],
)
def test_the_scheduler_serves_every_qualified_registration_and_nothing_else(checkout, log, said):
    result = judge(log, checkout)
    assert failed(result) == ["expected_ops"] and said in result["checks"]["expected_ops"]["problems"][0]


def test_a_mode_nothing_was_decided_for_fails_and_an_empty_list_is_held_to_nothing_served(checkout):
    undecided = judge(smoke_log(), checkout, registered=None)["checks"]["expected_ops"]
    assert not undecided["pass"] and "registers nothing for aiter mode 'stack'" in undecided["problem"]
    assert judge(smoke_log(ops=()), checkout, registered=[])["pass"]
    assert failed(judge(smoke_log(), checkout, registered=[])) == ["expected_ops"]


def test_a_registration_that_leaves_nothing_to_verify_or_does_not_read_fails(checkout):
    slower = judge(smoke_log(ops=()), checkout, registered=[{"schema": GEMM_SCHEMA, "workloads": ["m=16"]}])
    assert "nothing is left to verify" in slower["checks"]["expected_ops"]["problems"][0]
    unknown = judge(smoke_log(), checkout, registered=[{"schema": GEMM_SCHEMA, "workloads": ["m=3"]}])
    assert "has no workload m=3" in unknown["checks"]["expected_ops"]["problem"]


def test_a_kernel_is_accepted_under_the_name_of_any_schema_that_holds_it(checkout):
    twin = checkout / GEMM_SCHEMA.replace("gemm_n2048_k4096", "gemm_twin")
    twin.parent.mkdir()
    twin.write_text((checkout / GEMM_SCHEMA).read_text().replace("gemm_n2048_k4096", "gemm_twin"))
    renamed = op(2, kernel=GEMM_REF.replace("gemm_n2048_k4096", "gemm_twin"))
    assert judge(smoke_log(ops=(op(1), renamed)), checkout)["pass"]


def test_the_committed_recipes_registrations_read_against_this_checkout(recipe):
    targets = smoke_verdict.expected_targets(str(AKLR), recipe["runtime"]["expect_served"]["stack"])
    assert [t["point"] for t in targets] == [f"m={m},n=2048,k=4096" for m in (1, 2, 4, 8)]
    assert any(t["qualified"] for t in targets)


# ------------------------------------------------------------------ the smoke's runner

STAND_INS = {
    "torchrun": '[[ -z "${CONVERT_FAILS:-}" ]] || { echo "RuntimeError: no device"; exit 1; }\n',
    # a Ray job prints the Miles run's log
    "ray": 'echo "ray $*" >> "$STUBS/ray.calls"\n[[ $1 != job ]] || cat "$STUBS/miles.log"\n',
}


@pytest.fixture
def run_smoke(tmp_path, checkout, recipe):
    """runners/run_miles_pruned_smoke.sh as pod_setup.sh starts it: (its exit code, the verdict, its log)."""
    stubs, miles = tmp_path / "stubs", tmp_path / "miles"
    stubs.mkdir()
    for name, body in STAND_INS.items():
        (stubs / name).write_text("#!/usr/bin/env bash\n" + body)
        (stubs / name).chmod(0o755)
    (stubs / "miles.log").write_text(smoke_log())
    (miles / "miles/utils/external_utils").mkdir(parents=True)
    (miles / "miles/utils/external_utils/model_args_utils.py").write_text(
        "print('--num-layers 8 --moe-layer-freq [1,1,1,1,1,1,1,1] --mtp-num-layers 1')\n"
    )
    recipe["runtime"] |= RUNTIME
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(recipe))

    def run(**env) -> tuple[int, dict, str]:
        out = tmp_path / "out"
        settings = {
            "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}", "STUBS": stubs, "MILES_ROOT": miles, "BENCH_ROOT": BENCH,
            "LOCAL_ROOT": tmp_path / "local", "RUN_LOG_DIR": out, "OUT_JSON": out / "verdict.json",
            "PRUNED_MODEL": "/pruned", "PRUNED_RECIPE": tmp_path / "recipe.yaml", "SMOKE_GPUS": "0,1", "DATA": "/d.jsonl",
            "AKLR_SRC": checkout, "AITER_MODE": "stack", "AKLR_AITER_PLUGIN": "1", "EXTRA_PYTHONPATH": "/stack_site",
            "SGLANG_PLUGINS_BASE": "sgl_amd_mono", **env,
        }  # fmt: skip
        done = subprocess.run(["bash", BENCH / "runners/run_miles_pruned_smoke.sh"], timeout=60, capture_output=True,
                              env={**os.environ, **{name: str(value) for name, value in settings.items()}})  # fmt: skip
        verdict = json.loads((out / "verdict.json").read_text())
        return done.returncode, verdict, (out / "pruned_smoke.log").read_text()

    run.stubs = stubs
    return run


def test_the_runner_submits_the_cut_models_run_with_aklr_and_ends_with_its_verdict(run_smoke, checkout):
    code, verdict, log = run_smoke()
    assert code == 0 and verdict["pass"] and verdict["model"] == "Qwen3.5-35B-A3B-4layer", log
    assert "--num-layers 4 --moe-layer-freq" in log and "--mtp-num-layers" not in log
    assert "--check-weight-update-skip-list visual --sglang-max-mamba-cache-size 1119" in log
    env = json.loads(
        next(line for line in log.splitlines() if line.startswith("ENV: ")).removeprefix("ENV: ")
    )["env_vars"]
    assert (env["SGLANG_PLUGINS"], env["AKLR_SGLANG_PLUGIN"], env["AKLR_AITER_PLUGIN"]) == (
        "sgl_amd_mono,aklr",
        "1",
        "1",
    )
    assert env["PYTHONPATH"].startswith(f"{checkout}:") and "/stack_site" in env["PYTHONPATH"]
    assert (run_smoke.stubs / "ray.calls").read_text().splitlines()[-1] == "ray stop --force"


def test_a_conversion_that_fails_is_a_failed_smoke_and_starts_no_run(run_smoke):
    code, verdict, log = run_smoke(CONVERT_FAILS="1")
    assert code == 1 and verdict["checks"]["ran"]["runner_exit"] == 3 and "no device" in log
    assert (run_smoke.stubs / "ray.calls").read_text() == "ray stop --force\n"


def test_a_metric_that_is_not_finite_is_still_standard_json(run_smoke):
    (run_smoke.stubs / "miles.log").write_text(smoke_log(steps=(*STEPS, step(1, grad_norm="nan"))))
    code, verdict, _log = run_smoke()
    assert code == 1 and verdict["checks"]["grad_norm"]["by_step"]["1"][-1] == "nan"
