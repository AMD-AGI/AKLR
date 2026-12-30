# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Plan measures the sides each group's recipe names, each the shared point with what the side adds, and skips a
group only when its run key matches a complete published result; each side's recipe is held to the serving.json
contract (serving_config)."""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import pytest
import yaml
from mono import plan
from mono import serving_config as sc
from mono.config import DEFAULT_CONFIG, SIDES, side_recipes
from mono.model_config import model_config
from utils import image as ci_image
from utils.gh import ConfigError, load_reviewers
from utils.pr_scope import requested_models

COMMIT = "c" * 40


def run_plan(tmp_path, *extra, latest=None, out="plan", commit=COMMIT):
    argv = ["--commit", commit, "--out", str(tmp_path / out), "--run-id", "7", *extra]
    if latest is not None:
        path = tmp_path / f"{out}-latest.json"
        path.write_text(json.dumps(latest))
        argv += ["--latest", str(path)]
    assert plan.main(argv) == 0
    return json.loads((tmp_path / out / "manifest.json").read_text())


def keys(manifest):
    return {f"{g['model']['id']}/{g['target']['id']}/{g['framework']['id']}": g for g in manifest["groups"]}


def published(manifest, complete=True):
    return {
        "schema": 1,
        "groups": {key: {"run_key": g["run_key"], "complete": complete} for key, g in keys(manifest).items()},
    }


def test_every_group_plans_the_sides_its_recipe_names(tmp_path):
    recipes = {}
    for path in (Path(DEFAULT_CONFIG).parent / "recipes").glob("*/*/*/serving.*.json"):
        model = path.name.removeprefix("serving.").removesuffix(".json")
        recipes[f"{model}/{path.parts[-3]}/{path.parts[-2]}"] = json.loads(path.read_text())["sides"]
    groups = keys(run_plan(tmp_path))
    assert {key: g["sides"] for key, g in groups.items()} == {
        key: [side for side in SIDES if side in sides] for key, sides in recipes.items()
    }
    assert all(g["status"] == "planned" for g in groups.values())


def test_a_run_plans_only_the_targets_it_names(tmp_path, capsys):
    on_mi355x = keys(run_plan(tmp_path, "--targets", "mi355x", "--models", "glm53-fp8", out="mi355x"))
    assert list(on_mi355x) == ["glm53-fp8/mi355x/sglang"]
    argv = ["--commit", COMMIT, "--targets", "mi300x", "--out", str(tmp_path / "mi300x")]
    assert plan.main(argv) == 1
    assert "no group selected on mi300x" in capsys.readouterr().err


def test_unchanged_complete_groups_are_skipped_and_the_rest_run(tmp_path):
    first = run_plan(tmp_path, out="first")
    again = keys(run_plan(tmp_path, latest=published(first), out="again"))
    assert all(g["status"] == "skipped" for g in again.values())
    forced = keys(run_plan(tmp_path, "--force", latest=published(first), out="forced"))
    assert all(g["status"] == "planned" for g in forced.values())
    incomplete = keys(run_plan(tmp_path, latest=published(first, complete=False), out="incomplete"))
    assert all(g["status"] == "planned" for g in incomplete.values())
    newer = keys(run_plan(tmp_path, latest=published(first), out="newer", commit="d" * 40))
    assert all(g["status"] == "planned" for g in newer.values())


def test_a_change_to_either_side_measures_only_its_group(tmp_path):
    config = tmp_path / "config"
    shutil.copytree(Path(DEFAULT_CONFIG).parent / "recipes", config / "recipes")
    shutil.copy(DEFAULT_CONFIG, config / "mono.yaml")
    first = run_plan(tmp_path, "--config", str(config / "mono.yaml"), out="first")
    recipe = config / "recipes/Kimi/mi355x/vllm/serving.kimik3-fp4.json"
    data = json.loads(recipe.read_text())
    data["sides"]["baseline"]["env"]["VLLM_ROCM_USE_AITER_MLA"] = "0"
    recipe.write_text(json.dumps(data))
    again = keys(
        run_plan(tmp_path, "--config", str(config / "mono.yaml"), latest=published(first), out="again")
    )
    assert {key for key, g in again.items() if g["status"] == "planned"} == {"kimik3-fp4/mi355x/vllm"}


def side_case(**sides):
    point = {
        "conc": 1,
        "client_env": {"DURATION": "60"},
        "launch": {"command": ["serve", "--tp", "8"], "env": {"A": "1"}},
    }
    return {"schema": 4, "sides": sides, "points": [point]}


def test_each_side_adds_to_the_shared_server_and_never_changes_it():
    recipes = side_recipes(
        side_case(aklr={"env": {"P": "aklr"}}, baseline={"env": {"P": "own"}, "args": ["--mono"]}),
        Path("r"),
        60,
    )
    assert list(recipes) == ["baseline", "aklr"]
    assert recipes["baseline"]["points"][0]["launch"] == {
        "command": ["serve", "--tp", "8", "--mono"],
        "env": {"A": "1", "P": "own"},
    }
    assert recipes["aklr"]["points"][0]["launch"] == {
        "command": ["serve", "--tp", "8"],
        "env": {"A": "1", "P": "aklr"},
    }
    assert all("sides" not in recipe for recipe in recipes.values())
    assert list(side_recipes(side_case(aklr={}), Path("r"), 60)) == ["aklr"]
    for sides, message in (
        ({"baseline": {}}, "sides needs aklr"),
        ({"aklr": {}, "other": {}}, "no other side"),
        ({"aklr": {"env": {"A": "2"}}}, r"sets \['A'\]"),
        ({"aklr": {"args": ["--tp", "4"]}}, r"sets \['--tp'\]"),
        ({"aklr": {"args": ["--tp=4"]}}, r"sets \['--tp=4'\]"),
        ({"aklr": {"command": []}}, "only env"),
    ):
        with pytest.raises(ConfigError, match=message):
            side_recipes(side_case(**sides), Path("r"), 60)


def test_workflow_queue_leaves_the_allowlist_to_the_plan_job():
    workflow = yaml.safe_load(
        (Path(DEFAULT_CONFIG).parents[2] / ".github/workflows/mono-ci.yaml").read_text()
    )
    group = workflow["concurrency"]["group"]
    assert "triggering_actor" not in group and "fromJSON" not in group
    assert "github.ref != 'refs/heads/main'" in group
    assert "format('mono-refused-{0}', github.run_id)" in group


IMAGE = "example.invalid/server@sha256:" + "a" * 64
SOURCE = {"kind": "cookbook", "url": "https://recipes.example.invalid/model.json"}


class RecipeCase:
    """A model on mi355x (targets.yaml) whose sglang recipe build_run turns into a run spec."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        frameworks = {"sglang": {"recipe_source": dict(SOURCE), "advisory_env": {"AKLR_PLUGIN_SGLANG": "1"}}}
        self.definition = {
            "models": {
                "first": {
                    "family": "Example",
                    "precision": "mxfp4",
                    "weights": {"repo": "example/model", "revision": "b" * 40},
                    "targets": {"mi355x": {"frameworks": frameworks}},
                }
            }
        }

    def definition_of(self):
        return model_config(self.definition, "first", "mi355x", "sglang")

    def recipe(self):
        return {
            "schema": 4,
            "source": dict(SOURCE),
            "points": [
                {
                    "arm": "tp8",
                    "conc": conc,
                    "served_model_name": "example/model",
                    "gpus": 8,
                    "launch": {
                        "command": ["vllm", "serve", "${AGENTX_MODEL_PATH}"],
                        "env": {"HF_HUB_OFFLINE": "1"},
                    },
                    "client_env": {
                        "FRAMEWORK": "sglang",
                        "DURATION": "3600",
                        "CONC": str(conc),
                        "TP": "8",
                        "EP_SIZE": "1",
                        "PP_SIZE": "1",
                        "PCP_SIZE": "1",
                        "DCP_SIZE": "1",
                        "DP_ATTENTION": "false",
                        "KV_OFFLOADING": "none",
                        "MODEL_PREFIX": "example",
                        "AIPERF_EXPERIMENTAL_FAST": "0",
                    },
                    "runtime": {"port": None, "ready_timeout_s": 600, "point_timeout_s": 4000, "poll_s": 1},
                }
                for conc in (1, 2)
            ],
        }


@pytest.fixture
def case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RecipeCase:
    # build_run reads the run image: keep stack.json out of these tests
    monkeypatch.setattr(ci_image, "run_image", lambda framework, arch: IMAGE)
    return RecipeCase(tmp_path, monkeypatch)


def test_build_run_adds_plan_owned_fields(case):
    recipe = case.recipe()
    spec = sc.build_run(recipe, case.definition_of())
    assert "hashes" not in recipe["points"][0]
    assert spec["points"][0]["launch"]["env"] == {
        "AKLR_PLUGIN_SGLANG": "1",
        "HF_HUB_OFFLINE": "1",
        "HIP_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
    }
    definition = case.definition_of()
    for key in sc.CONFIG_OWNED:
        assert spec[key] == definition[key]
    fixed = sc.template()
    assert spec["client"] == fixed["client"]
    assert spec["points"][1]["trace"] == fixed["trace"]
    assert spec["points"][1]["client_env"]["WEKA_LOADER_OVERRIDE"] == fixed["trace"]["loader"]
    assert spec["selection"]["points"] == ["tp8:1", "tp8:2"]
    assert spec["arms"]["tp8"]["concs"] == [1, 2]
    assert spec["arms"]["tp8"]["arm_serve_sha256"]
    assert spec["grid_sha256"]
    assert spec["selection"]["policy"] == sc.POLICY
    assert spec["selection"]["duration"] is None
    assert [sc.point_id(p) for p in sc.selected_points(spec)] == ["tp8:1", "tp8:2"]


def test_serve_identity_ignores_advisory_env_and_tracks_recipe_changes(case):
    base = sc.build_run(case.recipe(), case.definition_of())
    case.definition["models"]["first"]["advisory_env"] = {"EXTRA": "x"}
    advisory = sc.build_run(case.recipe(), case.definition_of())
    assert base["selection"]["selection_sha256"] == advisory["selection"]["selection_sha256"]
    changed = case.recipe()
    changed["points"][0]["launch"]["command"].append("--enforce-eager")
    changed = sc.build_run(changed, case.definition_of())
    assert base["selection"]["serve_sha256"] != changed["selection"]["serve_sha256"]
    assert base["points"][0]["hashes"] != changed["points"][0]["hashes"]
    # Point-by-point settings decide which points still compare; the selected points are unchanged.
    assert base["selection"]["selection_sha256"] == changed["selection"]["selection_sha256"]


# A DRAM point as the client takes it: its pool, and its backend named in its metadata.
DRAM = {
    "KV_OFFLOADING": "dram",
    "KV_OFFLOAD_DRAM_SIZE": "766GB",
    "KV_OFFLOAD_BACKEND": "hicache",
    "KV_OFFLOAD_BACKEND_METADATA": '{"name": "hicache"}',
}


def client_env(drop=(), **env):
    """Change the first point's client_env: set env, then drop the names in drop."""

    def mutate(recipe):
        changed = recipe["points"][0]["client_env"]
        changed.update(env)
        for name in drop:
            del changed[name]

    return mutate


# KV offload: a DRAM point names its pool and backend, a point without offload none of them, and none an NVMe pool.
INVALID_KV = {
    "KV_OFFLOADING must be one of": client_env(KV_OFFLOADING="nvme"),
    "KV_OFFLOAD_DRAM_SIZE must be the host pool": client_env(["KV_OFFLOAD_DRAM_SIZE"], **DRAM),
    "KV_OFFLOAD_BACKEND must name": client_env(["KV_OFFLOAD_BACKEND"], **DRAM),
    "KV_OFFLOAD_BACKEND_METADATA must be JSON with name 'hicache'": client_env(
        **{**DRAM, "KV_OFFLOAD_BACKEND_METADATA": '{"name": "lmcache"}'}
    ),
    "KV_OFFLOAD_NVME_SIZE must be unset": client_env(**DRAM, KV_OFFLOAD_NVME_SIZE="1TB"),
    "must not set ['KV_OFFLOAD_DRAM_SIZE']": client_env(KV_OFFLOAD_DRAM_SIZE="766GB"),
    "must not set ['KV_OFFLOAD_BACKEND', 'KV_OFFLOAD_BACKEND_METADATA']": client_env(
        KV_OFFLOAD_BACKEND="hicache", KV_OFFLOAD_BACKEND_METADATA='{"name": "hicache"}'
    ),
}


INVALID_RECIPES = {
    "plan-owned": lambda r: r.update(grid_sha256="0" * 64),
    "plan-owned fields: ['hashes']": lambda r: r["points"][0].update(hashes={}),
    "plan-owned fields: ['selection']": lambda r: r.update(selection={"method": "measured-frontier"}),
    "plan-owned fields: ['arms']": lambda r: r.update(arms={"tp8": {}}),
    "plan-owned fields: ['trace']": lambda r: r["points"][0].update(trace={}),
    "unknown fields: ['recipe_fingerprint']": lambda r: r["points"][0].update(recipe_fingerprint="f"),
    "plan adds from inferencex.yaml and serving.schema.json: ['client']": lambda r: r.update(
        client=sc.template()["client"]
    ),
    "plan adds from inferencex.yaml and serving.schema.json: ['trace']": lambda r: r.update(
        trace=sc.template()["trace"]
    ),
    "plan-owned keys": lambda r: r["points"][0]["client_env"].update(WEKA_LOADER_OVERRIDE="x"),
    "plan-owned keys: ['GPU_COUNT']": lambda r: r["points"][0]["client_env"].update(GPU_COUNT="8"),
    "must not set devices": lambda r: r["points"][0]["launch"]["env"].update(HIP_VISIBLE_DEVICES="0"),
    "mono.yaml-owned fields: ['model']": lambda r: r.update(model={"id": "first"}),
    "mono.yaml-owned fields: ['hardware']": lambda r: r.update(hardware={}),
    "plan reads from stack.json: ['image']": lambda r: r.update(image={"run": IMAGE}),
    "source.kind": lambda r: r["source"].update(kind="other"),
    "source.kind must be 'cookbook'": lambda r: r["source"].update(kind="inferencex"),
    "source.url must be": lambda r: r["source"].update(url="https://elsewhere.invalid/model.json"),
    "holds only kind and url; remove ['ref']": lambda r: r["source"].update(ref="v1"),
    "unique": lambda r: r["points"].append(copy.deepcopy(r["points"][0])),
    "arm name": lambda r: r["points"][0].update(arm=""),
    "fit the target": lambda r: r["points"][0].update(gpus=16),
    "advisory env": lambda r: r["points"][0]["launch"]["env"].update(AKLR_PLUGIN_SGLANG="0"),
    "FRAMEWORK must be 'sglang'": lambda r: r["points"][1]["client_env"].update(FRAMEWORK="vllm"),
    "client_env.TP must be": lambda r: r["points"][0]["client_env"].pop("TP"),
    "client_env.DCP_SIZE must be": lambda r: r["points"][0]["client_env"].update(DCP_SIZE="0"),
    "must equal gpus": lambda r: r["points"][0]["client_env"].update(TP="4"),
    "DP_ATTENTION must be": lambda r: r["points"][0]["client_env"].update(DP_ATTENTION="True"),
    "plan-owned fields: ['exp_name']": lambda r: r["points"][0].update(exp_name="first-tp8-c1"),
    "AIPERF_EXPERIMENTAL_FAST must be '0'": lambda r: r["points"][0]["client_env"].update(
        AIPERF_EXPERIMENTAL_FAST="1"
    ),
    "CONC must equal its conc": lambda r: r["points"][0]["client_env"].update(CONC="999"),
    **INVALID_KV,
    "runtime.ready_timeout_s needs": lambda r: r["points"][0].update(runtime={}),
    "runtime.port is required": lambda r: r["points"][0]["runtime"].pop("port"),
    "runtime.port must be null or a TCP port": lambda r: r["points"][0]["runtime"].update(port=70000),
    "runtime.poll_s needs": lambda r: r["points"][0]["runtime"].update(poll_s=float("nan")),
}


@pytest.mark.parametrize(("message", "mutate"), INVALID_RECIPES.items(), ids=INVALID_RECIPES)
def test_invalid_recipes_are_rejected(case, message, mutate):
    recipe = case.recipe()
    mutate(recipe)
    with pytest.raises(sc.RecipeError, match=message.replace("[", r"\[").replace("]", r"\]")):
        sc.build_run(recipe, case.definition_of())


@pytest.mark.parametrize(
    ("message", "mutate"),
    [
        ("pinned revision", lambda d: d["trace"]["const"].update(revision="main")),
        ("needs loader", lambda d: d.pop("trace")),
    ],
    ids=["trace-revision", "no-trace"],
)
def test_the_trace_comes_from_the_schema(case, message, mutate):
    broken = json.loads(sc.RECIPE_SCHEMA.read_text())
    mutate(broken["$defs"])
    path = case.root / "serving.schema.json"
    path.write_text(json.dumps(broken))
    with pytest.raises(sc.RecipeError, match=message):
        sc.template(path)
    case.monkeypatch.setattr(sc, "RECIPE_SCHEMA", path)
    with pytest.raises(sc.RecipeError, match=message):
        sc.build_run(case.recipe(), case.definition_of())


@pytest.mark.parametrize("gpus", [4, 8])
def test_plan_sets_the_gpu_count_the_client_divides_by(case, gpus):
    recipe = case.recipe()
    for point in recipe["points"]:
        point["gpus"] = gpus
        point["client_env"]["TP"] = str(gpus)
    spec = sc.build_run(recipe, case.definition_of())
    assert [p["client_env"]["GPU_COUNT"] for p in spec["points"]] == [str(gpus)] * 2


def test_plan_names_each_point_from_model_arm_and_conc(case):
    spec = sc.build_run(case.recipe(), case.definition_of())
    assert [p["exp_name"] for p in spec["points"]] == ["first-tp8-c1", "first-tp8-c2"]


@pytest.mark.parametrize(
    "name", ["/agentx/cache", "..", ".", "a/../b", "a\\b", "", ".hidden", "tp8:1"], ids=repr
)
def test_arms_cannot_leave_the_point_directory(case, name):
    recipe = case.recipe()
    recipe["points"][0]["arm"] = name
    with pytest.raises(sc.RecipeError, match="arm name"):
        sc.build_run(recipe, case.definition_of())


@pytest.mark.parametrize(
    ("message", "extra"),
    [
        ("source.config_key must be", {"config_key": "other-key"}),
        (
            r"holds only kind and config_key; remove \['files', 'repo', 'sha'\]",
            {
                "repo": "example/upstream",
                "sha": "e" * 40,
                "files": {"configs/master.yaml": "f" * 40, "recipes/model.yaml": "f" * 40},
            },
        ),
    ],
    ids=["other-config-key", "resolved-fields"],
)
def test_inferencex_recipes_must_match_the_configured_entry(case, message, extra):
    case.definition["models"]["first"]["targets"]["mi355x"]["frameworks"]["sglang"]["recipe_source"] = {
        "kind": "inferencex",
        "repo": "example/upstream",
        "ref": "main",
        "config_key": "model-key",
        "expect": {"config_file": "configs/master.yaml", "recipe": "recipes/model.yaml"},
    }
    source = {"kind": "inferencex", "config_key": "model-key"}
    recipe = case.recipe()
    recipe["source"] = source
    sc.build_run(recipe, case.definition_of())
    recipe = case.recipe()
    recipe["source"] = {**source, **extra}
    with pytest.raises(sc.RecipeError, match=message):
        sc.build_run(recipe, case.definition_of())


def test_json_schema_matches_the_contract(case):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(sc.RECIPE_SCHEMA.read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    sides = {"sides": {"baseline": {"env": {"P": "own"}, "args": ["--mono"]}, "aklr": {}}}
    validator.validate({**case.recipe(), **sides})
    assert not validator.is_valid(case.recipe())
    assert not validator.is_valid({**case.recipe(), "sides": {"baseline": {}}})
    for path in (Path(DEFAULT_CONFIG).parent / "recipes").glob("*/*/*/serving.*.json"):
        validator.validate(json.loads(path.read_text()))
    run = sc.build_run(case.recipe(), case.definition_of())
    assert not validator.is_valid(run)
    # all but the backend's name in its metadata, which only plan compares
    for mutate in [m for message, m in INVALID_KV.items() if "JSON" not in message] + [
        client_env(GPU_COUNT="8")
    ]:
        recipe = case.recipe()
        mutate(recipe)
        assert not validator.is_valid(recipe), recipe["points"][0]["client_env"]
    recipe = case.recipe()
    client_env(**DRAM)(recipe)
    validator.validate({**recipe, **sides})


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("/mono\tsecond, first,, second\n", ("second,first", [])),
        ("/mono `first` second\n", ("first,second", [])),
        ("/mono NONE\n", ("", ["NONE"])),
        ("", ("", [])),
        ("- /mono first\n", ("", [])),
        ("AgentX: first\n", ("", [])),
        ("    /mono first\n", ("", [])),
        (" /mono first\n", ("", [])),
        ("/mono-mi355x first\n", ("", [])),
    ],
    ids=[
        "tab-and-repeats",
        "quoted-id",
        "unknown-id",
        "empty",
        "list-item",
        "old-line",
        "code-indent",
        "one-space",
        "per-machine-command",
    ],
)
def test_comment_parsing(body, expected):
    assert requested_models(body, ["first", "second"], plan.COMMAND) == expected


def test_comment_matches_model_ids_ignoring_case():
    enabled = ["glm53-fp4", "minimaxm31flash-fp4"]
    body = "/mono glm53, GLM53-FP4, minimax, glm53-fp4\n"
    assert requested_models(body, enabled, plan.COMMAND) == ("glm53-fp4", ["glm53", "minimax"])
    assert requested_models("/mono glm53-fp4 not all of them\n", enabled, plan.COMMAND) == (
        "glm53-fp4",
        ["not", "all", "of", "them"],
    )


@pytest.mark.parametrize(
    "text",
    ["{}", "reviewers: []\n", "reviewers: [ok, 'not a login']\n", "reviewers: [Ok, ok]\n"],
    ids=["no-reviewers-key", "empty", "invalid-login", "duplicate-ignoring-case"],
)
def test_reviewers_file_must_list_distinct_github_logins(tmp_path, text):
    path = tmp_path / "allowlist.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=re.escape(str(path))):
        load_reviewers(path)
