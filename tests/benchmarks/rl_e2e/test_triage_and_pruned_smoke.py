# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests of what stands beside the daily run: the pruned-model builder and its invariants, the pruned smoke's
verdict and its runner (Miles and Ray stood in), and triage.

    python3 -m pytest tests/benchmarks/rl_e2e/test_triage_and_pruned_smoke.py -q
"""

from __future__ import annotations

import copy
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3] / "benchmarks" / "rl_e2e"

from rl_e2e import prune_model as pm
from rl_e2e import smoke_verdict, triage
from rl_e2e.gates import verify_bench_contract, verify_target_served

RECIPES = REPO / "recipes" / "pruned_models"
QWEN35 = Path(__file__).resolve().parent / "fixtures" / "pruned_models" / "Qwen3.5-35B-A3B"

# ------------------------------------------------------------------ a small model with the shape of a real one

HIDDEN, EXPERTS, VOCAB = 8, 4, 32
LINEAR = {
    "input_layernorm.weight": ("BF16", [HIDDEN]),
    "linear_attn.A_log": ("F32", [2]),
    "linear_attn.in_proj_qkv.weight": ("BF16", [16, HIDDEN]),
    "linear_attn.norm.weight": ("F32", [4]),
    "mlp.experts.gate_up_proj": ("BF16", [EXPERTS, 6, HIDDEN]),
    "mlp.gate.weight": ("BF16", [EXPERTS, HIDDEN]),
}
FULL = {
    "input_layernorm.weight": ("BF16", [HIDDEN]),
    "self_attn.q_proj.weight": ("BF16", [16, HIDDEN]),
    "self_attn.q_norm.weight": ("BF16", [4]),
    "mlp.experts.gate_up_proj": ("BF16", [EXPERTS, 6, HIDDEN]),
    "mlp.gate.weight": ("BF16", [EXPERTS, HIDDEN]),
}
REST = {
    "model.language_model.embed_tokens.weight": ("BF16", [VOCAB, HIDDEN]),
    "model.language_model.norm.weight": ("BF16", [HIDDEN]),
    "lm_head.weight": ("BF16", [VOCAB, HIDDEN]),
    "model.visual.patch_embed.weight": ("BF16", [4, 3]),
    "mtp.fc.weight": ("BF16", [HIDDEN, 2 * HIDDEN]),
}


def payload(name: str, dtype: str, shape: list[int]) -> bytes:
    """Bytes that are the tensor's own: a cut that took another tensor's, or the wrong rows, shows."""
    size = pm.tensor_bytes(dtype, shape)
    seed = sum(name.encode()) % 251
    return bytes((seed + i) % 256 for i in range(size))


def write_checkpoint(
    directory: Path, config: dict, tensors: dict[str, tuple[str, list[int]]], shards: int = 2
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors)
    for number in range(shards):
        part = names[number::shards]
        pm.write_safetensors(directory / f"model.safetensors-{number + 1:05d}-of-{shards:05d}.safetensors",
                             [(n, *tensors[n], payload(n, *tensors[n])) for n in part])  # fmt: skip
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "tokenizer.json").write_text("{}")
    (directory / "README.md").write_text("the full model")


def qwen_like(tmp_path: Path, layers: int = 8) -> tuple[Path, dict]:
    """A full checkpoint of `layers` layers, every fourth of them full attention, and the recipe that cuts it."""
    types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(layers)]
    config = {"text_config": {
        "num_hidden_layers": layers, "layer_types": types, "full_attention_interval": 4, "hidden_size": HIDDEN,
        "num_experts": EXPERTS, "vocab_size": VOCAB, "initializer_range": 0.02}, "vision_config": {"depth": 1}}  # fmt: skip
    tensors = dict(REST)
    for index, kind in enumerate(types):
        for suffix, spec in (LINEAR if kind == "linear_attention" else FULL).items():
            tensors[f"model.language_model.layers.{index}.{suffix}"] = spec
    source = tmp_path / "full"
    write_checkpoint(source, config, tensors)
    recipe = {
        "name": "Tiny-4layer",
        "source": {"hf_repo": "org/tiny", "config_key": "text_config"},
        "layers": {
            "prefix": "model.language_model.layers.{i}.",
            "count_field": "num_hidden_layers",
            "types": [{"field": "layer_types", "kind": "per_layer_list"}],
            "must_agree": [{"field": "full_attention_interval", "kind": "interval",
                            "names": ["full_attention", "linear_attention"]}],
            "keep": [0, 1, 2, 3],
            "expect_mix": {"linear_attention": 3, "full_attention": 1},
        },
        "drop_tensors": ["mtp."],
        "shape_fields": ["hidden_size", "num_experts", "vocab_size"],
    }  # fmt: skip
    return source, recipe


def rewrite(model: Path, change) -> None:
    """Write a pruned model's weights again with `change(name, dtype, shape, data)` applied to each tensor."""
    table = pm.tensor_table(model)
    by_file: dict[str, list] = {}
    for name, entry in table.items():
        with open(model / entry["file"], "rb") as file:
            file.seek(entry["start"])
            data = file.read(entry["nbytes"])
        changed = change(name, entry["dtype"], entry["shape"], data)
        if changed is not None:
            by_file.setdefault(entry["file"], []).append(changed)
    for file, tensors in by_file.items():
        pm.write_safetensors(model / file, tensors)
    index = {name: file for file, tensors in by_file.items() for name, *_ in tensors}
    (model / pm.INDEX).write_text(json.dumps({"metadata": {}, "weight_map": index}))


# ------------------------------------------------------------------ the builder


def test_a_cut_keeps_the_mix_the_shapes_and_the_bytes_of_the_layers_it_keeps(tmp_path):
    source, recipe = qwen_like(tmp_path)
    result = pm.build(recipe, source, tmp_path / "pruned", shard_bytes=600)
    assert result["pass"], result["problems"]
    assert result["layer_mix"] == {"full_attention": 1, "linear_attention": 3}
    assert result["full_model_mix"] == {"full_attention": 2, "linear_attention": 6}
    pruned, full = pm.tensor_table(tmp_path / "pruned"), pm.tensor_table(source)
    assert len({entry["file"] for entry in pruned.values()}) > 1, "the cut was sharded"
    assert not any(name.startswith("mtp.") or ".layers.4." in name for name in pruned)
    for name, entry in pruned.items():
        assert [entry["dtype"], entry["shape"]] == [full[name]["dtype"], full[name]["shape"]]
        with open(tmp_path / "pruned" / entry["file"], "rb") as file:
            file.seek(entry["start"])
            assert file.read(entry["nbytes"]) == payload(name, entry["dtype"], entry["shape"]), name
    config = json.loads((tmp_path / "pruned" / "config.json").read_text())
    assert config["text_config"]["num_hidden_layers"] == 4
    assert config["text_config"]["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
    assert config["text_config"]["hidden_size"] == HIDDEN and config["vision_config"] == {"depth": 1}
    assert (tmp_path / "pruned" / "tokenizer.json").exists() and not (
        tmp_path / "pruned" / "README.md"
    ).exists()
    # the check needs the pruned directory alone, and agrees with the one against the full checkpoint
    assert pm.check(tmp_path / "pruned")["pass"] and pm.check(tmp_path / "pruned", source=source)["pass"]


def test_layers_cut_from_the_middle_are_renumbered_and_carry_their_sources_bytes(tmp_path):
    source, recipe = qwen_like(tmp_path)
    recipe["layers"]["keep"] = [4, 5, 6, 7]
    assert pm.build(recipe, source, tmp_path / "pruned")["pass"]
    table = pm.tensor_table(tmp_path / "pruned")
    entry = table["model.language_model.layers.3.self_attn.q_proj.weight"]
    with open(tmp_path / "pruned" / entry["file"], "rb") as file:
        file.seek(entry["start"])
        assert file.read(entry["nbytes"]) == payload(
            "model.language_model.layers.7.self_attn.q_proj.weight", "BF16", [16, HIDDEN]
        )


@pytest.mark.parametrize("keep, said", [
    ([0, 1, 2, 4], "no kept layer is of type ['full_attention']"),
    ([0, 1, 4, 5], "no kept layer is of type ['full_attention']"),
    # three and one, and still not the model: SGLang makes every fourth layer the full attention one
    ([0, 1, 3, 4], "a loader that reads the one builds another model"),
])  # fmt: skip
def test_a_cut_that_loses_a_layer_type_or_reorders_the_mix_is_not_a_pass(tmp_path, keep, said):
    source, recipe = qwen_like(tmp_path)
    recipe["layers"]["keep"] = keep
    result = pm.build(recipe, source, tmp_path / "pruned")
    assert not result["pass"]
    assert any(said in problem for problem in result["problems"]), result["problems"]


def test_a_kind_of_layer_the_configs_lists_do_not_name_must_be_kept(tmp_path):
    """Qwen3.8's second layer carries an embedding of its own: the config types it as its neighbours."""
    source, recipe = qwen_like(tmp_path)
    table = {name: (e["dtype"], e["shape"]) for name, e in pm.tensor_table(source).items()}
    table["model.language_model.layers.5.ple_embedding.weight"] = ("BF16", [4, HIDDEN])
    write_checkpoint(source, json.loads((source / "config.json").read_text()), table)
    result = pm.build(recipe, source, tmp_path / "pruned")
    assert not result["pass"] and any(
        "layers [5]" in p and "kind of layer of its own" in p for p in result["problems"]
    )
    recipe["layers"]["keep"] = [4, 5, 6, 7]
    assert pm.build(recipe, source, tmp_path / "pruned2")["pass"]


def tampered(tmp_path) -> tuple[Path, dict]:
    source, recipe = qwen_like(tmp_path)
    assert pm.build(recipe, source, tmp_path / "pruned")["pass"]
    return tmp_path / "pruned", recipe


def test_a_shape_that_is_not_the_full_models_fails_invariant_2(tmp_path):
    model, _ = tampered(tmp_path)
    narrow = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    rewrite(
        model,
        lambda n, d, s, data: (n, d, [8, HIDDEN], data[: len(data) // 2]) if n == narrow else (n, d, s, data),
    )
    result = pm.check(model)
    assert not result["pass"]
    assert any(
        "invariant 2" in p and "linear_attn.in_proj_qkv.weight is ['BF16', [8, 8]]" in p
        for p in result["problems"]
    )


def test_a_config_field_that_is_not_the_full_models_fails_invariant_2(tmp_path):
    model, _ = tampered(tmp_path)
    config = json.loads((model / "config.json").read_text())
    config["text_config"]["hidden_size"] = 4
    (model / "config.json").write_text(json.dumps(config))
    assert any("`hidden_size` is 4, the full model's is 8" in p for p in pm.check(model)["problems"])


def test_a_layer_without_one_of_its_sources_tensors_fails_invariant_1(tmp_path):
    model, _ = tampered(tmp_path)
    gone = "model.language_model.layers.3.self_attn.q_norm.weight"
    rewrite(model, lambda n, d, s, data: None if n == gone else (n, d, s, data))
    problems = pm.check(model)["problems"]
    assert any(
        "layer 3 (full_attention) does not carry the tensors" in p and "self_attn.q_norm.weight" in p
        for p in problems
    )


def test_a_config_that_types_its_layers_otherwise_than_the_weights_fails_invariant_1(tmp_path):
    model, _ = tampered(tmp_path)
    config = json.loads((model / "config.json").read_text())
    config["text_config"]["layer_types"] = ["full_attention"] + ["linear_attention"] * 3
    (model / "config.json").write_text(json.dumps(config))
    assert any("the pruned config types its layers" in p for p in pm.check(model)["problems"])


def test_a_file_cut_short_and_an_index_that_names_another_file_are_found_before_a_loader_finds_them(tmp_path):
    model, _ = tampered(tmp_path)
    file = sorted(model.glob("*.safetensors"))[0]
    file.write_bytes(file.read_bytes()[:-10])
    assert any("its header ends its tensors at" in p for p in pm.check(model)["problems"])
    index = json.loads((model / pm.INDEX).read_text())
    index["weight_map"].pop(next(iter(index["weight_map"])))
    (model / pm.INDEX).write_text(json.dumps(index))
    assert any(f"{pm.INDEX} names" in p for p in pm.check(model)["problems"])


def test_another_recipe_than_the_one_a_model_was_built_from_is_told(tmp_path):
    model, recipe = tampered(tmp_path)
    other = copy.deepcopy(recipe)
    other["shape_fields"].append("initializer_range")
    assert any("built from another recipe" in p for p in pm.check(model, recipe=other)["problems"])


def test_what_a_loader_reads_is_a_safetensors_file_and_a_config_of_as_many_layers(tmp_path):
    """The loaders' side of a pruned model, without the loaders: each file is 8 bytes of header length, a json
    header whose offsets tile the data, and the config counts the layers the weights hold. (SGLang and Megatron
    loading the real one is the GPU run's to show.)"""
    model, recipe = tampered(tmp_path)
    layers = set()
    for file in model.glob("*.safetensors"):
        raw = file.read_bytes()
        (length,) = struct.unpack("<Q", raw[:8])
        header = json.loads(raw[8 : 8 + length])
        assert header.pop("__metadata__") == {"format": "pt"} and length % 8 == 0
        spans = sorted(entry["data_offsets"] for entry in header.values())
        assert spans[0][0] == 0 and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        assert 8 + length + spans[-1][1] == len(raw)
        layers |= {int(name.split(".layers.")[1].split(".")[0]) for name in header if ".layers." in name}
    config = json.loads((model / "config.json").read_text())["text_config"]
    assert (
        sorted(layers) == list(range(config["num_hidden_layers"])) == list(range(len(config["layer_types"])))
    )
    safetensors = pytest.importorskip("safetensors")
    with safetensors.safe_open(str(sorted(model.glob("*.safetensors"))[0]), framework="np") as opened:
        assert set(opened.keys()) <= set(pm.tensor_table(model))


def test_weights_drawn_at_a_seed_are_the_same_each_time_and_a_norm_starts_at_one(tmp_path):
    np = pytest.importorskip("numpy")
    source, recipe = qwen_like(tmp_path)
    manifest = {
        name: {"dtype": e["dtype"], "shape": e["shape"]} for name, e in pm.tensor_table(source).items()
    }
    for out in ("a", "b"):
        assert pm.build(recipe, source, tmp_path / out, init="random", seed=7, manifest=manifest)["pass"]
    assert pm.build(recipe, source, tmp_path / "c", init="random", seed=8, manifest=manifest)["pass"]

    def read(directory: str, name: str):
        entry = pm.tensor_table(tmp_path / directory)[name]
        with open(tmp_path / directory / entry["file"], "rb") as file:
            file.seek(entry["start"])
            return file.read(entry["nbytes"])

    weight, norm = (
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.norm.weight",
    )
    assert read("a", weight) == read("b", weight) != read("c", weight)
    assert set(np.frombuffer(read("a", norm), dtype="<u2")) == {0x3F80}, "bfloat16 1.0"
    values = np.frombuffer(read("a", weight), dtype="<u2").astype(np.uint32) << 16
    assert np.isfinite(values.view(np.float32)).all() and values.view(np.float32).std() < 0.1
    provenance = json.loads((tmp_path / "a" / pm.PROVENANCE).read_text())
    assert provenance["init"] == "random" and provenance["seed"] == 7


def test_a_declared_reduction_is_the_only_shape_that_may_differ_and_is_carried_with_the_model(tmp_path):
    source, recipe = qwen_like(tmp_path)
    recipe["declared_reductions"] = [{"field": "num_experts", "to": 2, "reason": "the router does not fit",
                                      "slice_rows": ["mlp.experts.gate_up_proj", "mlp.gate.weight"]}]  # fmt: skip
    result = pm.build(recipe, source, tmp_path / "pruned")
    assert result["pass"], result["problems"]
    assert (
        result["declared_reductions"][0]["field"] == "num_experts"
        and result["shape_fields"]["num_experts"] == 2
    )
    table = pm.tensor_table(tmp_path / "pruned")
    cut = table["model.language_model.layers.0.mlp.experts.gate_up_proj"]
    assert cut["shape"] == [2, 6, HIDDEN]
    with open(tmp_path / "pruned" / cut["file"], "rb") as file:
        file.seek(cut["start"])
        # the first experts' rows, as the full model has them
        assert file.read(cut["nbytes"]) == payload("model.language_model.layers.0.mlp.experts.gate_up_proj", "BF16",
                                                   [EXPERTS, 6, HIDDEN])[: cut["nbytes"]]  # fmt: skip
    # the same cut without the declaration is a shape that is not the full model's
    config = json.loads((tmp_path / "pruned" / "config.json").read_text())
    undeclared = {**recipe, "declared_reductions": []}
    problems = pm.isomorphism_problems(undeclared, json.loads((source / "config.json").read_text()),
                                       {i: pm.signature(pm.split_layers(pm.tensor_table(source), recipe)[0][i],
                                                        pm.tensor_table(source)) for i in range(4)}, {}, config, table)  # fmt: skip
    assert any("`num_experts` is 2, the full model's is 4" in p for p in problems)
    assert any("mlp.gate.weight is ['BF16', [2, 8]]" in p for p in problems)


def test_experts_stored_one_a_tensor_are_dropped_past_the_declared_count(tmp_path):
    source, recipe = qwen_like(tmp_path)
    table = {name: (e["dtype"], e["shape"]) for name, e in pm.tensor_table(source).items()}
    for layer in range(8):
        for expert in range(EXPERTS):
            table[f"model.language_model.layers.{layer}.mlp.experts.{expert}.w1.weight"] = (
                "BF16",
                [6, HIDDEN],
            )
    write_checkpoint(source, json.loads((source / "config.json").read_text()), table)
    recipe["declared_reductions"] = [{"field": "num_experts", "to": 2, "reason": "fewer experts",
                                      "drop_indexed": "mlp.experts.{j}.",
                                      "slice_rows": ["mlp.experts.gate_up_proj", "mlp.gate.weight"]}]  # fmt: skip
    assert pm.build(recipe, source, tmp_path / "pruned")["pass"]
    names = pm.tensor_table(tmp_path / "pruned")
    assert "model.language_model.layers.0.mlp.experts.1.w1.weight" in names
    assert "model.language_model.layers.0.mlp.experts.2.w1.weight" not in names


def dense_first(tmp_path: Path) -> tuple[Path, dict]:
    """A DeepSeek / Kimi shaped stack: a dense first layer, then expert layers, the layers of one attention named
    from 1 in a list, and a prediction layer stored after the stack."""
    config = {"num_hidden_layers": 6, "first_k_dense_replace": 1, "hidden_size": HIDDEN,
              "attn": {"kda_layers": [1, 2, 3, 5, 6]}}  # fmt: skip
    tensors = {
        "model.embed_tokens.weight": ("BF16", [VOCAB, HIDDEN]),
        "lm_head.weight": ("BF16", [VOCAB, HIDDEN]),
    }
    for layer in range(7):
        tensors[f"model.layers.{layer}.input_layernorm.weight"] = ("BF16", [HIDDEN])
        tensors[
            f"model.layers.{layer}.{'self_attn.kda' if layer + 1 in (1, 2, 3, 5, 6) else 'self_attn.full'}.weight"
        ] = ("BF16", [4, HIDDEN])
        tensors[f"model.layers.{layer}.{'mlp.dense' if layer == 0 else 'mlp.gate'}.weight"] = (
            "BF16",
            [4, HIDDEN],
        )
    tensors["model.layers.6.eh_proj.weight"] = ("BF16", [HIDDEN, HIDDEN])
    source = tmp_path / "full"
    write_checkpoint(source, config, tensors)
    recipe = {
        "name": "Dense-First-4layer",
        "source": {"hf_repo": "org/dense-first"},
        "layers": {
            "prefix": "model.layers.{i}.",
            "count_field": "num_hidden_layers",
            "types": [{"field": "first_k_dense_replace", "kind": "leading_count", "names": ["dense", "sparse"]},
                      {"field": "attn.kda_layers", "kind": "index_list", "base": 1, "names": ["kda", "full"]}],
            "keep": [0, 1, 3, 4],
            "expect_mix": {"dense+kda": 1, "sparse+kda": 2, "sparse+full": 1},
            "trailing_layers": "drop",
        },
        "shape_fields": ["hidden_size"],
    }  # fmt: skip
    return source, recipe


def test_a_leading_count_and_a_list_of_layer_indices_are_rewritten_for_the_kept_layers(tmp_path):
    source, recipe = dense_first(tmp_path)
    result = pm.build(recipe, source, tmp_path / "pruned")
    assert result["pass"], result["problems"]
    config = json.loads((tmp_path / "pruned" / "config.json").read_text())
    assert config["num_hidden_layers"] == 4 and config["first_k_dense_replace"] == 1
    assert config["attn"]["kda_layers"] == [1, 2, 4], (
        "layers 0, 1 and 4 of the full model, named from 1 in the cut"
    )
    assert not any(".layers.4." in name for name in pm.tensor_table(tmp_path / "pruned")), (
        "the prediction layer went"
    )
    # a cut without the dense layer, or without the full attention one, loses a type
    for keep, lost in (([1, 2, 3, 4], "dense+kda"), ([0, 1, 2, 4], "sparse+full")):
        bad = {**recipe, "layers": {**recipe["layers"], "keep": keep, "expect_mix": {"x": 4}}}
        problems = pm.build(bad, source, tmp_path / f"bad{keep[0]}{keep[2]}")["problems"]
        assert any(f"no kept layer is of type ['{lost}']" in p for p in problems), problems


def test_a_layer_stored_after_the_stack_is_refused_until_the_recipe_says_what_becomes_of_it(tmp_path):
    source, recipe = dense_first(tmp_path)
    del recipe["layers"]["trailing_layers"]
    with pytest.raises(pm.RecipeError, match="trailing_layers"):
        pm.build(recipe, source, tmp_path / "refused")
    recipe["layers"]["trailing_layers"] = "keep"
    assert pm.build(recipe, source, tmp_path / "kept")["pass"]
    assert "model.layers.4.eh_proj.weight" in pm.tensor_table(tmp_path / "kept"), (
        "it follows the four kept layers"
    )


def test_a_tensor_the_recipe_does_not_decide_about_stops_the_build(tmp_path):
    source, recipe = qwen_like(tmp_path)
    recipe["keep_tensors"] = ["model.language_model.", "lm_head."]
    with pytest.raises(pm.RecipeError, match="neither a layer's nor named"):
        pm.build(recipe, source, tmp_path / "pruned")


@pytest.mark.parametrize("change, said", [
    (lambda r: r["layers"].update(keep=[3, 1]), "ascending order"),
    (lambda r: r["layers"].update(keep=[0]), "2 to 6"),
    (lambda r: r["layers"].update(keep=list(range(7))), "2 to 6"),
    (lambda r: r["layers"].update(expect_mix={"linear_attention": 3}), "counts 3 layers"),
    (lambda r: r["layers"].update(prefix="model.layers."), "no {i}"),
    (lambda r: r.pop("shape_fields"), "`shape_fields` is missing"),
    (lambda r: r.update(declared_reductions=[{"field": "num_experts", "to": 2}]), "`field`, `to` and `reason`"),
])  # fmt: skip
def test_a_recipe_that_does_not_read_is_refused(tmp_path, change, said):
    _source, recipe = qwen_like(tmp_path)
    change(recipe)
    assert any(said in problem for problem in pm.recipe_problems(recipe)), pm.recipe_problems(recipe)


def test_the_committed_recipes_read_and_the_templates_say_they_are_templates():
    names = {}
    for path in sorted(RECIPES.glob("*.yaml")):
        recipe = pm.load_recipe(path)
        names[recipe["name"]] = recipe["status"]
        assert recipe["runtime"]["gpus"] in (2, 4, 8) and recipe["miles"]["model_key"]
    assert names == {"Qwen3.5-35B-A3B-4layer": "ready", "GLM-5-4layer": "template", "DeepSeek-V4-4layer": "template",
                     "Kimi-K3-4layer-64experts": "template", "Qwen3.8-Next-4layer": "template"}  # fmt: skip
    kimi = pm.load_recipe(RECIPES / "kimi_k3_4layer_64experts.yaml")
    assert (
        kimi["declared_reductions"][0]["field"] == "num_experts"
        and kimi["declared_reductions"][0]["to"] == 64
    )


def test_the_qwen35_recipe_on_the_real_models_config_and_tensor_table():
    """Qwen3.5-35B-A3B as published: 30 GatedDeltaNet and 10 full attention layers; the cut is 3 and 1 at the full
    model's sizes."""
    recipe = pm.load_recipe(RECIPES / "qwen35_35b_a3b_4layer.yaml")
    config = json.loads((QWEN35 / "config.json").read_text())
    manifest = json.loads((QWEN35 / "manifest.json").read_text())
    planned = pm.plan(recipe, config, manifest)
    assert [layer["type"] for layer in planned["layers"]] == ["linear_attention"] * 3 + ["full_attention"]
    assert {t: planned["source_types"].count(t) for t in set(planned["source_types"])} == {
        "linear_attention": 30, "full_attention": 10}  # fmt: skip
    assert len(planned["classes"]) == 2 and all(set(of) & {0, 1, 2, 3} for of in planned["classes"].values())
    text = planned["config"]["text_config"]
    full = config["text_config"]
    assert text["num_hidden_layers"] == 4 and text["layer_types"] == full["layer_types"][:4]
    assert all(text[field] == full[field] for field in recipe["shape_fields"])
    assert (text["hidden_size"], text["linear_num_value_heads"], text["moe_intermediate_size"], text["vocab_size"]) == (
        2048, 32, 512, 248320)  # fmt: skip
    shapes = {new: shape for new, _src, shape in planned["tensors"]}
    assert shapes["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"] == [8192, 2048]
    assert shapes["model.language_model.layers.3.self_attn.q_proj.weight"] == [8192, 2048]
    assert shapes["model.language_model.layers.2.mlp.experts.gate_up_proj"] == [256, 1024, 2048]
    assert shapes["lm_head.weight"] == [248320, 2048] and not any(name.startswith("mtp.") for name in shapes)
    assert 9.0e9 < planned["nbytes"] < 10.5e9


def test_the_megatron_arguments_of_a_cut_are_the_full_models_but_for_the_layers(tmp_path):
    recipe = pm.load_recipe(RECIPES / "qwen35_35b_a3b_4layer.yaml")
    full = ("--spec miles_plugins.models.qwen3_5 get_qwen3_5_spec --num-layers 40 --hidden-size 2048 "
            f"--moe-layer-freq [{','.join('1' * 40)}] --num-experts 256 --moe-shared-expert-gate --mtp-num-layers 1")  # fmt: skip
    assert " ".join(pm.miles_args(recipe, full)) == (
        "--spec miles_plugins.models.qwen3_5 get_qwen3_5_spec --num-layers 4 --hidden-size 2048 "
        "--moe-layer-freq [1,1,1,1] --num-experts 256 --moe-shared-expert-gate"
    )
    # a dense first layer keeps its 0 in the per-layer list of the kept layers
    _source, dense = dense_first(tmp_path)
    dense["miles"] = {"count_args": ["--num-layers"], "per_layer_args": ["--moe-layer-freq"]}
    assert pm.miles_args(dense, "--num-layers 6 --moe-layer-freq [0,1,1,1,1,1]") == [
        "--num-layers", "4", "--moe-layer-freq", "[0,1,1,1]"]  # fmt: skip
    with pytest.raises(pm.RecipeError, match="have no"):
        pm.miles_args(dense, "--hidden-size 8")


def test_the_command_line_builds_checks_and_says_what_is_wrong(tmp_path, capsys):
    source, recipe = qwen_like(tmp_path)
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    assert (
        pm.main(["build", "--recipe", str(path), "--source", str(source), "--out", str(tmp_path / "out")])
        == 0
    )
    assert (
        pm.main(["check", "--model", str(tmp_path / "out"), "--out-json", str(tmp_path / "check.json")]) == 0
    )
    assert json.loads((tmp_path / "check.json").read_text())["layer_mix"] == {
        "full_attention": 1,
        "linear_attention": 3,
    }
    assert (
        pm.main(["build", "--recipe", str(path), "--source", str(source), "--out", str(tmp_path / "out")])
        == 2
    )
    assert "is not empty" in capsys.readouterr().err
    recipe["layers"]["keep"] = [0, 1, 2, 4]
    path.write_text(yaml.safe_dump(recipe))
    assert pm.main(["plan", "--recipe", str(path), "--source", str(source)]) == 1
    assert (
        pm.main(["build", "--recipe", str(path), "--source", str(source), "--out", str(tmp_path / "bad")])
        == 1
    )


# ------------------------------------------------------------------ a committed schema's workloads as targets


def test_the_targets_of_a_committed_schema_are_what_the_file_says_of_its_workloads(tmp_path):
    directory = tmp_path / "aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode_x"
    directory.mkdir(parents=True)
    kernel = {"language": "triton", "entry_point": "k", "sources": [{"path": "k.py", "content": "pass"}]}
    schema = {"contract_id": "gdn_decode@1.0", "name": "gdn_decode_x", "kernel": kernel,
              "axes": {"n_tokens": {"type": "var"}, "n_slots": {"type": "var"}, "n_v_heads": {"type": "const", "value": 16}},
              "workloads": [{"axes": {"n_tokens": 1, "n_slots": 1}}, {"axes": {"n_tokens": 32, "n_slots": 63}}]}  # fmt: skip
    (directory / "a.json").write_text(json.dumps(schema))
    # the same kernel under another schema's name: dispatch may trace it under either
    twin = directory.parent / "gdn_decode_y"
    twin.mkdir()
    (twin / "b.json").write_text(json.dumps({**schema, "name": "gdn_decode_y"}))
    path = "aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode_x/a.json"
    targets = verify_bench_contract.committed_targets(str(tmp_path), [path])
    assert [t["workload_key"] for t in targets] == ["n_tokens=1,n_slots=1", "n_tokens=32,n_slots=63"]
    assert (
        targets[0]["point"] == "n_tokens=1,n_slots=1,n_v_heads=16"
        and targets[0]["scenario"] == "gdn_decode_x"
    )
    assert (
        targets[0]["kernel_refs"][0].startswith("triton:gdn_decode_x:")
        and len(targets[0]["kernel_refs"]) == 2
    )
    assert len(verify_bench_contract.committed_targets(str(tmp_path), [path], limit=1)) == 1
    (directory / "definition.json").write_text(json.dumps({"contract_id": "gdn_decode@1.0", "kernel": {}}))
    with pytest.raises(ValueError, match="holds no kernel"):
        verify_bench_contract.committed_targets(str(tmp_path), [path.replace("a.json", "definition.json")])


# ------------------------------------------------------------------ the smoke's verdict

SHA = "3b46035b2dbe389d314cbfc44d00757bc6498827"
BASE = "20c56897f0000000000000000000000000000000"
ROUTES = ",".join(verify_target_served.REQUIRED_ROUTES)
STEP = ("[2026-12-18 09:00:0{n}] log_utils.py:596 - step {n}: {{'train/loss': {loss}, 'train/ppo_kl': 0.0, "
        "'train/train_rollout_logprob_abs_diff': {diff}, 'train/train_rollout_kl': {kl}, 'train/grad_norm': {norm}, "
        "'train/step': {n}}}")  # fmt: skip
GEMM_SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k4096/87d35e92dce4692c.json"
GEMM_KERNEL = {
    "language": "flydsl",
    "entry_point": "gemm",
    "sources": [{"path": "gemm.py", "content": "def gemm(): pass"}],
}
REGISTERED = [{"schema": GEMM_SCHEMA, "workloads": ["m=1", "m=2", "m=16"]}]


@pytest.fixture
def checkout(tmp_path):
    """An AKLR checkout with the GEMM schema the recipe registers: m=1 and m=2 qualified, m=16 measured slower."""
    path = tmp_path / "aklr_checkout" / GEMM_SCHEMA
    path.parent.mkdir(parents=True)
    schema = {"contract_id": "gemm@1.0", "name": "gemm_n2048_k4096", "kernel": GEMM_KERNEL,
              "axes": {"m": {"type": "var"}, "n": {"type": "const", "value": 2048}, "k": {"type": "const", "value": 4096}},
              "workloads": [{"axes": {"m": 1}, "accuracy": "passed", "speedup": 1.574},
                            {"axes": {"m": 2}, "accuracy": "passed", "speedup": 1.559},
                            {"axes": {"m": 16}, "accuracy": "passed", "speedup": 0.969}]}  # fmt: skip
    path.write_text(json.dumps(schema))
    return str(tmp_path / "aklr_checkout")


def gemm_ref() -> str:
    from rl_e2e.gates import verify_bench_contract

    return f"flydsl:gemm_n2048_k4096:{verify_bench_contract.kernel_hash(GEMM_KERNEL)[:12]}"


def op(m: int, *, pid: int = 41, result: str = "served", kernel: str | None = None, reason: str = "-") -> str:
    kernel = (kernel or gemm_ref()) if result == "served" else "-"
    return (f"[2026-12-18 09:00:00 PID{pid}] [aklr op] pid={pid} contract=gemm@1.0 scenario=gemm_n2048_k4096 "
            f"point=m={m},n=2048,k=4096 result={result} kernel={kernel} reason={reason}")  # fmt: skip


def smoke_log(*, aklr: bool = True, steps: int = 2, norm: str = "0.73", diff: str = "0.004", kl: str = "0.0001",
              loss: str = "0.5", compare: bool = True, extra: str = "", provider: bool = False,
              ops: tuple[str, ...] | None = None, early: str = "") -> str:  # fmt: skip
    lines = [
        "CMD: python3 train.py --num-rollout 2 --rm-type deterministic_random --check-weight-update-equal",
        early,
    ]
    if aklr:
        if provider:
            lines.append("aklr aiter_provider status; role=scheduler pid=41 aiter_plugin=1 enabled=aklr asks_aklr=true "
                         "kill_switch=false config_source=api eligible_ops=gemm_a16w16:1")  # fmt: skip
        lines += [
            f"aklr applied 9/9 sglang hooks on sglang 1.0.1.dev99; role=engine pid=40 targets=sglang.x.init,{ROUTES}",
            f"aklr applied 9/9 sglang hooks on sglang 1.0.1.dev99; role=scheduler pid=41 targets=sglang.x.init,{ROUTES}",
            "[aklr plugin] pid=41 framework=sglang target=sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward "
            "route=aklr.plugins.sglang.models.qwen3_5.api._gdn_forward result=fallback reason=no_workload",
            "[aklr op] pid=41 contract=gdn_decode@1.0 scenario=- point=- result=fallback kernel=- reason=no_workload",
            *(ops if ops is not None else (op(1), op(2), op(16, result="fallback", reason="not_qualified"))),
        ]
    if compare:
        lines.append(
            "[WeightChecker] handle action=compare allow_quant_error=False skip_tensor_list=['visual']"
        )
    lines += [
        STEP.format(n=n, diff=diff, kl=kl, norm=norm, loss=loss) for n in range(steps) for _twice in (0, 1)
    ]
    return "\n".join([*lines, extra, ""])


def judge(log: str, checkout: str | None = None, **kwargs) -> dict:
    settings = {"rc": 0, "aklr": "on", "num_rollout": 2, "aiter_mode": "image", "expect_tested": SHA,
                "expect_served": REGISTERED, "aklr_root": checkout}  # fmt: skip
    return smoke_verdict.judge(log, **{**settings, **kwargs})


def failed(result: dict) -> list[str]:
    return [name for name, check in result["checks"].items() if not check["pass"]]


def test_two_steps_with_a_gradient_equal_weights_hooks_and_the_registered_kernels_pass(checkout):
    result = judge(smoke_log(), checkout)
    assert result["pass"], {name: result["checks"][name] for name in failed(result)}
    assert [step["step"] for step in result["steps"]] == [0, 1] and result["steps"][0][
        "train/grad_norm"
    ] == 0.73
    assert result["aklr_trace"]["fallback"] == [{"contract": "gdn_decode@1.0", "reasons": ["no_workload"]},
                                                {"contract": "gemm@1.0", "reasons": ["not_qualified"]}]  # fmt: skip
    assert result["aklr_trace"]["served"] == [{"contract": "gemm@1.0", "kernel_refs": [gemm_ref()],
                                               "points": ["m=1,n=2048,k=4096", "m=2,n=2048,k=4096"]}]  # fmt: skip
    expected = result["checks"]["expected_ops"]
    # the workload the checkout measures slower is registered, not qualified, and not asked for
    assert (expected["registered"], expected["qualified"], expected["qualified_and_served"]) == (3, 2, 2)
    assert result["checks"]["startup_guard"]["schedulers"] == ["scheduler pid=41"]


@pytest.mark.parametrize("change, check", [
    ({"norm": "0.0"}, ["grad_norm"]),                 # all rewards 0: nothing moved
    ({"norm": "nan"}, ["finite_metrics", "grad_norm"]),
    ({"steps": 1}, ["ran"]),
    ({"extra": "Traceback (most recent call last):"}, ["ran"]),
    ({"compare": False}, ["weight_update_equal"]),
    ({"extra": "Exception: check tensor equality failed:\\nname=x max_abs_err=1"}, ["weight_update_equal"]),
    ({"diff": "0.02"}, ["red_lines"]),
    ({"kl": "0.0009"}, ["red_lines"]),
    ({"kl": "inf"}, ["finite_metrics", "red_lines"]),
])  # fmt: skip
def test_each_thing_a_smoke_must_show_fails_it_when_it_is_missing(checkout, change, check):
    result = judge(smoke_log(**change), checkout)
    assert not result["pass"] and failed(result) == sorted(check, key=list(result["checks"]).index)


@pytest.mark.parametrize("written", ["nan", "NaN", "inf", "-inf", "Infinity", "tensor(nan)", "np.float64(nan)",
                                     "float('nan')", "tensor(inf, device='cuda:0')"])  # fmt: skip
def test_a_metric_that_is_not_a_finite_number_fails_the_smoke_however_it_is_written(checkout, written):
    """A loss of NaN beside a finite gradient norm is not a pass: every metric of every record is looked at."""
    result = judge(smoke_log(loss=written), checkout)
    assert failed(result) == ["finite_metrics"]
    odd = result["checks"]["finite_metrics"]["not_finite"]
    assert {(o["record"], o["index"], o["metric"]) for o in odd} == {
        ("step", 0, "train/loss"),
        ("step", 1, "train/loss"),
    }
    assert len(odd) == 4, "both records of both steps"


def test_the_second_record_of_a_step_and_a_rollouts_metrics_are_held_to_being_finite_too(checkout):
    log = smoke_log()
    first = STEP.format(n=1, diff="0.004", kl="0.0001", norm="0.73", loss="0.5")
    again = STEP.format(n=1, diff="0.004", kl="0.0001", norm="nan", loss="0.5")
    # Miles logs a step twice: the copy that is wrong is the second one
    late = log.replace(first + "\n" + first, first + "\n" + again)
    assert late != log and failed(judge(late, checkout)) == ["finite_metrics", "grad_norm"]
    rollout = smoke_log(
        extra="[x] log_utils.py:125 - rollout 1: {'rollout/log_probs': nan, 'rollout/raw_reward': 0.5}"
    )
    result = judge(rollout, checkout)
    assert failed(result) == ["finite_metrics"]
    assert result["checks"]["finite_metrics"]["not_finite"][0] == {"record": "rollout", "index": 1, "copy": 0,
                                                                   "metric": "rollout/log_probs", "value": "nan"}  # fmt: skip
    # a word of the command line or of a config dump is no metric
    assert judge(
        smoke_log(extra="  check_for_nan_in_loss_and_grad ....... True\n--no-check-for-nan-in-loss-and-grad"),
        checkout,
    )["pass"]


def test_a_result_with_a_nan_in_it_is_still_standard_json(tmp_path, checkout):
    log = tmp_path / "run.log"
    log.write_text(smoke_log(loss="nan", norm="inf"))
    out = tmp_path / "out.json"
    code = smoke_verdict.main(["--run-log", str(log), "--rc", "0", "--aklr", "off", "--out-json", str(out)])

    def refuse(constant):
        raise AssertionError(f"{constant} is not JSON")

    result = json.loads(out.read_text(), parse_constant=refuse)
    assert (
        code == 1
        and result["steps"][0]["train/loss"] == "nan"
        and result["checks"]["grad_norm"]["by_step"]["0"] == "inf"
    )


def test_a_runner_that_ended_nonzero_is_not_a_pass_whatever_its_log_says(checkout):
    assert failed(judge(smoke_log(), checkout, rc=1)) == ["ran"]


FREEZE_GC = ("[2026-12-18 12:07:45] post-warmup freeze_gc failed\nTraceback (most recent call last):\n"
             "  File \"urllib3/connection.py\", line 239\nConnectionRefusedError: [Errno 111]\n\n"
             "During handling of the above exception, another exception occurred:\n\n"
             "Traceback (most recent call last):\n  File \"requests/adapters.py\"\n"
             "[2026-12-18 12:07:46] the next record")  # fmt: skip


def test_a_known_warnings_traceback_fails_the_run_unless_the_caller_names_the_warning(checkout):
    """The task's criterion is no traceback at all. SGLang's own /freeze_gc warning carries one; it is left out of
    the count only where the exemption is given by name, and the result says what it left out."""
    log = smoke_log(extra=FREEZE_GC)
    strict = judge(log, checkout)
    assert failed(strict) == ["ran"]
    assert (strict["checks"]["ran"]["failure_lines"], strict["checks"]["ran"]["tolerance_applied"]) == (
        2,
        False,
    )
    assert strict["checks"]["ran"]["known_warnings_in_log"] == {"post-warmup freeze_gc failed": 1}
    exempt = judge(log, checkout, tolerate=("post-warmup freeze_gc failed",))
    assert exempt["pass"] and exempt["checks"]["ran"]["failure_lines"] == 0
    assert (
        exempt["checks"]["ran"]["failure_lines_before_tolerance"] == 2
        and exempt["checks"]["ran"]["tolerance_applied"]
    )
    # the exemption is of that warning's block, not of a traceback beside it
    other = judge(
        log + "Traceback (most recent call last):\n", checkout, tolerate=("post-warmup freeze_gc failed",)
    )
    assert failed(other) == ["ran"] and other["checks"]["ran"]["failure_lines"] == 1


def test_schedulers_must_have_their_hooks_and_under_stack_aiter_must_ask_aklr(checkout):
    unhooked = (
        smoke_log()
        .replace(",sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward", "")
        .replace("9/9", "8/8")
    )
    result = judge(unhooked, checkout)
    assert "startup_guard" in failed(result)
    assert any("without ['sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward']" in e
               for e in result["checks"]["startup_guard"]["errors"])  # fmt: skip
    # started with AKLR_AITER_PLUGIN=1: the scheduler's own provider line must say aiter asks AKLR
    assert failed(judge(smoke_log(), checkout, aiter_mode="stack")) == ["startup_guard"]
    assert judge(smoke_log(provider=True), checkout, aiter_mode="stack")["pass"]
    # and a log with a provider line fails a run that was told the image's own AITER
    assert failed(judge(smoke_log(provider=True), checkout, aiter_mode="image")) == ["startup_guard"]


def test_a_registered_kernel_must_be_served_by_the_scheduler_itself_after_its_hooks_at_its_point(checkout):
    """What the review's replays did to a real log: every served line gone, the lines under another pid, the lines
    from before the hooks were confirmed, another kernel at the point. None is the scheduler serving its kernel."""
    nothing = judge(smoke_log(ops=()), checkout)
    assert (
        failed(nothing) == ["expected_ops"] and nothing["checks"]["expected_ops"]["qualified_and_served"] == 0
    )
    assert "m=1,n=2048,k=4096" in nothing["checks"]["expected_ops"]["problems"][0]
    one_short = judge(smoke_log(ops=(op(1),)), checkout)
    assert (
        failed(one_short) == ["expected_ops"]
        and one_short["checks"]["expected_ops"]["qualified_and_served"] == 1
    )
    # the engine process (pid 40) and a process that never confirmed (pid 999999) are not the scheduler
    for pid in (40, 999999):
        elsewhere = judge(smoke_log(ops=(op(1, pid=pid), op(2, pid=pid))), checkout)
        assert failed(elsewhere) == ["expected_ops"], pid
        assert (
            elsewhere["aklr_trace"]["served"] == []
            and elsewhere["aklr_trace"]["served_lines_of_other_processes"] == 2
        )
    # the scheduler's own lines, logged before its `aklr applied` line
    before = judge(smoke_log(ops=(), early=op(1) + "\n" + op(2)), checkout)
    assert failed(before) == ["expected_ops"]
    # the point served by another kernel than the registered schema's
    wrong = judge(smoke_log(ops=(op(1, kernel="flydsl:gemm_n2048_k4096:000000000000"), op(2))), checkout)
    assert (
        failed(wrong) == ["expected_ops"] and "other_kernel" in wrong["checks"]["expected_ops"]["problems"][0]
    )


def test_what_is_served_and_not_registered_and_a_mode_nothing_is_registered_for_both_fail(checkout):
    stray = smoke_log(extra="[x PID41] [aklr op] pid=41 contract=fused_moe@1.0 scenario=s point=e=256 result=served "
                            "kernel=hip:s:0123456789ab reason=-")  # fmt: skip
    result = judge(stray, checkout)
    assert (
        failed(result) == ["expected_ops"]
        and "['fused_moe@1.0'], which the recipe does not register"
        in result["checks"]["expected_ops"]["problems"][0]
    )
    # an empty list says nothing is served, and is held to it
    assert judge(smoke_log(ops=()), checkout, expect_served=[])["pass"]
    assert failed(judge(smoke_log(), checkout, expect_served=[])) == ["expected_ops"]
    # no entry for the mode: nothing was decided, and nothing is verified
    undecided = judge(smoke_log(), checkout, expect_served=None)
    assert (
        failed(undecided) == ["expected_ops"]
        and "registers nothing for aiter mode 'image'" in undecided["checks"]["expected_ops"]["problem"]
    )


def test_a_registration_nothing_of_which_is_qualified_any_more_leaves_nothing_verified(checkout):
    path = Path(checkout) / GEMM_SCHEMA
    schema = json.loads(path.read_text())
    for workload in schema["workloads"]:
        workload["speedup"] = 1.01
    path.write_text(json.dumps(schema))
    result = judge(smoke_log(ops=()), checkout)
    assert (
        failed(result) == ["expected_ops"]
        and "nothing is left to verify" in result["checks"]["expected_ops"]["problems"][0]
    )
    assert failed(
        judge(smoke_log(), checkout, expect_served=[{"schema": GEMM_SCHEMA, "workloads": ["m=3"]}])
    ) == ["expected_ops"]


def test_the_control_arm_passes_without_aklr_and_fails_with_a_line_of_it(checkout):
    assert judge(smoke_log(aklr=False), aklr="off", aiter_mode=None)["pass"]
    assert failed(judge(smoke_log(aklr=True), aklr="off", aiter_mode=None)) == ["startup_guard"]


def test_the_targets_of_a_run_without_a_change_are_a_commit_with_no_point_to_serve():
    targets = smoke_verdict.daily_targets(SHA)
    assert smoke_verdict.targets_contract.problems(targets, expect_tested=SHA) == []
    assert smoke_verdict.targets_contract.problems(targets, expect_tested="0" * 40)


def pr_targets(checkout: str) -> dict:
    """A pull request's targets as gates/verify_bench_contract.py hands them on: its base, its head, the point its
    validation run proved."""
    target = {k: v for k, v in smoke_verdict.expected_targets(checkout, [{"schema": GEMM_SCHEMA, "workloads": ["m=1"]}])[0].items()
              if k in smoke_verdict.targets_contract.TARGET_TYPES}  # fmt: skip
    targets = {**smoke_verdict.daily_targets(SHA), "mode": "pr", "has_bench_paths": True, "measurement_artifact": "required",
               "shas": {"tested_sha": SHA, "pr_head_sha": SHA, "base_sha": BASE}, "mandatory": [target],
               "counts": {"mandatory": 1, "uncovered": 0, "renewal": 0}, "no_mandatory_reason": None}  # fmt: skip
    return {**targets, "targets_sha256": smoke_verdict.targets_contract.digest(targets)}


def test_a_pull_requests_targets_go_through_the_smoke_with_the_base_they_were_proven_against(checkout):
    targets = pr_targets(checkout)
    assert smoke_verdict.targets_contract.problems(targets, expect_tested=SHA, expect_base=BASE) == []
    result = judge(smoke_log(), checkout, targets=targets, expect_base=BASE)
    assert result["pass"], result["checks"]["startup_guard"]
    assert result["checks"]["startup_guard"]["targets"] == {
        "from": "validation run",
        "mandatory": 1,
        "served": 1,
    }
    # without the base the targets are refused, as the gate they come from refuses them
    unsaid = judge(smoke_log(), checkout, targets=targets)
    assert (
        failed(unsaid) == ["startup_guard"]
        and "need --expect-base" in unsaid["checks"]["startup_guard"]["errors"][0]
    )
    assert failed(judge(smoke_log(), checkout, targets=targets, expect_base="1" * 40)) == ["startup_guard"]
    # the pull request's own point not served by the scheduler fails the guard, whatever the recipe registers
    assert "startup_guard" in failed(
        judge(smoke_log(ops=(op(2),)), checkout, targets=targets, expect_base=BASE)
    )


def test_the_verdicts_command_line_reads_the_recipe_and_exits_by_the_result(tmp_path, checkout):
    log = tmp_path / "run.log"
    log.write_text(smoke_log(provider=True, diff="0.016"))
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({"name": "Tiny-4layer", "runtime": {
        "expect_served": {"stack": REGISTERED, "image": []},
        "red_lines": {"train_rollout_logprob_abs_diff": 0.025, "train_rollout_kl": 0.0005}}}))  # fmt: skip
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(pr_targets(checkout)))
    args = ["--run-log", str(log), "--rc", "0", "--aklr", "on", "--aiter-mode", "stack", "--expect-tested", SHA,
            "--recipe", str(recipe), "--aklr-root", checkout, "--out-json", str(tmp_path / "out.json")]  # fmt: skip
    assert smoke_verdict.main(args) == 0
    result = json.loads((tmp_path / "out.json").read_text())
    assert (
        result["model"] == "Tiny-4layer"
        and result["checks"]["red_lines"][smoke_verdict.ABS_DIFF]["limit"] == 0.025
    )
    assert smoke_verdict.main([*args, "--targets", str(targets), "--expect-base", BASE]) == 0
    assert smoke_verdict.main([*args, "--targets", str(targets)]) == 1, (
        "a pull request's targets without its base"
    )
    assert smoke_verdict.main([*args, "--max-abs-diff", "0.010"]) == 1, "the full model's line"
    log.write_text(smoke_log(provider=True, norm="0.0"))
    assert smoke_verdict.main(args) == 1
    assert smoke_verdict.main([*args[:1], str(tmp_path / "absent.log"), *args[2:]]) == 1


def test_the_qwen35_recipe_registers_by_aiter_mode_and_the_templates_register_nothing():
    settings = smoke_verdict.recipe_settings(str(RECIPES / "qwen35_35b_a3b_4layer.yaml"), "stack")
    assert settings["expect_served"] == [{"schema": GEMM_SCHEMA, "workloads": ["m=1", "m=2", "m=4", "m=8"]}]
    assert (
        smoke_verdict.recipe_settings(str(RECIPES / "qwen35_35b_a3b_4layer.yaml"), "image")["expect_served"]
        == []
    )
    assert smoke_verdict.recipe_settings(str(RECIPES / "glm5_4layer.yaml"), "stack")["expect_served"] is None


AKLR_ROOT = str(Path(__file__).resolve().parents[3])  # this checkout


def test_the_qwen35_recipes_registrations_read_against_the_aklr_checkout():
    """The recipe as committed against the AKLR file it names (AKLR_ROOT=<checkout>): every registered workload is
    in the file, and the ones the checkout qualifies are targets with the file's own kernel."""
    settings = smoke_verdict.recipe_settings(str(RECIPES / "qwen35_35b_a3b_4layer.yaml"), "stack")
    targets = smoke_verdict.expected_targets(AKLR_ROOT, settings["expect_served"])
    assert [t["point"] for t in targets] == [f"m={m},n=2048,k=4096" for m in (1, 2, 4, 8)]
    assert any(t["qualified"] for t in targets), "nothing of the registration is qualified in this checkout"
    assert all(
        t["kernel_refs"][0].startswith("flydsl:gemm_n2048_k4096:") and t["contract_id"] == "gemm@1.0"
        for t in targets
    )


# ------------------------------------------------------------------ the gates' and the recipe's engine arguments

SMOKE = "pruned_smoke:Qwen3.5-35B-A3B-4layer"


def test_the_gates_hand_server_arguments_to_every_arm(monkeypatch):
    from rl_e2e.gates import gate_g1_weight_reload as g1
    from rl_e2e.gates import gate_g2_routing_replay as g2

    for gate in (g1, g2):
        monkeypatch.setattr(sys, "argv", ["gate", "--model-path", "/m", "--data", "/d", "--work-dir", "/w", "--out-json",
                                          "/o", "--server-arg=--max-mamba-cache-size", "--server-arg=1119"])  # fmt: skip
        assert gate.parse_args().server_arg == ["--max-mamba-cache-size", "1119"]
        monkeypatch.setattr(
            sys,
            "argv",
            ["gate", "--model-path", "/m", "--data", "/d", "--work-dir", "/w", "--out-json", "/o"],
        )
        assert gate.parse_args().server_arg == []


def test_the_qwen35_recipe_pins_the_state_pool_and_says_where_its_red_line_is_from():
    recipe = pm.load_recipe(RECIPES / "qwen35_35b_a3b_4layer.yaml")
    assert recipe["runtime"]["engine_args"] == ["--max-mamba-cache-size", "1119"]
    assert recipe["runtime"]["red_lines"] == {
        "train_rollout_logprob_abs_diff": 0.025,
        "train_rollout_kl": 0.0005,
    }
    text = (RECIPES / "qwen35_35b_a3b_4layer.yaml").read_text()
    assert "set after the fact from that one run" in text and "2047" in text


# ------------------------------------------------------------------ the smoke's runner, with Miles and Ray stood in

TORCHRUN = """#!/usr/bin/env bash
# stands in for Miles's converter: writes a checkpoint where --save says, and counts its runs
echo run >> "$STUB_DIR/torchrun.count"
save=""
while [[ $# -gt 0 ]]; do [[ $1 == --save ]] && save=$2; shift; done
sleep "${STUB_CONVERT_S:-0}"
if [[ "${STUB_CONVERT_FAIL:-0}" == 1 ]]; then echo "RuntimeError: no device"; exit 1; fi
mkdir -p "$save/release" && echo release > "$save/latest_checkpointed_iteration.txt"
"""
RAY = """#!/usr/bin/env bash
# stands in for Ray: `start` notes the directory it was given, `job submit` prints a Miles run's log
if [[ $1 == start ]]; then
  while [[ $# -gt 0 ]]; do [[ $1 == --temp-dir ]] && echo "$2" >> "$STUB_DIR/ray_tmp.dirs"; shift; done
  exit 0
fi
# a process the run leaves behind, in a session of its own as an engine is
if [[ -n "${STUB_LEAVE_BEHIND:-}" ]]; then setsid sleep 300 > /dev/null 2>&1 & echo $! > "$STUB_DIR/left.pid"; fi
cat "$STUB_DIR/miles.log"
"""
MODEL_ARGS = "print('--num-layers 8 --hidden-size 8 --moe-layer-freq [1,1,1,1,1,1,1,1] --mtp-num-layers 1')\n"


@pytest.fixture
def smoke_runner(tmp_path):
    """runners/run_miles_pruned_smoke.sh on a CPU: torchrun and ray are stand-ins on PATH, Miles is a directory with
    the one script the runner asks for the model's arguments. Returns run(**env) -> (exit code, verdict or None)."""
    stubs, miles = tmp_path / "stubs", tmp_path / "miles"
    (miles / "miles/utils/external_utils").mkdir(parents=True)
    (miles / "miles/utils/external_utils/model_args_utils.py").write_text(MODEL_ARGS)
    stubs.mkdir()
    for name, body in (("torchrun", TORCHRUN), ("ray", RAY)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    (stubs / "miles.log").write_text(smoke_log(aklr=False))
    _source, recipe = qwen_like(tmp_path)
    recipe["miles"] = {"model_key": "tiny", "count_args": ["--num-layers"], "per_layer_args": ["--moe-layer-freq"],
                       "drop_args": ["--mtp-num-layers"]}  # fmt: skip
    recipe["runtime"] = {
        "gpus": 2,
        "expect_served": {"image": []},
        "engine_args": ["--max-mamba-cache-size", "7"],
    }
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (tmp_path / "ray_root").mkdir()

    def run(name: str = "a", wait: bool = True, **env):
        settings = {
            **os.environ, "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}", "STUB_DIR": str(stubs),
            "BENCH_ROOT": str(REPO), "LOCAL_ROOT": str(tmp_path / f"local_{name}"), "RUN_LOG_DIR": str(tmp_path / f"out_{name}"),
            "PRUNED_MODEL": str(model), "PRUNED_RECIPE": str(tmp_path / "recipe.yaml"), "SMOKE_GPUS": "3,4",
            "DATA": str(tmp_path / "data.jsonl"), "MILES_ROOT": str(miles), "PRUNED_TORCH_DIST": str(tmp_path / "torch_dist"),
            "PORT_LOCK": str(tmp_path / "ports.lock"), "RAY_TMP_ROOT": str(tmp_path / "ray_root"), "PORT_LOCK_HOLD_S": "5",
            "RUN_NAME": f"smoke_{name}", "OUT_JSON": str(tmp_path / f"out_{name}" / "verdict.json"), **env,
        }  # fmt: skip
        process = subprocess.Popen(["bash", str(REPO / "runners/run_miles_pruned_smoke.sh")], env=settings,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # fmt: skip
        if not wait:
            return process
        output, _ = process.communicate(timeout=120)
        verdict = Path(settings["OUT_JSON"])
        return process.returncode, json.loads(verdict.read_text()) if verdict.exists() else None, output

    run.tmp, run.stubs, run.model = tmp_path, stubs, model
    return run


def count(path: Path) -> int:
    return len(path.read_text().splitlines()) if path.exists() else 0


def test_the_runner_converts_once_into_place_submits_the_run_and_removes_only_the_ray_directory_it_made(
    smoke_runner,
):
    tmp = smoke_runner.tmp
    kept = tmp / "ray_root" / "ta_somebody"
    kept.mkdir()
    (kept / "socket").write_text("another run's")
    code, verdict, output = smoke_runner()
    assert code == 0 and verdict["pass"], output[-1500:]
    assert verdict["model"] == "Tiny-4layer" and verdict["aklr"] == "off"
    published = tmp / "torch_dist"
    assert (published / "latest_checkpointed_iteration.txt").exists() and (
        published / ".converted_by_run_miles_pruned_smoke"
    ).exists()
    assert not list(tmp.glob("torch_dist.staging.*")), "the staging directory became the checkpoint"
    (given,) = (smoke_runner.stubs / "ray_tmp.dirs").read_text().split()
    assert Path(given).parent == tmp / "ray_root" and given != str(kept) and not Path(given).exists()
    assert (kept / "socket").read_text() == "another run's", (
        "a directory the runner did not make is left alone"
    )
    log = (tmp / "out_a" / "smoke_a.log").read_text()
    assert (
        "MODEL_ARGS=--num-layers 4 --hidden-size 8 --moe-layer-freq [1,1,1,1]\n" in log
        and "--mtp-num-layers" not in log
    )
    assert (
        "--sglang-max-mamba-cache-size 7" in log
        and "--rm-type deterministic_random" in log
        and "--num-rollout 2" in log
    )
    # a second leg of the model reuses what the first one published
    assert smoke_runner(name="b")[0] == 0 and count(smoke_runner.stubs / "torchrun.count") == 1


def test_a_checkpoint_directory_the_runner_did_not_publish_is_refused_and_left_as_it_was(smoke_runner):
    theirs = smoke_runner.tmp / "torch_dist"
    (theirs / "release").mkdir(parents=True)
    (theirs / "release" / "weights.pt").write_text("somebody's checkpoint")
    code, verdict, output = smoke_runner()
    assert code != 0 and not verdict["pass"] and "REFUSED" in output
    assert (theirs / "release" / "weights.pt").read_text() == "somebody's checkpoint"
    assert (
        count(smoke_runner.stubs / "torchrun.count") == 0
        and not (smoke_runner.stubs / "ray_tmp.dirs").exists()
    )


@pytest.mark.parametrize("where", ["the model itself", "inside the model", "around the model"])
def test_a_checkpoint_directory_that_is_the_models_or_holds_it_is_refused(smoke_runner, where):
    model = smoke_runner.model
    target = {
        "the model itself": model,
        "inside the model": model / "torch_dist",
        "around the model": model.parent,
    }[where]
    code, _verdict, output = smoke_runner(PRUNED_TORCH_DIST=str(target))
    assert code != 0 and "PRUNED_TORCH_DIST" in output
    assert (model / "config.json").read_text() == "{}" and count(smoke_runner.stubs / "torchrun.count") == 0


def test_a_conversion_that_fails_leaves_no_checkpoint_and_no_staging_directory(smoke_runner):
    code, verdict, output = smoke_runner(STUB_CONVERT_FAIL="1")
    assert code != 0 and not verdict["pass"] and "[convert] FAILED" in output
    assert not (smoke_runner.tmp / "torch_dist").exists() and not list(
        smoke_runner.tmp.glob("torch_dist.staging.*")
    )
    # the next run converts again, from nothing
    assert smoke_runner(name="b")[0] == 0 and count(smoke_runner.stubs / "torchrun.count") == 2


def test_two_runs_of_one_model_at_once_convert_once_and_each_has_a_ray_directory_of_its_own(smoke_runner):
    first = smoke_runner(name="a", wait=False, STUB_CONVERT_S="2")
    second = smoke_runner(name="b", wait=False, STUB_CONVERT_S="2")
    outputs = [process.communicate(timeout=120)[0] for process in (first, second)]
    assert (first.returncode, second.returncode) == (0, 0), outputs
    assert count(smoke_runner.stubs / "torchrun.count") == 1, (
        "the second waited for the first one's checkpoint"
    )
    assert sum("[convert] reusing" in output for output in outputs) == 1
    dirs = (smoke_runner.stubs / "ray_tmp.dirs").read_text().split()
    assert len(set(dirs)) == 2 and not any(Path(d).exists() for d in dirs)
    assert all(
        json.loads((smoke_runner.tmp / f"out_{name}" / "verdict.json").read_text())["pass"] for name in "ab"
    )


def running(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def test_what_a_run_started_is_found_by_its_token_and_stopped_and_nothing_else_is(smoke_runner):
    """A process the run leaves behind carries the run's token in its environment and is stopped when the runner
    ends; a process of another run, with another token, is left alone."""
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                             env={**os.environ, "TRACK_A_LEG_TOKEN": "another_runs_token"})  # fmt: skip
    try:
        code, verdict, output = smoke_runner(STUB_LEAVE_BEHIND="1")
        assert code == 0 and verdict["pass"], output[-1500:]
        left = int((smoke_runner.stubs / "left.pid").read_text())
        deadline = time.time() + 10
        while time.time() < deadline and running(left):
            time.sleep(0.1)
        assert not running(left) and other.poll() is None
        assert (
            "stopped 1 processes of smoke_smoke_a_"
            in (smoke_runner.tmp / "out_a" / "smoke_a_stop.log").read_text()
        )
    finally:
        other.kill()


def test_the_aklr_arm_is_judged_by_the_recipes_registrations_and_a_traceback_by_the_configs_exemptions(
    smoke_runner,
):
    checkout = smoke_runner.tmp / "aklr"
    (checkout / "aklr/plugins/sglang").mkdir(parents=True)
    (checkout / "aklr/plugins/sglang/__init__.py").write_text("")
    on = {"AKLR_ENABLE": "1", "AKLR_SRC": str(checkout), "AKLR_COMMIT": SHA, "AITER_MODE": "image"}
    # the recipe registers nothing served under the image's AITER, and the scheduler served nothing
    (smoke_runner.stubs / "miles.log").write_text(smoke_log(ops=()))
    code, verdict, output = smoke_runner(**on)
    assert (
        code == 0 and verdict["checks"]["expected_ops"]["pass"] and verdict["checks"]["startup_guard"]["pass"]
    ), output[-1500:]
    # a served kernel nobody registered fails it
    (smoke_runner.stubs / "miles.log").write_text(smoke_log())
    code, verdict, _ = smoke_runner(name="b", **on)
    assert code == 1 and failed(verdict) == ["expected_ops"]
    # SGLang's freeze_gc warning: a failure unless the exemption is handed down by name
    (smoke_runner.stubs / "miles.log").write_text(smoke_log(ops=(), extra=FREEZE_GC))
    code, verdict, _ = smoke_runner(name="c", **on)
    assert code == 1 and failed(verdict) == ["ran"]
    code, verdict, _ = smoke_runner(name="d", **on, SMOKE_TOLERATE="post-warmup freeze_gc failed")
    assert code == 0 and verdict["checks"]["ran"]["tolerance_applied"] is True


# ------------------------------------------------------------------ triage


def git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "a",
        "GIT_AUTHOR_EMAIL": "a@x",
        "GIT_COMMITTER_NAME": "a",
        "GIT_COMMITTER_EMAIL": "a@x",
    }
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env
    ).stdout.strip()


API = """@sglang_route(
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward", versions=("1.0.0",)
)
def _gdn_forward(): return op("gdn_decode@1.0")
"""
# an AKLR-shaped tree: a contract is declared by its package's contract.py and its schema files, a route by the
# string in its api.py; a README that names a contract, and another op's package beside it, declare nothing of it
FILES = {
    "aklr/plugins/sglang/models/qwen3_5/api.py": API,
    "aklr/plugins/sglang/models/qwen3_5/contract.py": 'GDN = OpContract(\n    contract_id="gdn_decode@1.0",\n)\n',
    "aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode_x/a.json": '{\n  "contract_id": "gdn_decode@1.0"\n}',
    "aklr/plugins/aiter/README.md": "An op is one computation, such as a 16-bit gemm (`gemm@1.0`).\n",
    "aklr/plugins/aiter/provider/__init__.py": "def provider(): pass\n",
    "aklr/plugins/aiter/provider/gemm/contract.py": 'GEMM = OpContract(\n    contract_id="gemm@1.0",\n)\n',
    "aklr/plugins/aiter/provider/gemm/selector.py": "def select(): pass\n",
    "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_bf16_m4096/k.json": '{\n  "name": "gemm_bf16_m4096",\n  "contract_id": "gemm@1.0"\n}',
    "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n64_k2048/k.json": '{\n  "name": "gemm_n64_k2048",\n  "contract_id": "gemm@1.0"\n}',
    "aklr/plugins/aiter/provider/attention/contract.py": 'ATTENTION = OpContract(\n    contract_id="attention@1.0",\n)\n',
    "aklr/plugins/aiter/provider/attention/impls/triton/attention_h16/k.json": '{\n  "contract_id": "attention@1.0"\n}',
    "aklr/plugins/aiter/provider/fused_moe/contract.py": 'MOE = OpContract(\n    contract_id="fused_moe@1.0",\n)\n',
    "aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_e256/k.json": '{\n  "contract_id": "fused_moe@1.0"\n}',
    "aklr/plugins/sglang/hook.py": "def install(): pass\n",
    "aklr/plugins/sglang/weight_epoch.py": "EPOCH = 0\n",
    "aklr/plugins/vllm/api.py": "x = 1\n",
    "docs/env.md": "docs\n",
}
GEMM_K = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_bf16_m4096/k.json"


@pytest.fixture
def history(tmp_path):
    """An AKLR-shaped repository with a green commit, and a way to add pull requests after it."""
    repo = tmp_path / "aklr"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    for path, text in FILES.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base (#1)")
    green = git(repo, "rev-parse", "HEAD")

    def merge(number: int, subject: str, *paths: str) -> str:
        for path in paths:
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            with open(repo / path, "a") as file:
                file.write(f"# change {number}\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", f"{subject} (#{number})")
        return git(repo, "rev-parse", "HEAD")

    return repo, green, merge


GDN_FORWARD = "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"


def leg_result(kind: str, state: str, result: dict, **more) -> dict:
    return {"kind": kind, "model": "Qwen3.5-35B-A3B-4layer", "arm": more.pop("arm", "on"), "gating": more.pop("gating", True),
            "state": state, "gpus": [0], "steps": [{"name": kind, "kind": kind, "state": state, "result": result}], **more}  # fmt: skip


RED = {"pass": False, "train/train_rollout_kl": {"pass": False, "limit": 0.0005, "by_step": {"0": 0.002, "1": 0.003}},
       "train/train_rollout_logprob_abs_diff": {"pass": True, "limit": 0.01, "by_step": {"0": 0.004, "1": 0.004}}}  # fmt: skip
TRACE = {"served": [{"contract": "gemm@1.0", "kernel_refs": ["flydsl:gemm_bf16_m4096:aaaaaaaaaaaa"]}],
         "fallback": [{"contract": "gdn_decode@1.0", "reasons": ["no_workload"]}],
         "routes": {GDN_FORWARD: {"fallback": ["no_workload"]}}}  # fmt: skip


def test_the_fingerprint_of_a_failed_run_names_what_failed_and_what_the_aklr_arms_served():
    legs = {
        "g1": leg_result("g1", "PASS", {"checks": {"1_ran": True}, "aklr_on": {
            "hooks": 9, "ops_served": ["gemm@1.0"], "kernels_served": {"gemm@1.0": ["flydsl:gemm_bf16_m4096:aaaaaaaaaaaa"]},
            "op_trace": {}, "plugin_trace": {}}}),
        SMOKE: leg_result("pruned_smoke", "FAIL", {"checks": {"ran": True, "red_lines": False}, "aklr_trace": TRACE,
                                                    "red_lines": RED, "served_errors": []}),
        f"{SMOKE}@off": leg_result("pruned_smoke", "PASS", {"checks": {"red_lines": True}, "red_lines": {
            "pass": True, "train/train_rollout_kl": {"pass": True, "limit": 0.0005, "by_step": {"0": 0.0001}}}},
            arm="off", gating=False),
    }  # fmt: skip
    found = triage.legs_fingerprint(legs)
    assert found["failed_legs"] == [SMOKE] and found["failed_stages"] == ["pruned_smoke"]
    assert found["failed_checks"] == [f"{SMOKE}:red_lines"]
    assert found["metrics_out_of_line"] == [{"leg": SMOKE, "metric": "train/train_rollout_kl", "limit": 0.0005,
                                             "by_step": {"0": 0.002, "1": 0.003}}]  # fmt: skip
    assert found["served"] == [
        {"contract": "gemm@1.0", "kernel_refs": ["flydsl:gemm_bf16_m4096:aaaaaaaaaaaa"]}
    ]
    assert found["fallback"] == [{"contract": "gdn_decode@1.0", "reasons": ["no_workload"]}]
    # a leg that is not gating (the control arm) is never among the failed, whatever its state
    assert triage.legs_fingerprint({**legs, f"{SMOKE}@off": {**legs[f"{SMOKE}@off"], "state": "FAIL"}})[
        "failed_legs"
    ] == [SMOKE]
    # what each leg served, and what the failed ones did: a number that moved in the smoke is the smoke's kernels'
    assert found["served_by_failed_legs"] == TRACE["served"]
    assert found["served_by_leg"]["g1"] == [
        {"contract": "gemm@1.0", "kernel_refs": ["flydsl:gemm_bf16_m4096:aaaaaaaaaaaa"]}
    ]


def test_the_fingerprint_keeps_a_vanished_gradient_a_metric_that_is_not_finite_and_what_the_probe_said():
    smoke = leg_result("pruned_smoke", "FAIL", {
        "checks": {"ran": True, "grad_norm": False, "finite_metrics": False, "expected_ops": False},
        "grad_norm": {"0": 0.0, "1": 0.0}, "aklr_trace": TRACE,
        "not_finite": [{"record": "step", "index": 1, "copy": 1, "metric": "train/loss", "value": "nan"}],
        "expected_ops": {"problems": ["[scheduler pid=41] gemm@1.0 m=1,n=2048,k=4096 by flydsl:gemm_bf16_m4096:aaaaaaaaaaaa: fallback"]}})  # fmt: skip
    shape = leg_result("g2_probe", "FAIL", {"not_hit": [{"kind": "committed", "contract_id": "gdn_decode@1.0", "scenario": "s",
                                                         "outcome": "PROBE_ERROR", "kernel_served": True, "served_kernel": "triton:s:c",
                                                         "error": "the target's kernel served the op's call, and the call through "
                                                                  "the layer did not finish: RuntimeError: HIP synchronize failed"}]})  # fmt: skip
    found = triage.legs_fingerprint({SMOKE: smoke, "g2_probe": shape})
    assert {
        "leg": SMOKE,
        "metric": "train/grad_norm",
        "limit": "finite and above 0",
        "by_step": {"0": 0.0, "1": 0.0},
    } in found["metrics_out_of_line"]
    assert {
        "leg": SMOKE,
        "metric": "train/loss",
        "limit": "finite",
        "by_step": {"1": "nan"},
        "record": "step",
    } in found["metrics_out_of_line"]
    assert found["expected_ops_errors"][0].startswith(f"{SMOKE}: [scheduler pid=41] gemm@1.0")
    (target,) = found["probe_not_hit"]
    assert (
        target["kernel_served"] is True
        and "HIP synchronize failed" in target["error"]
        and target["leg"] == "g2_probe"
    )


def failed_summary(fingerprint: dict, legs: dict | None = None) -> dict:
    blank = {"failed_legs": [SMOKE], "failed_stages": ["pruned_smoke"], "failed_checks": [], "hook_errors": [],
             "provider_errors": [], "weight_update_errors": [], "metrics_out_of_line": [], "probe_not_hit": [],
             "served": [], "fallback": [], "routes": {}}  # fmt: skip
    return {"track": "A", "verdict": "FAIL", "gpu_layout": "packed_8gpu", "aiter_mode": "stack", "node": "n1",
            "image": "img:1", "fingerprint": {**blank, **fingerprint},
            "legs": legs or {SMOKE: {"state": "FAIL", "kind": "pruned_smoke", "model": "Qwen3.5-35B-A3B-4layer"}}}  # fmt: skip


def run_triage(repo: Path, summary: dict, green: str, failed: str, **more) -> dict:
    handle = triage.Git(str(repo))
    return triage.triage(
        summary, handle.commits(green, failed), git=handle, last_green=green, failed=failed, **more
    )


RED_LINE = {"leg": SMOKE, "metric": "train/train_rollout_kl", "limit": 0.0005, "by_step": {"0": 0.002}}


def test_a_red_line_crossed_points_at_the_one_commit_that_touched_a_kernel_the_failed_leg_served(history):
    repo, green, merge = history
    merge(10, "docs: env", "docs/env.md")
    merge(11, "feat(vllm): a route", "aklr/plugins/vllm/api.py")
    culprit = merge(12, "perf(gemm): a faster bf16 kernel", GEMM_K)
    # an operator no AKLR-on arm served: it did not run, whatever it changed
    merge(
        13,
        "perf(fused_moe): new kernel",
        "aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_e256/k.json",
    )
    failed = merge(14, "test: more", "tests/test_x.py")
    summary = failed_summary({"failed_checks": [f"{SMOKE}:red_lines"], "served": TRACE["served"], "fallback": TRACE["fallback"],
                              "metrics_out_of_line": [RED_LINE]})  # fmt: skip
    result = run_triage(repo, summary, green, failed)
    assert result["failure"]["kinds"] == ["operator"] and result["verdict"] == "single_suspect"
    assert [(s["pr"], s["score"], s["sha"]) for s in result["suspects"]] == [(12, 100, culprit)]
    assert (
        "kernel flydsl:gemm_bf16_m4096:aaaaaaaaaaaa, served by a failed leg's AKLR-on arm"
        in result["suspects"][0]["why"][0]
    )
    aside = {c["pr"]: c["set_aside"] for c in result["set_aside"]}
    assert set(aside) == {10, 11, 13, 14}
    assert "no failed leg's AKLR-on arm served" in aside[13] and "outside the RL path" in aside[11]
    ticket = result["ticket_md"]
    assert "**One suspect: PR #12 by a**" in ticket and "`train/train_rollout_kl`" in ticket
    assert (
        f"gh workflow run rl-daily-ci.yaml --repo AMD-AGI/AKLR --ref main -f ref={culprit} -f stages=sweep,e2e"
        in ticket
    )
    assert "(the commit of pull request #12)" in ticket and "labels" not in ticket
    assert "overlay" not in ticket


def test_a_readme_that_names_the_contract_and_a_kernel_that_did_not_run_do_not_outrank_the_kernel_that_did(
    history,
):
    """The served operator is GEMM. A commit that only edits the aiter README (which names `gemm@1.0`), one that
    only changes an attention schema nobody served, one that changes another GEMM kernel than the served one, and
    the one that changed the served kernel: only the last is a suspect."""
    repo, green, merge = history
    merge(70, "docs(aiter): the op's five parts", "aklr/plugins/aiter/README.md")
    merge(
        71,
        "perf(attention): h16 kernel",
        "aklr/plugins/aiter/provider/attention/impls/triton/attention_h16/k.json",
    )
    merge(72, "perf(gemm): n64 kernel", "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n64_k2048/k.json")
    culprit = merge(73, "perf(gemm): bf16 m4096 kernel", GEMM_K)
    failed = merge(74, "docs", "docs/env.md")
    summary = failed_summary(
        {
            "failed_checks": [f"{SMOKE}:red_lines"],
            "served": TRACE["served"],
            "metrics_out_of_line": [RED_LINE],
        }
    )
    result = run_triage(repo, summary, green, failed)
    assert [(s["pr"], s["score"]) for s in result["suspects"]] == [(73, 100)] and result["suspects"][0][
        "sha"
    ] == culprit
    assert result["verdict"] == "single_suspect"
    aside = {c["pr"]: c["set_aside"] for c in result["set_aside"]}
    assert "outside the RL path" in aside[70]
    assert "did not run" in aside[71] and "did not run" in aside[72]
    # where GEMM lives is its own package, read from its declarations: not the directory of a file that names it
    places = {(place["kind"], place["at"]) for place in result["paths_of_the_failure"]}
    assert places == {
        ("kernel", "/impls/flydsl/gemm_bf16_m4096/"),
        ("code", "aklr/plugins/aiter/provider/gemm/"),
    }


def test_the_code_of_a_served_contract_is_the_failures_as_its_served_kernel_is(history):
    repo, green, merge = history
    merge(75, "refactor(gemm): selector", "aklr/plugins/aiter/provider/gemm/selector.py")
    failed = merge(76, "refactor(aiter): provider", "aklr/plugins/aiter/provider/__init__.py")
    summary = failed_summary(
        {
            "failed_checks": [f"{SMOKE}:red_lines"],
            "served": TRACE["served"],
            "metrics_out_of_line": [RED_LINE],
        }
    )
    result = run_triage(repo, summary, green, failed)
    # the selector decides which kernel serves a point; the provider is a lifecycle file whatever failed
    assert [(s["pr"], s["score"]) for s in result["suspects"]] == [(75, 100), (76, 60)]
    assert "code of contract gemm@1.0" in result["suspects"][0]["why"][0]


def test_a_gradient_that_vanished_and_a_gate_that_failed_name_what_the_failed_leg_itself_served(history):
    repo, green, merge = history
    gemm = merge(80, "perf(gemm): kernel", GEMM_K)
    moe = merge(
        81,
        "perf(fused_moe): kernel",
        "aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_e256/k.json",
    )
    other = "pruned_smoke:GLM-5-4layer"
    by_leg = {
        SMOKE: TRACE["served"],
        other: [{"contract": "fused_moe@1.0", "kernel_refs": ["flydsl:fused_moe_e256:bbbbbbbbbbbb"]}],
    }
    everything = [*TRACE["served"], *by_leg[other]]
    # the gradient vanished in the Qwen smoke, which ran GEMM: the MoE kernel another model's smoke ran is not named
    grad = {
        "leg": SMOKE,
        "metric": "train/grad_norm",
        "limit": "finite and above 0",
        "by_step": {"0": 0.0, "1": 0.0},
    }
    summary = failed_summary({"failed_checks": [f"{SMOKE}:grad_norm"], "metrics_out_of_line": [grad], "served": everything,
                              "served_by_failed_legs": by_leg[SMOKE], "served_by_leg": by_leg})  # fmt: skip
    result = run_triage(repo, summary, green, moe)
    assert result["failure"]["kinds"] == ["operator"] and result["failure"]["named_kernels"] == [
        "flydsl:gemm_bf16_m4096:aaaaaaaaaaaa"
    ]
    assert [(s["pr"], s["sha"]) for s in result["suspects"]] == [
        (80, gemm)
    ] and "`train/grad_norm`" in result["ticket_md"]
    # the other model's smoke failing names its own
    summary = failed_summary({"failed_legs": [other], "failed_checks": [f"{other}:red_lines"], "served": everything,
                              "metrics_out_of_line": [{**RED_LINE, "leg": other}], "served_by_failed_legs": by_leg[other]},
                             {other: {"state": "FAIL", "kind": "pruned_smoke", "model": "GLM-5-4layer"}})  # fmt: skip
    assert [s["pr"] for s in run_triage(repo, summary, green, moe)["suspects"]] == [81]
    # G2 alone: the gate's own AKLR-on arm, with the kernel its evidence now carries
    legs = {"g2_probe": {"state": "FAIL", "kind": "g2_probe", "gating": True, "model": "Qwen3.5-35B-A3B-4layer", "steps": [
        {"name": "g2", "kind": "g2", "state": "FAIL", "result": {
            "checks": {"2_same_rows_as_aklr_off": False},
            "aklr_on": {"hooks": 9, "ops_served": ["gemm@1.0"], "kernels_served": {"gemm@1.0": ["flydsl:gemm_bf16_m4096:aaaaaaaaaaaa"]}}}}]}}  # fmt: skip
    g2 = run_triage(repo, {"track": "A", "legs": legs, "fingerprint": {}}, green, moe)
    assert g2["failure"]["kinds"] == ["operator"] and g2["failure"]["named_kernels"] == [
        "flydsl:gemm_bf16_m4096:aaaaaaaaaaaa"
    ]
    assert [s["pr"] for s in g2["suspects"]] == [80]


def test_an_expected_operator_that_was_not_served_is_an_operators_failure(history):
    repo, green, merge = history
    selector = merge(85, "refactor(gemm): selector", "aklr/plugins/aiter/provider/gemm/selector.py")
    error = f"{SMOKE}: [scheduler pid=41] gemm@1.0 m=1,n=2048,k=4096 by flydsl:gemm_bf16_m4096:aaaaaaaaaaaa: fallback"
    summary = failed_summary({"failed_checks": [f"{SMOKE}:expected_ops"], "expected_ops_errors": [error],
                              "probe_not_hit": [{"contract_id": "gemm@1.0", "scenario": "gemm_bf16_m4096", "outcome": "FALLBACK",
                                                 "reason": "not_qualified"}]})  # fmt: skip
    result = run_triage(repo, summary, green, selector)
    assert result["failure"]["kinds"] == ["operator"] and result["suspects"][0]["pr"] == 85
    assert "Expected operator: " + error in result["ticket_md"]


def test_hooks_that_did_not_apply_rank_the_route_and_the_lifecycle_files_and_list_every_candidate(history):
    repo, green, merge = history
    hook = merge(20, "refactor(sglang): hook install", "aklr/plugins/sglang/hook.py")
    both = merge(
        21,
        "feat(qwen3_5): gdn route",
        "aklr/plugins/sglang/models/qwen3_5/api.py",
        "aklr/plugins/sglang/weight_epoch.py",
    )
    merge(22, "perf(gemm): kernel", GEMM_K)
    failed = merge(23, "docs", "docs/env.md")
    error = (f"{SMOKE}: [scheduler pid=5] applied 8/9 hooks and names 8, without "
             "['sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward']")  # fmt: skip
    result = run_triage(
        repo, failed_summary({"failed_checks": [f"{SMOKE}:served"], "hook_errors": [error]}), green, failed
    )
    assert result["failure"]["kinds"] == ["lifecycle"]
    assert result["failure"]["named_routes"] == ["sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"]
    # the commit that touched the route's own file and a lifecycle file, then the one that touched hook.py, then
    # the operator, which a lifecycle failure does not set aside
    assert [(s["pr"], s["score"]) for s in result["suspects"]] == [(21, 160), (20, 60), (22, 10)]
    assert result["suspects"][0]["sha"] == both and result["suspects"][1]["sha"] == hook
    assert result["verdict"] == "single_suspect", "100 ahead of the next"
    assert (
        "route of sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward" in result["suspects"][0]["why"][0]
    )


def test_two_commits_on_the_same_lifecycle_files_are_candidates_the_later_one_first(history):
    repo, green, merge = history
    first = merge(30, "fix(sglang): epoch on ipc", "aklr/plugins/sglang/weight_epoch.py")
    second = merge(31, "refactor(sglang): hooks", "aklr/plugins/sglang/hook.py")
    failed = merge(32, "feat(vllm)", "aklr/plugins/vllm/api.py")
    legs = {"g1": {"state": "FAIL", "kind": "g1", "model": "Qwen3.5-35B-A3B-4layer"}}
    summary = failed_summary({"failed_legs": ["g1"], "failed_stages": ["g1"], "failed_checks": ["g1:2_scores_follow_the_weights"],
                              "weight_update_errors": ["g1: 2_scores_follow_the_weights"]}, legs)  # fmt: skip
    result = run_triage(repo, summary, green, failed)
    assert result["verdict"] == "multiple_candidates"
    assert [(s["pr"], s["score"], s["rank"]) for s in result["suspects"]] == [(31, 60, 1), (30, 60, 2)]
    assert [s["sha"] for s in result["suspects"]] == [second, first]
    ticket = result["ticket_md"]
    assert "Several candidates" in ticket and "- Failed legs: `g1`" in ticket
    assert "# 2. Track A has no command-line entry of its own" in ticket
    assert ticket.count("gh workflow run rl-daily-ci.yaml") == 2, (
        "the first candidate's block, and a line for the next"
    )


def test_a_probe_target_that_was_not_hit_names_its_contracts_package(history):
    repo, green, merge = history
    merge(40, "perf(gemm): kernel", GEMM_K)
    schema = merge(
        41, "perf(gdn): decode schema", "aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode_x/a.json"
    )
    legs = {"g2_probe": {"state": "FAIL", "kind": "g2_probe", "model": "Qwen3.5-35B-A3B-4layer"}}
    summary = failed_summary({"failed_legs": ["g2_probe"], "failed_stages": ["g2_probe"],
                              "probe_not_hit": [{"contract_id": "gdn_decode@1.0", "scenario": "gdn_decode_x",
                                                 "outcome": "FALLBACK", "reason": "not_qualified"}]}, legs)  # fmt: skip
    result = run_triage(repo, summary, green, schema)
    assert result["verdict"] == "single_suspect" and result["suspects"][0]["pr"] == 41
    assert "the schema of a probe target that was not hit (gdn_decode_x)" in result["suspects"][0]["why"][0]
    assert {c["pr"] for c in result["set_aside"]} == {40}


def test_a_line_the_control_arm_crossed_too_and_a_probe_that_could_not_call_name_no_commit(history):
    repo, green, merge = history
    merge(45, "perf(gemm): kernel", GEMM_K)
    failed = merge(46, "refactor(sglang): hooks", "aklr/plugins/sglang/hook.py")
    line = {
        "leg": SMOKE,
        "metric": "train/train_rollout_logprob_abs_diff",
        "limit": 0.01,
        "by_step": {"0": 0.016},
    }
    legs = {SMOKE: {"state": "FAIL", "kind": "pruned_smoke", "model": "Qwen3.5-35B-A3B-4layer", "vs_control": {"metrics": {
                "train/train_rollout_logprob_abs_diff": {"crossed_by_control_too": True}}}},
            "g2_probe": {"state": "FAIL", "kind": "g2_probe", "steps": [{"kind": "g2", "state": "PASS"}, {"kind": "probe", "state": "FAIL"}]}}  # fmt: skip
    summary = failed_summary({"failed_legs": ["g2_probe", SMOKE], "failed_stages": ["g2_probe", "pruned_smoke"],
                              "metrics_out_of_line": [line], "served": TRACE["served"],
                              "probe_not_hit": [{"contract_id": "gdn_decode@1.0", "scenario": "s", "outcome": "PROBE_ERROR"}]}, legs)  # fmt: skip
    result = run_triage(repo, summary, green, failed)
    assert result["failure"]["kinds"] == ["not_a_commit"] and result["verdict"] == "not_a_commit"
    assert result["failure"]["metrics_out_of_line"] == [] and result["failure"]["crossed_by_control_too"] == [
        line
    ]
    assert (
        "**No commit is named.**" in result["ticket_md"]
        and "Out of line with AKLR off too" in result["ticket_md"]
    )
    assert "Probe could not make the call: `gdn_decode@1.0`" in result["ticket_md"]
    # the same line crossed by the AKLR-on arm alone is an operator's to answer for
    legs[SMOKE]["vs_control"]["metrics"]["train/train_rollout_logprob_abs_diff"]["crossed_by_control_too"] = (
        False
    )
    alone = run_triage(repo, summary, green, failed)
    assert alone["failure"]["kinds"] == ["operator"] and alone["suspects"][0]["pr"] == 45
    # a probe call that raised after the target's kernel had served it is not the probe's to answer for alone: the
    # kernel is named, and what was raised is in the ticket
    legs[SMOKE]["vs_control"]["metrics"]["train/train_rollout_logprob_abs_diff"]["crossed_by_control_too"] = (
        True
    )
    summary["fingerprint"]["probe_not_hit"] = [{"contract_id": "gdn_decode@1.0", "scenario": "gdn_decode_x", "outcome": "PROBE_ERROR",
                                                "kernel_served": True, "served_kernel": "triton:gdn_decode_x:cccccccccccc",
                                                "error": "the target's kernel served the op's call, and the call through the "
                                                         "layer did not finish: RuntimeError: HIP synchronize failed"}]  # fmt: skip
    schema = merge(
        47, "perf(gdn): decode kernel", "aklr/plugins/sglang/models/qwen3_5/impls/triton/gdn_decode_x/a.json"
    )
    faulted = run_triage(repo, summary, green, schema)
    assert faulted["failure"]["kinds"] == ["operator"] and faulted["suspects"][0]["pr"] == 47
    assert (
        "HIP synchronize failed" in faulted["ticket_md"] and "the probe's fault" not in faulted["ticket_md"]
    )


def test_a_range_without_a_commit_on_the_rl_path_points_at_what_else_changed(history):
    repo, green, merge = history
    failed = merge(50, "docs", "docs/env.md")
    summary = failed_summary(
        {"failed_checks": [f"{SMOKE}:ran"]}, {SMOKE: {"state": "ERROR", "kind": "pruned_smoke"}}
    )
    result = run_triage(
        repo, summary, green, failed, green_summary={**summary, "image": "img:0", "node": "n1"}
    )
    assert result["verdict"] == "no_suspect_in_range" and result["suspects"] == []
    assert result["environment_changes"] == ["image: 'img:0' -> 'img:1'"]
    assert (
        "No commit of the range touches the RL path" in result["ticket_md"] and "img:0" in result["ticket_md"]
    )


def test_triages_command_line_reads_a_summary_and_a_repository_and_writes_the_ticket(
    history, tmp_path, capsys
):
    repo, green, merge = history
    failed = merge(60, "refactor(sglang): hooks", "aklr/plugins/sglang/hook.py")
    summary = tmp_path / "track_a_summary.json"
    summary.write_text(
        json.dumps(failed_summary({"hook_errors": [f"{SMOKE}: no `aklr applied` line of role scheduler"]}))
    )
    out = tmp_path / "ticket.md"
    code = triage.main(["--summary", str(summary), "--last-green", green[:10], "--failed", "HEAD", "--repo", str(repo),
                        "--out-md", str(out), "--out-json", str(tmp_path / "triage.json")])  # fmt: skip
    assert code == 0 and json.loads(capsys.readouterr().out)["suspects"][0]["pr"] == 60
    assert out.read_text().startswith(f"# Daily RL CI Track A failed at `{failed[:12]}`")
    assert json.loads((tmp_path / "triage.json").read_text())["failed_sha"] == failed
    assert (
        triage.main(
            ["--summary", str(summary), "--last-green", "nope", "--failed", "HEAD", "--repo", str(repo)]
        )
        == 2
    )
