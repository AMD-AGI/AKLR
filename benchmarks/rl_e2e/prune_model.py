#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A model cut to a few layers that a rollout engine and a trainer treat as the full one.

What AKLR serves is decided per layer, by the layer's type and the shapes of its tensors, so a check of the RL loop
does not need the whole model. A recipe (recipes/pruned_models/) names the layers to keep. They are written with the
embeddings, the final norm, the head and the tokenizer, every tensor's bytes untouched, and a config of that many
layers.

    prune_model.py build --recipe R --source DIR --out DIR    by an admin, once: cut the full checkpoint
    prune_model.py check --model DIR                          pod_setup.sh, on the copy a job runs
    prune_model.py miles-args --recipe R --model-args "..."   the full model's Megatron arguments, for the cut

`build` refuses a cut that loses a kind of layer. It leaves the full model's config and the kept tensors' shapes in
pruned_model.json, against which `check` holds the directory: exit 1 when they differ.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import struct
import sys
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[1]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import read_json, write_json

PROVENANCE = "pruned_model.json"
INDEX = "model.safetensors.index.json"
SHARD_BYTES = 4 << 30
COPY_CHUNK = 64 << 20


def tensor_table(directory: Path) -> dict[str, dict]:
    """Every tensor of a checkpoint directory, from the safetensors headers: {name: {dtype, shape, file, start,
    nbytes}}."""
    table = {}
    for path in sorted(directory.glob("*.safetensors")):
        with open(path, "rb") as file:
            (length,) = struct.unpack("<Q", file.read(8))
            header = json.loads(file.read(length))
        header.pop("__metadata__", None)
        for name, entry in header.items():
            begin, end = entry["data_offsets"]
            table[name] = {
                "dtype": entry["dtype"],
                "shape": entry["shape"],
                "file": path.name,
                "start": 8 + length + begin,
                "nbytes": end - begin,
            }
    if not table:
        raise ValueError(f"{directory} holds no safetensors file")
    return table


def signature(entry: dict) -> list:
    return [entry["dtype"], entry["shape"]]


def write_shard(path: Path, source: Path, tensors: dict[str, dict]) -> None:
    """One safetensors file of tensors copied from the source's files: {new name: its entry in the source}."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, entry in tensors.items():
        end = offset + entry["nbytes"]
        header[name] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [offset, end]}
        offset = end
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        for name, entry in tensors.items():
            with open(source / entry["file"], "rb") as file:
                file.seek(entry["start"])
                left = entry["nbytes"]
                while left:
                    chunk = file.read(min(COPY_CHUNK, left))
                    if not chunk:
                        raise ValueError(f"{source / entry['file']} ends before {name} does")
                    out.write(chunk)
                    left -= len(chunk)


def layer_name(recipe: dict, index: int) -> str:
    """The prefix of a layer's tensors."""
    return recipe["layers"]["prefix"].replace("{i}", str(index))


def split_layers(table: dict[str, dict], recipe: dict) -> tuple[dict[int, dict[str, dict]], dict[str, dict]]:
    """The tensors by layer ({index: {the name after the layer's prefix: entry}}), and those of no layer."""
    before, after = recipe["layers"]["prefix"].split("{i}")
    pattern, layers, rest = re.compile(re.escape(before) + r"(\d+)" + re.escape(after) + "(.*)"), {}, {}
    for name, entry in table.items():
        if match := pattern.fullmatch(name):
            layers.setdefault(int(match[1]), {})[match[2]] = entry
        else:
            rest[name] = entry
    return layers, rest


def pruned_config(config: dict, keep: list[int]) -> dict:
    out = copy.deepcopy(config)
    text = out["text_config"]
    text["layer_types"] = [text["layer_types"][index] for index in keep]
    text["num_hidden_layers"] = len(keep)
    return out


def cut_problems(config: dict, layers: dict[int, dict], keep: list[int]) -> list[str]:
    """Why the kept layers are not the full model cut down."""
    count = config["text_config"]["num_hidden_layers"]
    if sorted(layers) != list(range(count)):
        return [f"the checkpoint has tensors of {len(layers)} layers, its config says {count}"]
    kinds = [set(layers[index]) for index in keep]
    lost = [index for index, tensors in sorted(layers.items()) if set(tensors) not in kinds]
    problems = [f"no kept layer has the tensors of layers {lost}: a kind of layer is lost"] if lost else []
    # SGLang makes every full_attention_interval-th layer a full attention one, where Miles reads layer_types
    text = pruned_config(config, keep)["text_config"]
    interval = text["full_attention_interval"]
    derived = [
        "linear_attention" if (index + 1) % interval else "full_attention" for index in range(len(keep))
    ]
    if text["layer_types"] != derived:
        problems.append(
            f"the kept layers are {text['layer_types']}, and SGLang would build {derived} from "
            f"full_attention_interval={interval}"
        )
    return problems


def build(recipe: dict, source: Path, out: Path) -> dict:
    """Write the pruned model to `out`, a new directory, and check it."""
    config, table = read_json(source / "config.json"), tensor_table(source)
    keep = recipe["layers"]["keep"]
    layers, rest = split_layers(table, recipe)
    if problems := cut_problems(config, layers, keep):
        raise ValueError(f"{recipe['name']}: " + "; ".join(problems))
    rest = {name: entry for name, entry in rest.items() if not name.startswith(tuple(recipe["drop_tensors"]))}
    tensors = dict(sorted(rest.items()))
    for new, old in enumerate(keep):
        tensors |= {layer_name(recipe, new) + suffix: entry for suffix, entry in sorted(layers[old].items())}
    shards: list[dict[str, dict]] = [{}]
    for name, entry in tensors.items():
        if shards[-1] and sum(e["nbytes"] for e in shards[-1].values()) + entry["nbytes"] > SHARD_BYTES:
            shards.append({})
        shards[-1][name] = entry

    out.mkdir(parents=True)
    weight_map = {}
    for number, shard in enumerate(shards, 1):
        file = f"model-{number:05d}-of-{len(shards):05d}.safetensors"
        write_shard(out / file, source, shard)
        weight_map |= dict.fromkeys(shard, file)
    size = sum(entry["nbytes"] for entry in tensors.values())
    write_json(out / INDEX, {"metadata": {"total_size": size}, "weight_map": weight_map})
    write_json(out / "config.json", pruned_config(config, keep))
    for path in source.iterdir():
        # the tokenizer, the templates and the other configs; the full model's card would describe the cut wrongly
        is_own = path.suffix == ".safetensors" or path.name in (INDEX, "config.json", "README.md")
        if path.is_file() and not is_own and not path.name.startswith("."):
            shutil.copyfile(path, out / path.name)
    write_json(
        out / PROVENANCE,
        {
            "name": recipe["name"],
            "recipe": recipe,
            "source": {
                "config": config,
                "kept_layers": {
                    old: {suffix: signature(entry) for suffix, entry in layers[old].items()} for old in keep
                },
                "kept_tensors": {name: signature(entry) for name, entry in rest.items()},
            },
        },
    )
    return check(out)


def check(model: Path) -> dict:
    """The directory against its own provenance: every tensor with the full model's dtype and shape, whole files,
    and a config that differs in the layers alone."""
    provenance = read_json(model / PROVENANCE)
    recipe, source = provenance["recipe"], provenance["source"]
    keep, table = recipe["layers"]["keep"], tensor_table(model)
    expected = dict(source["kept_tensors"])
    for new, old in enumerate(keep):
        for suffix, kept in source["kept_layers"][str(old)].items():
            expected[layer_name(recipe, new) + suffix] = kept
    found = {name: signature(entry) for name, entry in table.items()}
    problems = [
        f"{name} is {found.get(name, 'absent')}, and {expected.get(name, 'absent')} in the full model"
        for name in sorted(found.keys() | expected.keys())
        if found.get(name) != expected.get(name)
    ]
    if read_json(model / "config.json") != pruned_config(source["config"], keep):
        problems.append("config.json is not the full model's with the kept layers")
    if read_json(model / INDEX)["weight_map"] != {name: entry["file"] for name, entry in table.items()}:
        problems.append(f"{INDEX} does not name the tensors the files hold")
    for file in sorted({entry["file"] for entry in table.values()}):
        end = max(e["start"] + e["nbytes"] for e in table.values() if e["file"] == file)
        if (size := (model / file).stat().st_size) != end:
            problems.append(f"{file} is {size} bytes, its header ends its tensors at {end}")
    return {"name": provenance["name"], "pass": not problems, "problems": problems}


def miles_args(recipe: dict, line: str) -> str:
    """The recipe's `miles` rules on the full model's Megatron arguments: `count_args` take the number of kept
    layers, `per_layer_args` ([1,1,...], an entry a layer) keep theirs, `drop_args` go with their values."""
    rules, keep = recipe["miles"], recipe["layers"]["keep"]
    out, seen = [], set()
    for argument in re.split(r"\s+(?=--)", line.strip()):
        flag, _, value = argument.partition(" ")
        seen.add(flag)
        if flag in rules["drop_args"]:
            continue
        if flag in rules["count_args"]:
            argument = f"{flag} {len(keep)}"
        elif flag in rules["per_layer_args"]:
            listed = value.strip("[]").split(",")
            argument = f"{flag} [{','.join(listed[index] for index in keep)}]"
        out.append(argument)
    if absent := {*rules["count_args"], *rules["per_layer_args"]} - seen:
        raise ValueError(f"the full model's arguments have no {sorted(absent)}: {line!r}")
    return " ".join(out)


def main(argv: list[str] | None = None) -> int:
    import yaml

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("build")
    sub.add_argument("--recipe", required=True, type=Path)
    sub.add_argument("--source", required=True, type=Path, help="the full checkpoint's directory")
    sub.add_argument("--out", required=True, type=Path)
    sub = commands.add_parser("check")
    sub.add_argument("--model", required=True, type=Path)
    sub = commands.add_parser("miles-args")
    sub.add_argument("--recipe", required=True, type=Path)
    sub.add_argument("--model-args", required=True, help="what Miles's model_args_utils.py prints")
    args = parser.parse_args(argv)
    recipe = None if args.command == "check" else yaml.safe_load(args.recipe.read_text())
    if args.command == "miles-args":
        print(miles_args(recipe, args.model_args))
        return 0
    result = check(args.model) if args.command == "check" else build(recipe, args.source, args.out)
    print(json.dumps(result))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
