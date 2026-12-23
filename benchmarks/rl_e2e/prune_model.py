#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Isomorphic pruned checkpoints: a model of 2 to 6 layers that an RL run treats as the full one.

A daily RL check cannot load a model of hundreds of billions of parameters, and does not need to: what AKLR
serves is decided per layer, by the layer's type and the shapes of its tensors. A recipe (recipes/pruned_models/)
names which layers of the full checkpoint to keep, and this tool writes them out with the embeddings, the final
norm, the head, the tokenizer and a config of that many layers. Two things must hold of the result, and are
checked on the files written, not on the plan:

  1. the mix of layer types is the full model's: every type of layer the full config has is among the kept ones,
     in the counts the recipe states, each kept layer carries the type and exactly the tensors of the layer it was
     cut from, and the pruned config says of each layer what the full config said of its source. Two readings
     guard what a config's lists do not say: every set of tensor names a layer of the full checkpoint has must
     be some kept layer's (a layer with a module of its own is a type, whatever the config calls it), and a field
     a loader derives the types from by arithmetic instead (`layers.must_agree`: Qwen3.5's
     full_attention_interval, which SGLang reads where Miles reads layer_types) must give the same types;
  2. every tensor a kernel sees has the full model's shape and dtype: no field of the recipe's `shape_fields`
     differs in the config, and no tensor differs from its source. The one exception is a reduction the recipe
     declares by name (fewer experts for a model whose router does not fit one node), which is carried into the
     result and its provenance, so that nobody reads the pruned model's coverage as the full shape's.

Weights are cut from the full checkpoint (`build --source DIR`: byte ranges copied between safetensors files, so
any dtype goes through untouched and nothing is loaded), or drawn at a fixed seed where there is no checkpoint to
cut from (`build --init random`: the names, shapes and dtypes from the full checkpoint's headers or a manifest of
them). The result carries `pruned_model.json`: the recipe, the source's config and the kept tensors' source
shapes, so `check` needs only the pruned directory.

    prune_model.py plan     --recipe R --source DIR            what would be kept, and its size; reads headers only
    prune_model.py manifest --source DIR --out manifest.json   the full checkpoint's tensor table
    prune_model.py build    --recipe R --source DIR --out DIR [--init slice|random] [--seed N] [--manifest F]
    prune_model.py check    --model DIR [--recipe R] [--source DIR] [--out-json F]
    prune_model.py miles-args --recipe R --model-args "<the full model's Megatron args>"
                                                               the pruned model's, for Miles's converter and trainer

Exit 0 when the invariants hold, 1 when they do not, 2 when the recipe or the source cannot be read.
Standard library and PyYAML; numpy only for --init random.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import struct
import sys
from pathlib import Path

TOOL_VERSION = 1
PROVENANCE = "pruned_model.json"
INDEX = "model.safetensors.index.json"
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
}  # fmt: skip
# what goes with the weights: the tokenizer, the templates and the other configs of the source directory. Not the
# weights and their index, and not the full model's card, which would describe this directory wrongly
NOT_COPIED = re.compile(
    r"\.safetensors$|\.bin$|\.pt$|\.pth$|\.gguf$|^model\.safetensors\.index\.json$|^README|^\."
)
LAYER_KINDS = ("per_layer_list", "leading_count", "index_list")
COPY_CHUNK = 64 << 20


class RecipeError(ValueError):
    """The recipe, or the source it is applied to, cannot be read as one."""


# ------------------------------------------------------------------ safetensors, as bytes


def read_header(path: Path) -> tuple[dict, int]:
    """A safetensors file's tensors ({name: {dtype, shape, data_offsets}}) and where its data starts."""
    with open(path, "rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(length))
    header.pop("__metadata__", None)
    return header, 8 + length


def tensor_bytes(dtype: str, shape: list[int]) -> int:
    if dtype not in DTYPE_BYTES:
        raise RecipeError(f"dtype {dtype!r} is not one this tool knows the size of")
    count = 1
    for dim in shape:
        count *= dim
    return count * DTYPE_BYTES[dtype]


def tensor_table(directory: Path) -> dict[str, dict]:
    """Every tensor of a checkpoint directory: {name: {dtype, shape, file, start, nbytes}}; headers only."""
    table: dict[str, dict] = {}
    files = sorted(Path(directory).glob("*.safetensors"))
    if not files:
        raise RecipeError(f"{directory} holds no safetensors file")
    for path in files:
        header, data_start = read_header(path)
        for name, entry in header.items():
            begin, end = entry["data_offsets"]
            if name in table:
                raise RecipeError(f"tensor {name} is in {table[name]['file']} and in {path.name}")
            if end - begin != tensor_bytes(entry["dtype"], entry["shape"]):
                raise RecipeError(
                    f"{path.name}: {name} spans {end - begin} bytes, its shape and dtype say otherwise"
                )
            table[name] = {
                "dtype": entry["dtype"],
                "shape": list(entry["shape"]),
                "file": path.name,
                "start": data_start + begin,
                "nbytes": end - begin,
            }
    return table


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], object]]) -> None:
    """One safetensors file of (name, dtype, shape, data): data is bytes, or (source path, start, nbytes) to copy."""
    header, offset = {}, 0
    for name, dtype, shape, _data in tensors:
        size = tensor_bytes(dtype, shape)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    text = json.dumps({"__metadata__": {"format": "pt"}, **header}, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as out:
        out.write(struct.pack("<Q", len(text)))
        out.write(text)
        for name, dtype, shape, data in tensors:
            size = tensor_bytes(dtype, shape)
            if isinstance(data, (bytes, bytearray, memoryview)):
                if len(data) != size:
                    raise RecipeError(f"{name}: {len(data)} bytes given, {size} wanted")
                out.write(data)
                continue
            source, start, nbytes = data
            if nbytes != size:
                raise RecipeError(f"{name}: {nbytes} bytes to copy, {size} wanted")
            with open(source, "rb") as file:
                file.seek(start)
                left = nbytes
                while left:
                    chunk = file.read(min(COPY_CHUNK, left))
                    if not chunk:
                        raise RecipeError(f"{source} ends before {name} does: the file is cut short")
                    out.write(chunk)
                    left -= len(chunk)
    part.rename(path)


# ------------------------------------------------------------------ the recipe


def load_recipe(path: str | Path) -> dict:
    import yaml

    try:
        recipe = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as e:
        raise RecipeError(f"{path}: {e}") from e
    problems = recipe_problems(recipe)
    if problems:
        raise RecipeError(f"{path}: " + "; ".join(problems))
    return recipe


def recipe_problems(recipe) -> list[str]:
    if not isinstance(recipe, dict):
        return ["the recipe is not a mapping"]
    found = [
        f"`{name}` is missing" for name in ("name", "source", "layers", "shape_fields") if name not in recipe
    ]
    if found:
        return found
    layers = recipe["layers"]
    if not isinstance(layers, dict):
        return ["`layers` is not a mapping"]
    found += [f"`layers.{name}` is missing" for name in ("prefix", "count_field", "types", "keep", "expect_mix")
              if name not in layers]  # fmt: skip
    if found:
        return found
    if "{i}" not in layers["prefix"]:
        found.append("`layers.prefix` has no {i} for the layer's index")
    keep = layers["keep"]
    if not (isinstance(keep, list) and keep and all(type(i) is int and i >= 0 for i in keep)):
        found.append("`layers.keep` is not a list of layer indices")
    elif sorted(set(keep)) != keep:
        found.append(
            "`layers.keep` is not in ascending order without repeats: a layer keeps its place in the stack"
        )
    elif not 2 <= len(keep) <= 6:
        found.append(f"`layers.keep` names {len(keep)} layers: a pruned model has 2 to 6")
    types = layers["types"]
    if not (isinstance(types, list) and types):
        found.append("`layers.types` is not a list of where a layer's type is read from")
    else:
        for source in types:
            if (
                not isinstance(source, dict)
                or source.get("kind") not in LAYER_KINDS
                or not source.get("field")
            ):
                found.append(
                    f"`layers.types` entry {source!r}: a `field` and a `kind` of {list(LAYER_KINDS)}"
                )
            elif source["kind"] != "per_layer_list" and len(source.get("names", ())) != 2:
                found.append(f"`layers.types` entry of {source['field']}: `names` [in, out] of the two types")
    for source in layers.get("must_agree") or ():
        if (
            not isinstance(source, dict)
            or source.get("kind") != "interval"
            or not source.get("field")
            or len(source.get("names", ())) != 2
        ):
            found.append(
                f"`layers.must_agree` entry {source!r}: a `field`, kind `interval` and `names` [every n-th, others]"
            )
    if layers.get("trailing_layers", "refuse") not in ("refuse", "drop", "keep"):
        found.append("`layers.trailing_layers` is one of refuse, drop, keep")
    mix = layers["expect_mix"]
    if not (isinstance(mix, dict) and mix and all(type(n) is int and n > 0 for n in mix.values())):
        found.append("`layers.expect_mix` is not {type: count}")
    elif isinstance(keep, list) and sum(mix.values()) != len(keep):
        found.append(f"`layers.expect_mix` counts {sum(mix.values())} layers, `layers.keep` {len(keep)}")
    if not (isinstance(recipe["shape_fields"], list) and recipe["shape_fields"]):
        found.append("`shape_fields` is not a list of config fields")
    for reduction in recipe.get("declared_reductions") or ():
        if not isinstance(reduction, dict) or not all(reduction.get(k) for k in ("field", "to", "reason")):
            found.append(f"declared reduction {reduction!r}: `field`, `to` and `reason`")
        elif not (reduction.get("slice_rows") or reduction.get("drop_indexed")):
            found.append(
                f"declared reduction of {reduction['field']}: `slice_rows` or `drop_indexed` say which tensors"
            )
    return found


def recipe_digest(recipe: dict) -> str:
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def lm_config(config: dict, recipe: dict) -> dict:
    """The part of a config that describes the language model's layers (`source.config_key`, else all of it)."""
    key = recipe["source"].get("config_key") or ""
    part = config
    for name in filter(None, key.split(".")):
        if not isinstance(part.get(name), dict):
            raise RecipeError(f"the config has no `{key}`")
        part = part[name]
    return part


def get_field(config: dict, dotted: str):
    part = config
    for name in dotted.split("."):
        if not isinstance(part, dict) or name not in part:
            raise RecipeError(f"the config has no `{dotted}`")
        part = part[name]
    return part


def set_field(config: dict, dotted: str, value) -> None:
    *parents, last = dotted.split(".")
    part = config
    for name in parents:
        part = part[name]
    part[last] = value


def layer_types(lm: dict, recipe: dict) -> list[str]:
    """The type of every layer of a config, as the recipe's `layers.types` read it: one label a source, joined."""
    count = get_field(lm, recipe["layers"]["count_field"])
    labels: list[list[str]] = [[] for _ in range(count)]
    for source in recipe["layers"]["types"]:
        value, kind = get_field(lm, source["field"]), source["kind"]
        if kind == "per_layer_list":
            if not isinstance(value, list) or len(value) != count:
                raise RecipeError(f"`{source['field']}` is not a list of {count} layers' types")
            for index in range(count):
                labels[index].append(str(value[index]))
        elif kind == "leading_count":
            if type(value) is not int or not 0 <= value <= count:
                raise RecipeError(f"`{source['field']}` is not a count of leading layers")
            for index in range(count):
                labels[index].append(source["names"][0 if index < value else 1])
        else:
            base = int(source.get("base", 0))
            if not isinstance(value, list) or not all(
                type(i) is int and base <= i < count + base for i in value
            ):
                raise RecipeError(f"`{source['field']}` is not a list of layer indices from {base}")
            listed = {i - base for i in value}
            for index in range(count):
                labels[index].append(source["names"][0 if index in listed else 1])
    return ["+".join(label) for label in labels]


def agreement_problems(lm: dict, recipe: dict, where: str) -> list[str]:
    """Where a field some loader derives the layer types from by arithmetic gives other types than the config's
    own list (`layers.types`' first source)."""
    found = []
    first = recipe["layers"]["types"][0]
    listed = [label.split("+")[0] for label in layer_types(lm, recipe)]
    for source in recipe["layers"].get("must_agree") or ():
        interval = get_field(lm, source["field"])
        if type(interval) is not int or interval < 1:
            found.append(f"invariant 1: `{source['field']}` of {where} is not an interval")
            continue
        derived = [source["names"][0 if (index + 1) % interval == 0 else 1] for index in range(len(listed))]
        if derived != listed:
            found.append(f"invariant 1: `{source['field']}`={interval} of {where} types the layers {derived}, "
                         f"`{first['field']}` says {listed}: a loader that reads the one builds another model than "
                         "one that reads the other")  # fmt: skip
    return found


def layer_class(suffixes) -> str:
    """What kind of layer a set of tensor names makes: the names with an expert's index left out, as a digest."""
    names = sorted({re.sub(r"(?<![A-Za-z0-9_])\d+(?![A-Za-z0-9_])", "{j}", suffix) for suffix in suffixes})
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]


def layer_classes(layers: dict[int, dict]) -> dict[str, list[int]]:
    """{class: the layers of it} of a checkpoint's layers ({index: {suffix: ...}})."""
    classes: dict[str, list[int]] = {}
    for index in sorted(layers):
        classes.setdefault(layer_class(layers[index]), []).append(index)
    return classes


def pruned_config(config: dict, recipe: dict) -> dict:
    """The full model's config with the fields that count or list layers rewritten for the kept ones, and the
    recipe's declared reductions applied. Nothing else changes."""
    out = copy.deepcopy(config)
    lm, keep = lm_config(out, recipe), recipe["layers"]["keep"]
    count = get_field(lm, recipe["layers"]["count_field"])
    if keep[-1] >= count:
        raise RecipeError(f"`layers.keep` names layer {keep[-1]}, the model has {count}")
    for source in recipe["layers"]["types"]:
        value, kind = get_field(lm, source["field"]), source["kind"]
        if kind == "per_layer_list":
            set_field(lm, source["field"], [value[i] for i in keep])
        elif kind == "leading_count":
            leading = [i < value for i in keep]
            if leading != sorted(leading, reverse=True):
                raise RecipeError(f"`{source['field']}`: the kept layers do not start with the leading ones")
            set_field(lm, source["field"], sum(leading))
        else:
            base = int(source.get("base", 0))
            set_field(
                lm, source["field"], [new + base for new, old in enumerate(keep) if old + base in value]
            )
    for field in recipe["layers"].get("remap_index_fields") or ():
        # a field that names layers by index and is not a type (a layer some module reads from)
        value = get_field(lm, field)
        if not isinstance(value, list) or not all(i in keep for i in value):
            raise RecipeError(f"`{field}` names layers {value} that are not all kept: {keep}")
        set_field(lm, field, [keep.index(i) for i in value])
    set_field(lm, recipe["layers"]["count_field"], len(keep))
    for reduction in recipe.get("declared_reductions") or ():
        if get_field(lm, reduction["field"]) < reduction["to"]:
            raise RecipeError(
                f"declared reduction of {reduction['field']} to {reduction['to']} is no reduction"
            )
        set_field(lm, reduction["field"], reduction["to"])
    for field, value in (recipe.get("config_overrides") or {}).items():
        if field in recipe["shape_fields"]:
            raise RecipeError(f"`config_overrides.{field}` is a shape field: declare a reduction instead")
        set_field(lm, field, value)
    return out


# ------------------------------------------------------------------ which tensors, under which names


def layer_pattern(recipe: dict) -> re.Pattern:
    before, after = recipe["layers"]["prefix"].split("{i}")
    return re.compile("^" + re.escape(before) + r"(\d+)" + re.escape(after) + "(.*)$")


def split_layers(names, recipe: dict) -> tuple[dict[int, dict[str, str]], list[str]]:
    """Tensor names by layer ({index: {suffix: name}}) and the names of no layer."""
    pattern, layers, rest = layer_pattern(recipe), {}, []
    for name in names:
        match = pattern.match(name)
        if match:
            layers.setdefault(int(match.group(1)), {})[match.group(2)] = name
        else:
            rest.append(name)
    return layers, rest


def reduced(recipe: dict, suffix: str, entry: dict, reduction_fields: dict) -> tuple[bool, list[int] | None]:
    """What a declared reduction does to a layer's tensor: (dropped, the shape it is cut to or None)."""
    for reduction in recipe.get("declared_reductions") or ():
        full, to = reduction_fields[reduction["field"]], reduction["to"]
        indexed = reduction.get("drop_indexed")
        if indexed:
            before, after = indexed.split("{j}")
            match = re.match("^" + re.escape(before) + r"(\d+)" + re.escape(after), suffix)
            if match:
                return int(match.group(1)) >= to, None
        if suffix in (reduction.get("slice_rows") or ()):
            if entry["shape"][0] != full:
                raise RecipeError(f"{suffix}: axis 0 is {entry['shape'][0]}, not {reduction['field']}={full}")
            return False, [to, *entry["shape"][1:]]
    return False, None


def plan(recipe: dict, config: dict, table: dict[str, dict]) -> dict:
    """What a build writes: [(new name, source name, shape written)], the pruned config, each kept layer's source
    and type. `table` is the full checkpoint's tensors (headers, or a manifest: dtype and shape are all it needs)."""
    lm, keep = lm_config(config, recipe), recipe["layers"]["keep"]
    types = layer_types(lm, recipe)
    new_config = pruned_config(config, recipe)
    layers, rest = split_layers(table, recipe)
    count = get_field(lm, recipe["layers"]["count_field"])
    # layers past the config's count are not the stack's: a next-token-prediction head some checkpoints store there
    trailing = sorted(index for index in layers if index >= count)
    how = recipe["layers"].get("trailing_layers", "refuse")
    if sorted(index for index in layers if index < count) != list(range(count)) or (
        trailing and how == "refuse"
    ):
        raise RecipeError(f"the checkpoint has tensors of layers {sorted(layers)[:3]}..{sorted(layers)[-3:]} "
                          f"({len(layers)}), its config says {count}: is `layers.prefix` the model's? (layers past "
                          "the count are kept or dropped by `layers.trailing_layers`)")  # fmt: skip
    keep_rest, drop_rest = recipe.get("keep_tensors"), tuple(recipe.get("drop_tensors") or ())
    reduction_fields = {
        r["field"]: get_field(lm, r["field"]) for r in recipe.get("declared_reductions") or ()
    }
    before, after = recipe["layers"]["prefix"].split("{i}")
    tensors = []
    for new, old in enumerate(keep):
        for suffix, name in sorted(layers[old].items()):
            dropped, shape = reduced(recipe, suffix, table[name], reduction_fields)
            if not dropped:
                tensors.append((f"{before}{new}{after}{suffix}", name, shape or table[name]["shape"]))
    if how == "keep":
        # they follow the stack: the first of them takes the index after the last kept layer
        for offset, old in enumerate(trailing):
            for suffix, name in sorted(layers[old].items()):
                tensors.append((f"{before}{len(keep) + offset}{after}{suffix}", name, table[name]["shape"]))
    unclaimed = []
    for name in sorted(rest):
        if name.startswith(drop_rest):
            continue
        if keep_rest is None or name.startswith(tuple(keep_rest)):
            tensors.append((name, name, table[name]["shape"]))
        else:
            unclaimed.append(name)
    if unclaimed:
        # a tensor nobody decided about is a module the pruned model may or may not need: the recipe must say
        raise RecipeError(f"{len(unclaimed)} tensors are neither a layer's nor named by `keep_tensors` / "
                          f"`drop_tensors`: {unclaimed[:5]}")  # fmt: skip
    return {
        "tensors": tensors,
        "config": new_config,
        "layers": [{"index": new, "source_index": old, "type": types[old]} for new, old in enumerate(keep)],
        "source_types": types,
        "trailing": {"layers": trailing, "kept": how == "keep"},
        "classes": layer_classes({index: layers[index] for index in layers if index < count}),
        "nbytes": sum(tensor_bytes(table[src]["dtype"], shape) for _new, src, shape in tensors),
    }


# ------------------------------------------------------------------ the two invariants, on what was written


def signature(layer: dict[str, str], table: dict[str, dict]) -> dict[str, list]:
    return {suffix: [table[name]["dtype"], table[name]["shape"]] for suffix, name in sorted(layer.items())}


def isomorphism_problems(recipe: dict, source_config: dict, source_layers: dict, source_rest: dict,
                         pruned_config_: dict, pruned_table: dict[str, dict], source_classes: dict | None = None,
                         trailing: dict | None = None) -> list[str]:  # fmt: skip
    """Why a pruned model is not the full one cut down, or nothing.

    source_layers:  {source index (str or int): {suffix: [dtype, shape]}} of the kept layers, at least;
    source_rest:    {name: [dtype, shape]} of the tensors of no layer that were kept;
    source_classes: {class: [layers]} of the full checkpoint's stack (layer_classes), where it is known;
    trailing:       {"layers": [...], "kept": bool}: the full checkpoint's layers past its config's count."""
    found: list[str] = []
    source_lm, pruned_lm = lm_config(source_config, recipe), lm_config(pruned_config_, recipe)
    keep = recipe["layers"]["keep"]
    source_types = layer_types(source_lm, recipe)
    try:
        pruned_types = layer_types(pruned_lm, recipe)
    except RecipeError as e:
        return [f"the pruned config does not read as layers: {e}"]
    source_layers = {int(index): layer for index, layer in source_layers.items()}

    # 1. the mix of layer types
    kept_types = [source_types[i] for i in keep]
    if pruned_types != kept_types:
        found.append(f"invariant 1: the pruned config types its layers {pruned_types}, "
                     f"the layers kept are {kept_types} in the full model")  # fmt: skip
    counts = {t: kept_types.count(t) for t in sorted(set(kept_types))}
    if counts != dict(sorted(recipe["layers"]["expect_mix"].items())):
        found.append(
            f"invariant 1: the kept layers are {counts}, the recipe expects {recipe['layers']['expect_mix']}"
        )
    missing = sorted(set(source_types) - set(kept_types))
    if missing:
        found.append(f"invariant 1: no kept layer is of type {missing}: the full model has "
                     f"{ {t: source_types.count(t) for t in sorted(set(source_types))} }")  # fmt: skip
    for classed, of in (source_classes or {}).items():
        if not set(int(i) for i in of) & set(keep):
            found.append(f"invariant 1: no kept layer has the tensors of the full model's layers "
                         f"{[int(i) for i in of][:8]}{'...' if len(of) > 8 else ''} (their names make a kind of layer "
                         f"of its own, {classed}): keep one of them")  # fmt: skip
    found += agreement_problems(source_lm, recipe, "the full config")
    found += agreement_problems(pruned_lm, recipe, "the pruned config")
    pruned_layers, pruned_rest = split_layers(pruned_table, recipe)
    kept_trailing = len((trailing or {}).get("layers") or ()) if (trailing or {}).get("kept") else 0
    if sorted(pruned_layers) != list(range(len(keep) + kept_trailing)):
        found.append(f"invariant 1: the pruned weights hold layers {sorted(pruned_layers)}, "
                     f"the config says {len(keep)}" + (f" and {kept_trailing} follow the stack" if kept_trailing else ""))  # fmt: skip
    reductions = recipe.get("declared_reductions") or ()
    reduction_fields = {r["field"]: get_field(source_lm, r["field"]) for r in reductions}
    for new, old in enumerate(keep):
        if old not in source_layers or new not in pruned_layers:
            found.append(
                f"invariant 1: layer {new} (the full model's {old}) cannot be compared: one side is absent"
            )
            continue
        expected = {}
        for suffix, (dtype, shape) in source_layers[old].items():
            dropped, cut = reduced(recipe, suffix, {"shape": shape}, reduction_fields)
            if not dropped:
                expected[suffix] = [dtype, cut or shape]
        actual = signature(pruned_layers[new], pruned_table)
        if set(actual) != set(expected):
            found.append(f"invariant 1: layer {new} ({kept_types[new]}) does not carry the tensors of the full "
                         f"model's layer {old}: missing {sorted(set(expected) - set(actual))[:4]}, "
                         f"extra {sorted(set(actual) - set(expected))[:4]}")  # fmt: skip
            continue
        # 2. shapes, tensor by tensor
        for suffix in sorted(expected):
            if actual[suffix] != expected[suffix]:
                found.append(f"invariant 2: layer {new} {suffix} is {actual[suffix]}, "
                             f"the full model's layer {old} has {expected[suffix]}")  # fmt: skip

    # 2. shapes, in the config and outside the layers
    declared = {r["field"]: r["to"] for r in reductions}
    for field in recipe["shape_fields"]:
        try:
            full, pruned = get_field(source_lm, field), get_field(pruned_lm, field)
        except RecipeError as e:
            found.append(f"invariant 2: {e}")
            continue
        wanted = declared.get(field, full)
        if pruned != wanted:
            found.append(f"invariant 2: `{field}` is {pruned}, " + (
                f"the recipe declares a reduction to {wanted}" if field in declared else f"the full model's is {full}"
            ))  # fmt: skip
    for field in declared:
        if field not in recipe["shape_fields"]:
            found.append(f"declared reduction of `{field}`, which is not among `shape_fields`")
    for name, (dtype, shape) in sorted(source_rest.items()):
        if name not in pruned_rest:
            found.append(f"invariant 2: {name} of the full model is not in the pruned weights")
        elif [pruned_table[name]["dtype"], pruned_table[name]["shape"]] != [dtype, shape]:
            found.append(f"invariant 2: {name} is {pruned_table[name]['dtype']} {pruned_table[name]['shape']}, "
                         f"the full model's is {dtype} {shape}")  # fmt: skip
    extra = sorted(set(pruned_rest) - set(source_rest))
    if extra:
        found.append(f"the pruned weights hold tensors the plan did not: {extra[:5]}")
    return found


# ------------------------------------------------------------------ build


def random_tensor(name: str, dtype: str, shape: list[int], rng, std: float) -> bytes:
    """A tensor a framework accepts where there is none to cut: a norm's scale 1, a bias 0, anything else normal
    with the config's initializer_range. Integer and 8-bit float tensors are zero (they are no model's weights)."""
    import numpy as np

    count = int(np.prod(shape)) if shape else 1
    if dtype not in ("BF16", "F16", "F32", "F64"):
        return bytes(tensor_bytes(dtype, shape))
    leaf = name.rsplit(".", 2)[-2:] if "." in name else [name]
    if name.endswith(".bias"):
        values = np.zeros(count, dtype=np.float32)
    elif len(shape) <= 1 and "norm" in ".".join(leaf).lower():
        values = np.ones(count, dtype=np.float32)
    else:
        values = rng.standard_normal(count, dtype=np.float32) * np.float32(std)
    if dtype == "BF16":
        return (values.view(np.uint32) >> 16).astype("<u2").tobytes()
    return values.astype({"F16": "<f2", "F32": "<f4", "F64": "<f8"}[dtype]).tobytes()


def build(recipe: dict, source: Path, out: Path, *, init: str = "slice", seed: int = 0,
          manifest: dict | None = None, shard_bytes: int = 4 << 30, revision: str | None = None) -> dict:  # fmt: skip
    """Write the pruned model to `out`, then check the files written. Returns the check's result."""
    source, out = Path(source), Path(out)
    config = json.loads((source / "config.json").read_text())
    if init == "slice":
        table = tensor_table(source)
    else:
        table = manifest if manifest is not None else tensor_table(source)
    planned = plan(recipe, config, table)
    if out.exists() and any(out.iterdir()):
        raise RecipeError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    shards: list[list] = [[]]
    filled = 0
    for new, src, shape in planned["tensors"]:
        size = tensor_bytes(table[src]["dtype"], shape)
        if shards[-1] and filled + size > shard_bytes:
            shards.append([])
            filled = 0
        shards[-1].append((new, src, shape, size))
        filled += size
    rng = None
    if init == "random":
        import numpy as np

        rng = np.random.default_rng(seed)
        std = float(lm_config(config, recipe).get("initializer_range", 0.02))
    weight_map = {}
    for number, shard in enumerate(shards, 1):
        name = f"model-{number:05d}-of-{len(shards):05d}.safetensors"
        entries = []
        for new, src, shape, size in shard:
            entry = table[src]
            if init == "slice":
                # a reduction keeps the leading rows: the first `size` bytes of a row-major tensor
                data: object = (source / entry["file"], entry["start"], size)
            else:
                data = random_tensor(new, entry["dtype"], shape, rng, std)
            entries.append((new, entry["dtype"], shape, data))
            weight_map[new] = name
        write_safetensors(out / name, entries)
    (out / INDEX).write_text(json.dumps(
        {"metadata": {"total_size": planned["nbytes"]}, "weight_map": weight_map}, indent=2) + "\n")  # fmt: skip
    (out / "config.json").write_text(json.dumps(planned["config"], indent=2) + "\n")
    for path in sorted(source.iterdir()):
        if path.is_file() and path.name != "config.json" and not NOT_COPIED.search(path.name):
            shutil.copyfile(path, out / path.name)

    source_layers, source_rest = split_layers(table, recipe)
    kept = {old: signature(source_layers[old], table) for old in recipe["layers"]["keep"]}
    kept_rest = {src: [table[src]["dtype"], table[src]["shape"]] for new, src, _shape in planned["tensors"] if new == src
                 and src in source_rest}  # fmt: skip
    provenance = {
        "tool_version": TOOL_VERSION,
        "name": recipe["name"],
        "recipe": recipe,
        "recipe_sha256": recipe_digest(recipe),
        "init": init,
        "seed": seed if init == "random" else None,
        "source": {
            "hf_repo": recipe["source"].get("hf_repo"),
            "revision": revision,
            "config": config,
            "layer_types": planned["source_types"],
            "kept_layers": kept,
            "kept_tensors": kept_rest,
            "layer_classes": planned["classes"],
            "trailing": planned["trailing"],
        },
        "layers": planned["layers"],
        "declared_reductions": recipe.get("declared_reductions") or [],
        "nbytes": planned["nbytes"],
        "tensors": len(planned["tensors"]),
    }
    (out / PROVENANCE).write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    return check(out, recipe=recipe)


# ------------------------------------------------------------------ check


def files_problems(model: Path, table: dict[str, dict]) -> list[str]:
    """What a loader would trip over before it reads a weight: the index and the files do not agree, a file is
    shorter than its header says, the config counts other layers than the weights have."""
    found = []
    try:
        index = json.loads((model / INDEX).read_text())["weight_map"]
    except (OSError, ValueError, KeyError) as e:
        return [f"{INDEX} does not read: {e}"]
    if set(index) != set(table):
        found.append(f"{INDEX} names {len(index)} tensors, the files hold {len(table)}")
    wrong = [name for name, file in index.items() if name in table and table[name]["file"] != file]
    if wrong:
        found.append(f"{INDEX} places {wrong[:3]} in another file than the one that holds them")
    ends: dict[str, int] = {}
    for entry in table.values():
        ends[entry["file"]] = max(ends.get(entry["file"], 0), entry["start"] + entry["nbytes"])
    for file, end in sorted(ends.items()):
        size = (model / file).stat().st_size
        if size != end:
            found.append(f"{file} is {size} bytes, its header ends its tensors at {end}")
    return found


def check(model: Path, *, recipe: dict | None = None, source: Path | None = None) -> dict:
    """The invariants of a pruned model directory, from its own provenance, or against the full checkpoint."""
    model = Path(model)
    try:
        provenance = json.loads((model / PROVENANCE).read_text())
    except (OSError, ValueError) as e:
        raise RecipeError(f"{model} has no readable {PROVENANCE}: {e}") from e
    problems = []
    if recipe is None:
        recipe = provenance["recipe"]
    elif recipe_digest(recipe) != provenance["recipe_sha256"]:
        problems.append(f"the model was built from another recipe ({provenance['name']}, "
                        f"{provenance['recipe_sha256'][:12]}) than the one given ({recipe_digest(recipe)[:12]})")  # fmt: skip
    table = tensor_table(model)
    config = json.loads((model / "config.json").read_text())
    if source is not None:
        source_table = tensor_table(Path(source))
        source_config = json.loads((Path(source) / "config.json").read_text())
        layers, rest = split_layers(source_table, recipe)
        source_layers = {
            i: signature(layers[i], source_table) for i in recipe["layers"]["keep"] if i in layers
        }
        # the tensors of no layer the recipe keeps, as the full checkpoint has them
        planned = plan(recipe, source_config, source_table)
        source_rest = {src: [source_table[src]["dtype"], source_table[src]["shape"]]
                       for new, src, _shape in planned["tensors"] if src in rest}  # fmt: skip
        classes, trailing = planned["classes"], planned["trailing"]
        against = "the full checkpoint"
    else:
        source_config = provenance["source"]["config"]
        source_layers, source_rest = provenance["source"]["kept_layers"], provenance["source"]["kept_tensors"]
        classes, trailing = provenance["source"].get("layer_classes"), provenance["source"].get("trailing")
        against = PROVENANCE
    problems += files_problems(model, table)
    problems += isomorphism_problems(
        recipe,
        source_config,
        source_layers,
        source_rest,
        config,
        table,
        source_classes=classes,
        trailing=trailing,
    )
    lm = lm_config(config, recipe)
    return {
        "name": recipe["name"],
        "pass": not problems,
        "problems": problems,
        "against": against,
        "model": str(model),
        "init": provenance["init"],
        "seed": provenance["seed"],
        "source_revision": provenance["source"].get("revision"),
        "recipe_sha256": recipe_digest(recipe),
        "layers": provenance["layers"],
        "layer_mix": {
            t: [layer["type"] for layer in provenance["layers"]].count(t)
            for t in sorted({layer["type"] for layer in provenance["layers"]})
        },  # fmt: skip
        "full_model_mix": {
            t: provenance["source"]["layer_types"].count(t)
            for t in sorted(set(provenance["source"]["layer_types"]))
        },  # fmt: skip
        "shape_fields": {
            field: get_field(lm, field) for field in recipe["shape_fields"] if _has(lm, field)
        },  # fmt: skip
        "declared_reductions": provenance["declared_reductions"],
        "tensors": len(table),
        "nbytes": sum(entry["nbytes"] for entry in table.values()),
    }


def _has(config: dict, dotted: str) -> bool:
    try:
        get_field(config, dotted)
    except RecipeError:
        return False
    return True


# ------------------------------------------------------------------ the trainer's side


def miles_args(recipe: dict, line: str) -> list[str]:
    """The Megatron arguments of the pruned model, from the full model's (Miles's scripts/models/<key>.py prints
    them): the recipe's `miles.count_args` are set to the number of kept layers, its `miles.per_layer_args` (a
    list with one entry a layer, as `[1,1,...]`) keep the kept layers' entries, its `miles.drop_args` go, each
    with its value. Everything else, every size among it, is the full model's."""
    rules = recipe.get("miles") or {}
    keep = recipe["layers"]["keep"]
    tokens, out, index = line.split(), [], 0
    seen = set()
    while index < len(tokens):
        flag = tokens[index]
        values = []
        index += 1
        while index < len(tokens) and not tokens[index].startswith("--"):
            values.append(tokens[index])
            index += 1
        if flag in (rules.get("drop_args") or ()):
            seen.add(flag)
            continue
        if flag in (rules.get("count_args") or ()):
            seen.add(flag)
            values = [str(len(keep))]
        elif flag in (rules.get("per_layer_args") or ()):
            seen.add(flag)
            listed = [item for item in "".join(values).strip("[]").split(",") if item]
            if keep[-1] >= len(listed):
                raise RecipeError(f"{flag} lists {len(listed)} layers, `layers.keep` names layer {keep[-1]}")
            values = ["[" + ",".join(listed[i] for i in keep) + "]"]
        out += [flag, *values]
    wanted = [*(rules.get("count_args") or ()), *(rules.get("per_layer_args") or ())]
    absent = [flag for flag in wanted if flag not in seen]
    if absent:
        raise RecipeError(
            f"the full model's arguments have no {absent}: the recipe's `miles` rules are not this model's"
        )
    return out


# ------------------------------------------------------------------ command line


def source_revision(source: Path) -> str | None:
    """The revision `hf download` recorded for the directory, where it did."""
    try:
        return (source / ".cache/huggingface/download/config.json.metadata").read_text().split("\n", 1)[
            0
        ].strip() or None
    except OSError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "build"):
        sub = commands.add_parser(name)
        sub.add_argument("--recipe", required=True)
        sub.add_argument(
            "--source", required=True, help="the full checkpoint's directory (config.json, safetensors)"
        )
        sub.add_argument(
            "--manifest",
            help="the full checkpoint's tensor table (`manifest`), where its weights are not at --source",
        )
        if name == "build":
            sub.add_argument("--out", required=True)
            sub.add_argument("--init", default="slice", choices=("slice", "random"))
            sub.add_argument("--seed", type=int, default=0)
            sub.add_argument("--shard-gib", type=float, default=4.0)
        sub.add_argument("--out-json")
    sub = commands.add_parser("manifest")
    sub.add_argument("--source", required=True)
    sub.add_argument("--out", required=True)
    sub = commands.add_parser("check")
    sub.add_argument("--model", required=True)
    sub.add_argument("--recipe", help="default: the recipe the model carries")
    sub.add_argument(
        "--source", help="the full checkpoint, to compare against it instead of the model's provenance"
    )
    sub.add_argument("--out-json")
    sub = commands.add_parser("miles-args")
    sub.add_argument("--recipe", required=True)
    sub.add_argument(
        "--model-args", required=True, help="what Miles's model_args_utils.py prints for the full model"
    )
    args = parser.parse_args(argv)

    try:
        if args.command == "miles-args":
            print(" ".join(miles_args(load_recipe(args.recipe), args.model_args)))
            return 0
        if args.command == "manifest":
            table = tensor_table(Path(args.source))
            Path(args.out).write_text(json.dumps(
                {name: {"dtype": e["dtype"], "shape": e["shape"]} for name, e in sorted(table.items())}) + "\n")  # fmt: skip
            print(f"{len(table)} tensors -> {args.out}")
            return 0
        if args.command == "check":
            result = check(Path(args.model), recipe=load_recipe(args.recipe) if args.recipe else None,
                           source=Path(args.source) if args.source else None)  # fmt: skip
        else:
            recipe = load_recipe(args.recipe)
            manifest = json.loads(Path(args.manifest).read_text()) if args.manifest else None
            if args.command == "plan":
                config = json.loads((Path(args.source) / "config.json").read_text())
                planned = plan(
                    recipe, config, manifest if manifest is not None else tensor_table(Path(args.source))
                )
                lm = lm_config(config, recipe)
                kept = set(recipe["layers"]["keep"])
                problems = agreement_problems(lm, recipe, "the full config") + agreement_problems(
                    lm_config(planned["config"], recipe), recipe, "the pruned config"
                )
                problems += [f"invariant 1: no kept layer has the tensors of the full model's layers {of[:8]}"
                             for of in planned["classes"].values() if not set(of) & kept]  # fmt: skip
                types = [layer["type"] for layer in planned["layers"]]
                if {t: types.count(t) for t in types} != recipe["layers"]["expect_mix"]:
                    problems.append(f"invariant 1: the kept layers are { {t: types.count(t) for t in sorted(set(types))} }, "
                                    f"the recipe expects {recipe['layers']['expect_mix']}")  # fmt: skip
                missing = sorted(set(planned["source_types"]) - set(types))
                if missing:
                    problems.append(f"invariant 1: no kept layer is of type {missing}")
                result = {
                    "name": recipe["name"],
                    "pass": not problems,
                    "problems": problems,
                    "layer_mix": {t: types.count(t) for t in sorted(set(types))},
                    "full_model_mix": {
                        t: planned["source_types"].count(t) for t in sorted(set(planned["source_types"]))
                    },
                    "layer_classes": {k: v[:6] for k, v in planned["classes"].items()},
                    "trailing": planned["trailing"],
                    "layers": planned["layers"],
                    "tensors": len(planned["tensors"]),
                    "nbytes": planned["nbytes"],
                    "gib": round(planned["nbytes"] / (1 << 30), 2),
                }
            else:
                if args.init == "slice" and manifest is not None:
                    raise RecipeError(
                        "--manifest goes with --init random: weights are cut from --source itself"
                    )
                result = build(recipe, Path(args.source), Path(args.out), init=args.init, seed=args.seed,
                               manifest=manifest, shard_bytes=int(args.shard_gib * (1 << 30)),
                               revision=source_revision(Path(args.source)))  # fmt: skip
    except (RecipeError, OSError, ValueError, KeyError) as e:
        print(f"prune_model: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if getattr(args, "out_json", None):
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    shown = {k: result[k] for k in ("name", "pass", "layer_mix", "full_model_mix", "tensors", "gib", "nbytes",
                                    "declared_reductions", "problems") if k in result}  # fmt: skip
    print(json.dumps(shown))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
