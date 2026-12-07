"""`fuse_kernel rescenario`: a committed kernel file re-aimed at a scenario nobody wrote a file for (a coverage gap), so
that `opcheck --schema` (and `--inputs`) can time it there.

    python3 -m fuse_kernel rescenario --schema F --set n_experts=384 --set topk=6 --rows 32,192 --out NEW.json

`--capture DIR` takes every constant from a call serving made (derived ones included); otherwise each --set gives a
constant axis a new value (derived ones too: a MoE's gate_up_rows and inter_blocks follow its
inter_dim only if set); the scenario's name follows (a name is its op's words and its constant
axes: `_n_experts385_` becomes `_n_experts384_`). The workloads become the --rows of the varying axis, unmeasured,
the other varying axes kept from the first workload. With AKLR importable the file is re-emitted through the
registry (its canonical text), which also says when the contract does not hold the new point. The kernel is the
same: it is right there only if it reads its shapes from its inputs, which the contract's check then tells.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def rescenario(data: dict, sets: dict[str, str], rows: list[int], axis: str | None) -> dict:
    """The schema `data` at the constant values `sets` and the workload rows `rows`."""
    data = json.loads(json.dumps(data))
    axes = data["axes"]
    name = data["name"]
    for key, raw in sets.items():
        if key not in axes or axes[key].get("type") != "const":
            raise SystemExit(f"{key} is not a constant axis of {data['name']} ({', '.join(axes)})")
        old = axes[key]["value"]
        value = type(old)(raw) if isinstance(old, (int, float)) else raw
        axes[key]["value"] = value
        name = re.sub(rf"(^|_){re.escape(key)}{re.escape(str(old))}(?=_|$)", rf"\g<1>{key}{value}", name)
    data["name"] = name
    varying = [a for a, spec in axes.items() if spec.get("type") == "var"]
    axis = axis or (varying[0] if varying else None)
    if axis not in varying:
        raise SystemExit(f"--axis must be one of the varying axes: {', '.join(varying)}")
    template = dict(data["workloads"][0]) if data.get("workloads") else {"axes": {}}
    data["workloads"] = [
        {
            **{k: v for k, v in template.items() if k not in ("accuracy", "speedup", "microseconds")},
            "axes": {**template.get("axes", {}), axis: row},
        }
        for row in rows
    ]
    return data


def captured_constants(
    directory: str, data: dict, axis: str | None, given: dict | None = None
) -> dict[str, str]:
    """The constant axes of a captured call of `data`'s contract (serve_trace --capture): a point carries every
    axis serving formed, derived ones too (DeepSeek-V4.1 pads its MoE's 36 scale blocks to 40: a hand-set
    inter_blocks of 36 made the reference 1152 wide against 1280)."""
    import torch

    contract = data["contract_id"]
    consts = {a for a, spec in data["axes"].items() if spec.get("type") == "const"}
    for path in sorted(Path(directory).glob("*.pt")):
        _import_for_records()
        record = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        # the scenario the --set values name, where one contract serves several (a target's MoE and its draft's)
        if record.get("contract") == contract and all(
            str(record["axes"].get(a, v)) == str(v) for a, v in (given or {}).items()
        ):
            return {a: str(v) for a, v in record["axes"].items() if a in consts and a != axis}
    raise SystemExit(f"no captured call of {contract} in {directory}")


def run(args) -> int:
    sets = dict(item.split("=", 1) for item in args.set)
    if args.capture:  # the constants serving formed; --set overrides
        sets = (
            captured_constants(args.capture, json.loads(Path(args.schema).read_text()), args.axis or None)
            | sets
        )
    rows = [int(r) for r in args.rows.split(",") if r]
    data = rescenario(json.loads(Path(args.schema).read_text()), sets, rows, args.axis or None)
    text = json.dumps(data, indent=1) + "\n"
    try:
        from aklr.core.contract.registry import ContractRegistry

        # through the contract's model, not the edited text (parse_schema takes canonical text only): narrow builds
        # the point's spec (a range bound follows the new constant: topk_ids' hi became 383)
        registry = ContractRegistry.default()
        contract = registry.for_schema_json(data)
        point = contract.point_from_json(data, data["workloads"][0]["axes"])
        spec = contract.narrow(point, workloads=data["workloads"], kernel=data["kernel"])
        text = registry.parse_schema(spec.schema_text().encode(), args.out).schema_text()
        made = json.loads(text)["axes"]
        for (
            name,
            wanted,
        ) in sets.items():  # a derived axis follows the contract's formula, not the value given
            got = made.get(name, {}).get("value")
            if got is not None and str(got) != str(wanted):
                print(
                    f"(!) {name}: {wanted} given or captured, {got} by the contract's formula: serving's call is "
                    "not the contract's (opcheck --inputs will say so)"
                )
    except ImportError:
        print("(aklr not importable: written as edited, not re-emitted through the registry)")
    except Exception as error:  # noqa: BLE001 -- the contract's word on the new point
        raise SystemExit(
            f"the contract refuses the new scenario: {type(error).__name__}: {str(error)[:300]}"
        ) from None
    Path(args.out).write_text(text)
    print(f"{data['name']}: rows {rows} -> {args.out}")
    return 0


def _import_for_records() -> None:
    """A captured record pickles the framework's enums (aiter's ActivationType, QuantType): import aiter before
    loading one. In opcheck it comes after AKLR's kernel tracer, which has to load first."""
    try:
        import aiter  # noqa: F401
    except ImportError:
        pass
