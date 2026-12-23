#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate G2 (routing replay): AKLR leaves the rollout routing replay's records (R3) as SGLang makes them.

Miles's --use-rollout-routing-replay starts its rollout engines with --enable-return-routed-experts and asks every
request for return_routed_experts: SGLang records each MoE layer's routed experts inside select_experts and returns
them with the response, and the trainer (Megatron) replays them instead of routing again. A plugin that serves a
MoE block as one op, router included, would skip that record.

For each arm (AKLR off, AKLR off a second time, AKLR on) one TP1 server is started with
--enable-return-routed-experts and scores the same prompts, one a request on a flushed cache (one new token each, so
every recorded row is a prompt token's and the arms see the same tokens). SGLang's BF16 forward of this model is not
repeatable: scored twice on one server, about one (token, layer) cell in eight routes to another set of experts,
and two servers differ more. So the AKLR arm is held to what the second AKLR-off arm shows two servers of the same
code agree on. The gate passes when:

    1. each arm's records decode as the trainer's replay reads them (miles.utils.routed_experts.decode_routed_experts
       where Miles imports, else the same decoding here) to [prompt tokens, layers, top-k] rows of expert ids in range;
    2. the AKLR arm's rows agree with the AKLR-off arm's as the second AKLR-off arm's do: the share of (token,
       layer) cells with the same set of experts is at least that share less --slack, and at least --min-match;
    3. AKLR hooked N > 0 functions, served no MoE block route (they fall back while the replay is on) and did not
       hook select_experts.

The replay itself (the trainer consuming the rows, train_rollout_kl) is G3's.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from rl_e2e.gates.gate_common import Server, aklr_env, load_prompts, read_evidence, write_json

MOE_BLOCK_ROUTES = (
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock.forward",
    "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts",
)
SELECT_EXPERTS = "sglang.srt.layers.moe.topk.select_experts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data", required=True, help="jsonl with a 'prompt' field (dapo-math-17k)")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--server-gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=30099)
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument("--min-match", type=float, default=0.5)
    parser.add_argument("--slack", type=float, default=0.02)
    parser.add_argument("--arms", default="off,off2,on")
    parser.add_argument("--aklr-disable", default="")
    parser.add_argument("--server-arg", action="append", default=[], metavar="ARG",
                        help="an argument of every arm's sglang.launch_server, as --server-arg=--max-mamba-cache-size "
                             "--server-arg=1119 (a pruned model's state pool at the full model's size)")  # fmt: skip
    parser.add_argument(
        "--measured-dir",
        default="",
        help="AKLR_MEASURED_DIR of the AKLR-on arm (validate's schemas/ of L1a's run)",
    )
    parser.add_argument(
        "--aiter-mode",
        default="image",
        choices=("image", "stack", "capture"),
        help="image: AKLR_AITER_PLUGIN unset; stack: 1 (the stack AITER must be importable)",
    )
    return parser.parse_args()


def model_shape(model_path: str) -> dict:
    config = json.loads((Path(model_path) / "config.json").read_text())
    text = config.get("text_config", config)
    return {
        "layers": text["num_hidden_layers"],
        "experts": text["num_experts"],
        "topk": text["num_experts_per_tok"],
    }


def decode_rows(payload: str, num_tokens: int, num_layers: int):
    """Miles's decode_routed_experts where it imports (a process that cannot read /root/miles has none): raw int32
    rows whose top-k follows from the payload's length, SGLang's codec for a zstd payload, and the row SGLang may
    add for the final token dropped."""
    try:
        from miles.utils.routed_experts import decode_routed_experts

        return decode_routed_experts(payload, num_tokens, num_layers, allow_extra_tail_row=True), "miles"
    except (
        ImportError,
        OSError,
    ):  # Miles's editable finder raises PermissionError for a user who cannot read it
        pass
    import base64

    import numpy as np

    if base64.b64decode(payload[:8])[:4] == b"SGRE":
        from sglang.srt.state_capturer.routed_experts_codec import decode_routed_experts as decode_zstd

        rows = decode_zstd(payload)
    else:
        flat = np.frombuffer(base64.b64decode(payload, validate=True), dtype=np.int32)
        rows = flat.reshape(-1, num_layers, flat.size // (num_tokens * num_layers))
    if rows.shape[0] == num_tokens + 1:
        rows = rows[:num_tokens]
    if rows.shape[:2] != (num_tokens, num_layers):
        raise ValueError(f"routed_experts rows {rows.shape} do not match ({num_tokens}, {num_layers}, topk)")
    return rows, "gate"


def routed_experts(server: Server, prompts: list[list[int]], shape: dict):
    """Each prompt's rows as the trainer gets them, and which decoder read them."""
    import requests

    response = requests.post(f"{server.url}/flush_cache?timeout=60", timeout=180)
    if response.status_code != 200:
        raise RuntimeError(f"/flush_cache -> {response.status_code}: {response.text[:500]}")
    rows = []
    for prompt in prompts:
        reply = server.generate(
            {
                "input_ids": prompt,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_routed_experts": True,
            }
        )
        meta = reply["meta_info"]
        if "routed_experts" not in meta:
            raise RuntimeError("the response has no routed_experts")
        decoded, decoder = decode_rows(
            meta["routed_experts"],
            num_tokens=int(meta["prompt_tokens"]) + int(meta["completion_tokens"]) - 1,
            num_layers=shape["layers"],
        )
        rows.append(decoded)
        if decoded.shape[0] != len(prompt):
            raise RuntimeError(f"{decoded.shape[0]} rows for a prompt of {len(prompt)} tokens")
    return rows, decoder


def describe(rows, shape: dict) -> dict:
    import numpy as np

    cells = np.concatenate([r.reshape(-1, r.shape[-1]) for r in rows])
    return {
        "tokens": int(sum(r.shape[0] for r in rows)),
        "layers": int(rows[0].shape[1]),
        "topk": int(rows[0].shape[2]),
        "dtype": str(rows[0].dtype),
        "min_id": int(cells.min()),
        "max_id": int(cells.max()),
        "cells_with_distinct_experts": float(
            (np.diff(np.sort(cells, axis=1), axis=1) != 0).all(axis=1).mean()
        ),
        "well_formed": bool(
            rows[0].shape[1] == shape["layers"]
            and rows[0].shape[2] == shape["topk"]
            and cells.min() >= 0
            and cells.max() < shape["experts"]
        ),
    }


def match(a, b) -> dict:
    """The share of (token, layer) cells where two runs routed to the same experts, in any order and in order."""
    import numpy as np

    x = np.concatenate([r.reshape(-1, r.shape[-1]) for r in a]).astype(np.int64)
    y = np.concatenate([r.reshape(-1, r.shape[-1]) for r in b]).astype(np.int64)
    same_set = (np.sort(x, axis=1) == np.sort(y, axis=1)).all(axis=1)
    return {
        "same_set": float(same_set.mean()),
        "same_order": float((x == y).all(axis=1).mean()),
        "cells": len(x),
    }


def run_arm(args, arm: str, prompts, shape) -> dict:
    work = Path(args.work_dir) / f"g2_{arm}"
    work.mkdir(parents=True, exist_ok=True)
    log = work / "server.log"
    server = Server(
        args.model_path,
        log,
        aklr_env(
            arm.startswith("on"),
            work,
            disable=args.aklr_disable,
            measured_dir=args.measured_dir,
            aiter_mode=args.aiter_mode,
        ),
        gpu=args.server_gpu,
        port=args.port,
        extra_args=tuple(args.server_arg),
        routing_replay=True,
    )
    result: dict = {"arm": arm, "log": str(log)}
    try:
        result["startup_seconds"] = round(server.wait_ready(), 1)
        result["rows"], result["decoder"] = routed_experts(server, prompts, shape)
        result["rows_again"], _ = routed_experts(server, prompts, shape)
    except Exception as e:
        result["error"] = repr(e)
    finally:
        server.stop()
    result["evidence"] = read_evidence(log)
    return result


def main() -> int:
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompts = load_prompts(args.data, tokenizer, args.num_prompts)
    shape = model_shape(args.model_path)
    arms = {arm: run_arm(args, arm, prompts, shape) for arm in args.arms.split(",")}
    on, off, again = arms.get("on"), arms.get("off"), arms.get("off2")
    checks: dict[str, dict] = {}
    ran = all(arm is not None and "error" not in arm for arm in (on, off, again))
    if not ran:
        checks["ran"] = {"pass": False, "errors": {n: a.get("error") for n, a in arms.items()}}
    else:
        shapes = {name: describe(arm["rows"], shape) for name, arm in arms.items()}
        checks["1_rows_decode_for_the_trainer"] = {
            # a cell of one expert repeated has the right shape and range, and is no routing: a capture that
            # returns such rows would agree with itself across the arms
            "pass": all(
                s["well_formed"] and s["cells_with_distinct_experts"] == 1.0 for s in shapes.values()
            ),
            "model": shape,
            **shapes,
        }
        between, native = match(on["rows"], off["rows"]), match(again["rows"], off["rows"])
        checks["2_same_rows_as_aklr_off"] = {
            "pass": between["same_set"] >= args.min_match
            and between["same_set"] >= native["same_set"] - args.slack,
            "on_vs_off": between,
            "off2_vs_off": native,
            "on_vs_off2": match(on["rows"], again["rows"]),
            "same_server_twice": {n: match(a["rows"], a["rows_again"]) for n, a in arms.items()},
        }
        evidence = on["evidence"]
        checks["3_aklr_hooked_and_left_the_router_to_sglang"] = {
            "pass": evidence["hooks"] > 0
            and not any(route in evidence["routes_served"] for route in MOE_BLOCK_ROUTES)
            and SELECT_EXPERTS not in evidence["plugin_trace"]
            and evidence["failure_lines"] == 0,
            "hooks": evidence["hooks"],
            "moe_block_routes": {r: evidence["plugin_trace"].get(r, "not reached") for r in MOE_BLOCK_ROUTES},
            "routes_served": evidence["routes_served"],
            "ops_served": evidence["ops_served"],
        }
    passed = all(c["pass"] for c in checks.values())
    for arm in arms.values():
        arm.pop("rows", None)
        arm.pop("rows_again", None)
    write_json(
        args.out_json,
        {
            "gate": "G2_routing_replay",
            "pass": passed,
            "checks": checks,
            "thresholds": {"min_match": args.min_match, "slack": args.slack},
            "arms": arms,
            "prompts": len(prompts),
            "model_path": args.model_path,
        },
    )
    print(json.dumps({"gate": "G2", "pass": passed, "checks": {k: v["pass"] for k, v in checks.items()}}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
