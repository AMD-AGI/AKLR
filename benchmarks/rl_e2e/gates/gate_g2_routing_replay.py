#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Gate G2 (routing replay, R3): AKLR leaves the routing replay's records as SGLang makes them.

With Miles's --use-rollout-routing-replay SGLang records each MoE layer's routed experts inside select_experts and
returns them with the response, and the trainer replays them instead of routing again. A plugin that serves a MoE
block as one op, router included, would skip that record.

For each arm (AKLR off, AKLR off a second time, AKLR on) one TP1 server scores the same prompts, one a request on a
flushed cache. SGLang's BF16 forward of this model is not repeatable (scored twice on one server, about one (token,
layer) cell in eight routes to another set of experts), so the AKLR arm is held to what two AKLR-off servers agree
on. The gate passes when:

    1. each arm's records decode as the trainer reads them to [prompt tokens, layers, top-k] rows of distinct
       expert ids in range (one expert repeated has the right shape, and is no routing);
    2. the share of (token, layer) cells where the AKLR arm and the AKLR-off arm have the same set of experts is at
       least the second AKLR-off arm's share less SLACK, and at least MIN_MATCH;
    3. AKLR hooked functions, served no MoE block route and did not hook select_experts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import write_json

from rl_e2e.gates.gate_common import (
    MOE_BLOCK_ROUTES,
    SELECT_EXPERTS,
    Server,
    aklr_env,
    load_prompts,
    read_evidence,
)

ARMS = ("off", "off2", "on")
NUM_PROMPTS = 32
MIN_MATCH = 0.5
SLACK = 0.02


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data", required=True, help="jsonl with a 'prompt' field (dapo-math-17k)")
    parser.add_argument("--work-dir", required=True, help="server logs and AKLR's caches")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--server-gpu", required=True)
    parser.add_argument(
        "--aiter-mode", required=True, choices=("image", "stack"), help="the AKLR arm's AITER"
    )
    parser.add_argument(
        "--server-arg", action="append", default=[], metavar="ARG", help="of every arm's sglang.launch_server"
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


def routed_experts(server: Server, prompts: list[list[int]], shape: dict) -> list:
    """Each prompt's rows, by the trainer's own decoder."""
    from miles.utils.routed_experts import decode_routed_experts

    server.flush_cache()
    rows = []
    for prompt in prompts:
        meta = server.generate(
            {
                "input_ids": prompt,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_routed_experts": True,
            }
        )["meta_info"]
        tokens = int(meta["prompt_tokens"]) + int(meta["completion_tokens"]) - 1
        decoded = decode_routed_experts(
            meta["routed_experts"], tokens, shape["layers"], allow_extra_tail_row=True
        )
        if decoded.shape[0] != len(prompt):
            raise RuntimeError(f"{decoded.shape[0]} rows for a prompt of {len(prompt)} tokens")
        rows.append(decoded)
    return rows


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
    log = work / "server.log"
    server = Server(
        args.model_path,
        log,
        aklr_env(arm == "on", work, aiter_mode=args.aiter_mode),
        gpu=args.server_gpu,
        extra_args=tuple(args.server_arg),
        routing_replay=True,
    )
    try:
        server.wait_ready()
        rows = routed_experts(server, prompts, shape)
        again = routed_experts(server, prompts, shape)
    finally:
        server.stop()
    return {"rows": rows, "same_server_twice": match(rows, again), "evidence": read_evidence(log)}


def verdict(arms: dict, shape: dict) -> dict:
    on, off, again = arms["on"], arms["off"], arms["off2"]
    shapes = {name: describe(arm["rows"], shape) for name, arm in arms.items()}
    between, native = match(on["rows"], off["rows"]), match(again["rows"], off["rows"])
    evidence = on["evidence"]
    return {
        "1_rows_decode_for_the_trainer": {
            "pass": all(
                s["well_formed"] and s["cells_with_distinct_experts"] == 1.0 for s in shapes.values()
            ),
            "model": shape,
            **shapes,
        },
        "2_same_rows_as_aklr_off": {
            "pass": between["same_set"] >= max(MIN_MATCH, native["same_set"] - SLACK),
            "on_vs_off": between,
            "off2_vs_off": native,
            "same_server_twice": {name: arm["same_server_twice"] for name, arm in arms.items()},
        },
        "3_aklr_hooked_and_left_the_router_to_sglang": {
            "pass": evidence["hooks"] > 0
            and not any(route in evidence["routes_served"] for route in MOE_BLOCK_ROUTES)
            and SELECT_EXPERTS not in evidence["plugin_trace"]
            and evidence["failure_lines"] == 0,
            "hooks": evidence["hooks"],
            "moe_block_routes": {r: evidence["plugin_trace"].get(r, "not reached") for r in MOE_BLOCK_ROUTES},
            "routes_served": evidence["routes_served"],
            "ops_served": evidence["ops_served"],
        },
    }


def main() -> int:
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    prompts = load_prompts(args.data, tokenizer, NUM_PROMPTS)
    shape = model_shape(args.model_path)
    arms = {arm: run_arm(args, arm, prompts, shape) for arm in ARMS}
    checks = verdict(arms, shape)
    passed = all(c["pass"] for c in checks.values())
    write_json(
        args.out_json,
        {
            "gate": "G2_routing_replay",
            "pass": passed,
            "checks": checks,
            "thresholds": {"min_match": MIN_MATCH, "slack": SLACK},
            "evidence": {name: arm["evidence"] for name, arm in arms.items()},
            "prompts": len(prompts),
            "model_path": args.model_path,
        },
    )
    print(json.dumps({"gate": "G2", "pass": passed, "checks": {k: v["pass"] for k, v in checks.items()}}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
