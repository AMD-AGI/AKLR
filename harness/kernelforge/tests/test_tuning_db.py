# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the tuning database and auto-evolution pipeline."""

import tempfile

from kernel_agents.learning.tuning_db import TuningDatabase
from kernel_agents.tracker.schema import Experiment

# ─── TuningDatabase tests ───

def test_log_and_query_exact():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = TuningDatabase(tmpdir)
        db.log(
            operation="attention_bwd", backend="hip", gpu_target="gfx950",
            dtype="bf16", shape={"seq_len": 8192, "head_dim": 128},
            config={"BLOCK_M": 128, "wpe": 2}, wall_ms=80.2, snr_db=35.0,
        )

        best = db.best_config("attention_bwd", "hip",
                              shape={"seq_len": 8192, "head_dim": 128})
        assert best is not None
        assert best["wall_ms"] == 80.2
        assert best["config"]["BLOCK_M"] == 128


def test_golden_config_updates():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = TuningDatabase(tmpdir)

        # First entry
        db.log(operation="gemm", backend="triton", gpu_target="gfx950",
               dtype="fp16", shape={"M": 4096, "N": 4096, "K": 4096},
               config={"BLOCK_M": 64}, wall_ms=1.5, snr_db=40.0)

        # Better entry — should replace golden
        db.log(operation="gemm", backend="triton", gpu_target="gfx950",
               dtype="fp16", shape={"M": 4096, "N": 4096, "K": 4096},
               config={"BLOCK_M": 128}, wall_ms=0.9, snr_db=42.0)

        best = db.best_config("gemm", "triton",
                              shape={"M": 4096, "N": 4096, "K": 4096},
                              dtype="fp16")
        assert best["wall_ms"] == 0.9
        assert best["config"]["BLOCK_M"] == 128


def test_failed_correctness_not_golden():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = TuningDatabase(tmpdir)

        db.log(operation="gemm", backend="hip", gpu_target="gfx950",
               dtype="bf16", shape={"M": 1024}, config={"A": 1},
               wall_ms=0.1, snr_db=5.0, passed_correctness=False)

        best = db.best_config("gemm", "hip", shape={"M": 1024})
        assert best is None  # Should not be golden


def test_suggest_configs_similar_shape():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = TuningDatabase(tmpdir)

        # Log for 4096
        db.log(operation="gemm", backend="hip", gpu_target="gfx950",
               dtype="bf16", shape={"M": 4096, "N": 4096},
               config={"BLOCK_M": 128, "BLOCK_N": 128}, wall_ms=0.5, snr_db=40.0)

        # Query for 8192 (within 2×)
        suggestions = db.suggest_configs("gemm", "hip",
                                          shape={"M": 8192, "N": 8192})
        assert len(suggestions) > 0
        assert suggestions[0]["config"]["BLOCK_M"] == 128


def test_suggest_configs_related_op():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = TuningDatabase(tmpdir)

        # Log attention_fwd
        db.log(operation="attention_fwd", backend="hip", gpu_target="gfx950",
               dtype="bf16", shape={"seq_len": 8192},
               config={"BLOCK_M": 128, "wpe": 2}, wall_ms=8.9, snr_db=35.0)

        # Query attention_bwd — should get suggestion from fwd
        suggestions = db.suggest_configs("attention_bwd", "hip",
                                          shape={"seq_len": 8192})
        related = [s for s in suggestions if "related_op" in s.get("source", "")]
        assert len(related) > 0


def test_transfer_rules():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = TuningDatabase(tmpdir)

        db.add_transfer_rule(
            rule_id="sparse_wpe2",
            description="For sparse attention on gfx950, wpe=2 beats wpe=3",
            scope="attention_*",
            parameter="wpe",
            recommended_value=2,
            anti_value=3,
            evidence=["exp_001", "exp_002"],
        )

        suggestions = db.suggest_configs("attention_bwd", "hip",
                                          shape={"seq_len": 8192})
        transfer = [s for s in suggestions if "transfer_rule" in s.get("source", "")]
        assert len(transfer) > 0
        assert transfer[0]["config"]["wpe"] == 2


def test_discover_transfer_rules():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = TuningDatabase(tmpdir)

        # Log multiple operations where wpe=2 consistently wins
        for op in ["attention_fwd", "attention_bwd", "sla_fwd"]:
            db.log(operation=op, backend="flydsl", gpu_target="gfx950",
                   dtype="bf16", shape={"seq_len": 4096},
                   config={"wpe": 2}, wall_ms=8.0, snr_db=35.0)
            db.log(operation=op, backend="flydsl", gpu_target="gfx950",
                   dtype="bf16", shape={"seq_len": 4096},
                   config={"wpe": 3}, wall_ms=12.0, snr_db=35.0)

        rules = db.discover_transfer_rules()
        wpe_rules = [r for r in rules if r.parameter == "wpe"]
        assert len(wpe_rules) > 0
        assert wpe_rules[0].recommended_value == 2


def test_context_for_task():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = TuningDatabase(tmpdir)

        db.log(operation="gemm", backend="hip", gpu_target="gfx950",
               dtype="bf16", shape={"M": 4096},
               config={"BLOCK_M": 128}, wall_ms=0.5, snr_db=40.0)

        ctx = db.context_for_task("gemm", "hip", shape={"M": 4096})
        assert "Best Known Config" in ctx
        assert "BLOCK_M" in ctx
        assert "START FROM THIS CONFIG" in ctx


def test_discover_skips_meta_keys_and_empty_backend(tmp_path):
    """discover_transfer_rules must not emit rules for bookkeeping keys or no-backend entries."""
    from kernel_agents.learning.tuning_db import TuningDatabase
    db = TuningDatabase(tmp_path)
    # entries that WOULD form an 'iteration' rule and an empty-backend rule
    data = [("opA", "hip", 1), ("opB", "hip", 1), ("opC", "hip", 1),
            ("opD", "", 9), ("opE", "", 9), ("opF", "hip", 1)]
    for op, be, it in data:
        db.log(operation=op, backend=be, gpu_target="gfx950", dtype="bf16",
               shape={"m": 128}, config={"iteration": it, "kept": True, "BLOCK_M": 128},
               wall_ms=float(it), snr_db=40.0, passed_correctness=True)
    rules = db.discover_transfer_rules()
    assert all(r.parameter not in ("iteration", "kept") for r in rules), \
        "meta keys leaked into transfer rules"
    assert all(r.rule_id and "auto__" not in r.rule_id for r in rules), \
        "empty-backend rule leaked"


def test_log_strips_meta_keys_and_skips_backendless_golden(tmp_path):
    """Ingestion sanitization: meta keys stripped; backend-less entry not in golden."""
    from kernel_agents.learning.tuning_db import TuningDatabase
    db = TuningDatabase(tmp_path)
    e = db.log(operation="op", backend="hip", gpu_target="gfx950", dtype="bf16",
               shape={"m": 128}, config={"BLOCK_M": 128, "iteration": 3, "kept": True},
               wall_ms=5.0, snr_db=40.0, passed_correctness=True)
    assert "iteration" not in e.config and "kept" not in e.config
    assert "BLOCK_M" in e.config
    # backend-less correct entry must not create a golden key
    db.log(operation="op2", backend="", gpu_target="gfx950", dtype="bf16",
           shape={"m": 128}, config={"BLOCK_M": 64}, wall_ms=4.0, snr_db=40.0,
           passed_correctness=True)
    golden = db._load_golden()
    assert all(k.split("|")[1] for k in golden), "backend-less golden key leaked"


def test_low_confidence_rules_suppressed_in_warmstart(tmp_path):
    from kernel_agents.learning.tuning_db import TuningDatabase
    db = TuningDatabase(tmp_path)
    # one-evidence rule → confidence 0.2 → below the 0.4 gate
    db.add_transfer_rule(rule_id="weak", description="weak", scope="all",
                         parameter="foo", recommended_value=1, evidence=["e1"])
    db.add_transfer_rule(rule_id="strong", description="strong", scope="all",
                         parameter="bar", recommended_value=2, evidence=["e1", "e2"])
    ctx = db.context_for_task("op", "hip", {"m": 128})
    assert "bar=2" in ctx and "foo=1" not in ctx


def test_golden_key_shared_across_writer_and_lookup(tmp_path):
    """TuningEntry.context_key, golden_key, and gating.golden_lookup must agree (fix #10)."""
    from kernel_agents.learning.tuning_db import TuningDatabase, TuningEntry, golden_key
    from kernel_agents.loop.gating import golden_lookup
    db = TuningDatabase(tmp_path)
    shape = {"seq": 4096, "batch": 1}
    db.log(operation="op", backend="hip", gpu_target="gfx950", dtype="bf16",
           shape=shape, config={"BLOCK_M": 128}, wall_ms=7.0, snr_db=40.0,
           passed_correctness=True)
    # the write key equals golden_key(...) and the lookup finds it
    e = TuningEntry(operation="op", backend="hip", gpu_target="gfx950", dtype="bf16",
                    shape=shape, config={}, wall_ms=0)
    assert e.context_key() == golden_key("op", "hip", "gfx950", "bf16", shape)
    assert golden_lookup(db._load_golden(), "op", "hip", shape)["wall_ms"] == 7.0
