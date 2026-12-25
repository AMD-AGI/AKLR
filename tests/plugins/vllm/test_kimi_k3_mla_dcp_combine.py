# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.plugins.vllm.models.kimi_k3.mla_dcp_combine.contract import KIMI_K3_VLLM_DCP_COMBINE

VALUE_MERGE = "kimi_k3_vllm_dcp_combine_strided_rows_heads96_head_dim128"


def test_the_eight_row_value_merge_runs_the_committed_kernel_from_a_file_of_its_own():
    """From 8 tokens up vLLM projects the values before the merge (dcp_a2a_v_up_proj_lse_reduce), so the verify step
    of one request with seven drafts merges 8 rows of 128-value heads: a count the schema of 10 rows and more does not
    hold. It is in a file of its own with that schema's kernel, since a schema file's name hashes its workloads with
    its kernel and the measured file stays as it is."""
    paths = committed_schema_paths(op_dir(KIMI_K3_VLLM_DCP_COMBINE.op_package), VALUE_MERGE)
    schemas = [json.loads(path.read_text()) for path in paths]
    rows = [[workload["axes"]["n_tokens"] for workload in schema["workloads"]] for schema in schemas]
    eight = [schema for schema, counts in zip(schemas, rows) if 8 in counts]
    rest = [schema for schema, counts in zip(schemas, rows) if 8 not in counts]
    assert len(eight) == 1 and len(rest) == 1
    assert eight[0]["workloads"][0]["axes"] == {"n_tokens": 8, "n_seqs": 1, "n_bounds": 2}
    assert len(eight[0]["workloads"]) == 1
    assert (eight[0]["contract_id"], eight[0]["kernel"]) == (rest[0]["contract_id"], rest[0]["kernel"])
