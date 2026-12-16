# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, request by request on the host: the ranks' columns side by side, each verified row's
token the first of its largest float32 values (NaN as -inf), the synthetic draw Triton's Philox 4x32-10 as
``tl.rand`` computes it, in Python integers."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["GreedyVerifyReference", "uniform"]

_MASK = 0xFFFFFFFF
# tl.rand's scale of a 31-bit draw and vLLM's floor (tl_rand32 without zero), float32
_SCALE = torch.tensor(4.6566127342e-10, dtype=torch.float32)


def _philox(seed: int, offset: int) -> int:
    """The first word of Triton's 32-bit Philox 4x32-10 (``tl.randint``) at an int64 offset."""
    seed &= (1 << 64) - 1
    k0, k1 = seed & _MASK, seed >> 32
    c0, c1, c2, c3 = offset & _MASK, (offset >> 32) & _MASK, 0, 0
    for _ in range(10):
        p0, p2 = 0xCD9E8D57 * c2, 0xD2511F53 * c0
        c0, c2 = (p0 >> 32) ^ c1 ^ k0, (p2 >> 32) ^ c3 ^ k1
        c1, c3 = p0 & _MASK, p2 & _MASK
        k0, k1 = (k0 + 0x9E3779B9) & _MASK, (k1 + 0xBB67AE85) & _MASK
    return c0


def uniform(seed: int, offset: int) -> torch.Tensor:
    """vLLM's ``tl_rand32(seed, offset, includes_zero=False)``: ``tl.rand`` floored at its smallest positive draw,
    float32."""
    x = _philox(seed, offset)
    x = x - (1 << 32) if x >= 1 << 31 else x
    x = ~x if x < 0 else x
    return torch.maximum(torch.tensor(x, dtype=torch.float32) * _SCALE, _SCALE)


class GreedyVerifyReference(DistOpReference):
    def reference(self, calls, rank):
        """The outputs and the written request state of rank ``rank``'s call, the same on every rank."""
        call = calls[rank]
        device = call["logits"].device
        vocab = call["output_bin_counts"].shape[1]
        logits = torch.cat([c["logits"].cpu() for c in calls], dim=-1)[:, :vocab].float()
        tokens = logits.nan_to_num(nan=-torch.inf).argmax(dim=-1).tolist()
        host = {
            name: call[name].cpu().clone() if torch.is_tensor(call[name]) else call[name]
            for name in call
            if name != "logits"
        }
        idx_mapping = host["idx_mapping"].tolist()
        cu = host["cu_num_logits"].tolist()
        rows = host["logits_indices"].tolist()
        input_ids, positions = host["input_ids"].tolist(), host["positions"].tolist()
        prefill_len, seeds = host["prefill_len"].tolist(), host["seeds"].tolist()
        rates = host.get("rates")
        steps = host["draft_tokens"].shape[1]
        n_reqs = len(idx_mapping)
        sampled = torch.full((n_reqs, steps + 1), -1, dtype=torch.int64)
        num_sampled = torch.zeros(n_reqs, dtype=torch.int32)
        num_rejected = torch.zeros(n_reqs, dtype=torch.int32)
        num_drafted = (host["draft_tokens"][host["idx_mapping"]] != -1).sum(dim=-1)
        num_verified = torch.minimum(host["cu_num_logits"].diff().long() - 1, num_drafted)
        qsl = host["query_start_loc"].tolist()
        for r, slot in enumerate(idx_mapping):
            start, end = cu[r], cu[r + 1]
            out, accepted = [], 0
            for i in range(end - start - 1):
                t = start + i
                draft = input_ids[rows[t + 1]]
                # a draft slot of a step that starts within the prefill is a placeholder
                valid = draft >= 0 and positions[rows[t + 1]] - (i + 1) >= prefill_len[slot]
                if rates is not None:
                    accept = bool(uniform(seeds[slot], positions[rows[t]]) < rates[i]) and valid
                else:
                    accept = valid and tokens[t] == draft
                out.append(draft if accept else tokens[t])
                if not accept:
                    break
                accepted += 1
            if accepted == end - start - 1:
                out.append(tokens[end - 1])
            n = accepted + 1
            if host["seq_lens"][r] < prefill_len[slot]:  # a chunk of a prefill: nothing sampled
                n, rejected = 0, 0
            else:
                rejected = end - start - n
            num_sampled[r], num_rejected[r] = n, rejected
            sampled[r, :n] = torch.tensor(out[:n], dtype=torch.int64)
            # vLLM's post_update
            length = int(host["total_len"][slot])
            if n:
                host["last_sampled_tokens"][slot, 0] = sampled[r, n - 1]
                host["total_len"][slot] = length + n
            for token in out[:n]:
                host["all_token_ids"][slot, length] = token
                host["output_bin_counts"][slot, token] += 1
                length += 1
            host["num_computed_tokens"][slot] += qsl[r + 1] - qsl[r] - rejected
        expected = {
            "sampled": sampled,
            "num_sampled": num_sampled,
            "num_rejected": num_rejected,
            "num_drafted": num_drafted,
            "num_verified": num_verified,
            **{
                name: host[name]
                for name in (
                    "num_computed_tokens",
                    "last_sampled_tokens",
                    "output_bin_counts",
                    "all_token_ids",
                    "total_len",
                )
            },
        }
        return {name: tensor.to(device) for name, tensor in expected.items()}
