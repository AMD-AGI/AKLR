# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A boundary of the draft's backbone from its math, in float32, with the two roundings the draft was trained
with: the post-norm's output and the stream are each rounded to the branch's dtype before they are read again."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MuseSparkDraftBoundaryReference"]

# how far two float32 engines' norms of one row may part, relative: their sums of squares are taken in
# different orders
_NORM_SLACK = 2.0**-16


def _rms_norm(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def _input_norm(stream, dtype, pre_weight, pre_eps, pre_gain):
    return (_rms_norm(stream.to(dtype).float(), pre_eps) * (pre_weight.float() + pre_gain)).to(dtype)


def _other_neighbour(value, rounded):
    """The value of ``rounded``'s 16-bit float dtype next to ``rounded`` on float32 ``value``'s side, as a
    float32: one unit of its bit pattern further from zero or nearer to it (the pattern is sign and magnitude)."""
    magnitude_up = value.abs() >= rounded.float().abs()
    bits = rounded.view(torch.int16).to(torch.int32)
    # nothing lies nearer to zero than zero
    step = torch.where(magnitude_up, 1, torch.where(rounded == 0, 0, -1))
    return (bits + step).to(torch.int16).view(rounded.dtype).float()


class MuseSparkDraftBoundaryReference(OpReference):
    def reference(
        self,
        *,
        branch,
        stream,
        alpha,
        beta,
        pre_weight,
        post_eps,
        post_gain,
        pre_eps,
        pre_gain,
        post_weight=None,
        **_,
    ):
        """out and the stream as the call leaves it; and what the check reads of the call."""
        dtype = branch.dtype
        x = branch.float()
        if post_weight is not None:
            x = x * (post_weight.float() + post_gain)
        normed = _rms_norm(x, post_eps)
        scaled_stream = alpha.float() * stream.float()
        new_stream = scaled_stream + beta.float() * normed.to(dtype).float()
        return {
            "out": _input_norm(new_stream, dtype, pre_weight, pre_eps, pre_gain),
            "stream": new_stream.to(stream.dtype),
            "normed": normed,
            "scaled_stream": scaled_stream,
            "beta": beta.float(),
            "pre_weight": pre_weight,
            "pre": torch.tensor([pre_eps, pre_gain], dtype=torch.float32),
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check``, with the two roundings judged as a correct kernel may take them. Two float32
        norms of one row part in their last bits, so where the post-norm's value lies at the middle of two
        values of the branch's dtype, two correct kernels round it apart and add post-norms a step apart: an
        element of the stream must be the gated sum of one of them, the nearest, or the other neighbour where
        the value is that close to their middle. The output is then judged against the input norm of the
        stream the kernel itself wrote, which is rounded once and so has one right answer."""
        produced_stream, produced_out = outputs["stream"], outputs["out"]
        failures = super().check(
            {**outputs, "stream": expected["stream"], "out": expected["out"]}, expected, schema
        )
        tensors = schema.tensors()
        dtype = produced_out.dtype
        normed, beta, scaled_stream = expected["normed"], expected["beta"], expected["scaled_stream"]
        nearest = normed.to(dtype)
        other = _other_neighbour(normed, nearest)
        is_tie = (normed - (nearest.float() + other) / 2).abs() <= normed.abs() * _NORM_SLACK
        bound = tensors["stream"].error_bounds[0][1]
        is_nearest = _is_close(produced_stream, scaled_stream + beta * nearest.float(), bound)
        is_other = _is_close(produced_stream, scaled_stream + beta * other, bound) & is_tie
        wrong = int((~(is_nearest | is_other)).sum())
        if wrong:
            failures["stream"] = (
                f"{wrong} of {produced_stream.numel()} elements are not the gated sum of the stream and the "
                "branch's post-norm"
            )
        pre_eps, pre_gain = (float(v) for v in expected["pre"])
        own = _input_norm(produced_stream, dtype, expected["pre_weight"], pre_eps, pre_gain)
        is_passed, detail = tensors["out"].error_bounds[0][1].compare(produced_out, own)
        if not is_passed:
            failures["out"] = f"against the input norm of the stream the kernel wrote: {detail}"
        return failures


def _is_close(actual, expected, bound):
    return torch.isclose(
        actual.float(), expected, rtol=bound.relative_tolerance, atol=bound.absolute_tolerance, equal_nan=True
    )
