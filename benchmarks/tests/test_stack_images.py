# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
import json

import pytest
from utils import image as ci_image
from utils.targets import load_targets

MI30X = "example.invalid/sglang:mi30x@sha256:" + "a" * 64
MI35X = "example.invalid/sglang:mi35x@sha256:" + "b" * 64
VLLM = "example.invalid/vllm:any@sha256:" + "c" * 64


@pytest.fixture
def stack(tmp_path, monkeypatch):
    path = tmp_path / "stack.json"
    path.write_text(json.dumps({"sglang_image": {"gfx942": MI30X, "gfx950": MI35X}, "vllm_image": VLLM}))
    monkeypatch.setattr(ci_image, "STACK", path)
    return path


def test_an_image_pinned_per_arch_is_taken_for_the_arch_and_one_image_for_every_arch(stack):
    assert ci_image.ci_images("gfx942", stack) == {"sglang": MI30X, "vllm": VLLM}
    assert ci_image.ci_images("gfx950", stack) == {"sglang": MI35X, "vllm": VLLM}
    assert ci_image.run_image("sglang", "gfx942") == MI30X
    assert ci_image.run_image("vllm", "gfx942") == VLLM


def test_an_arch_without_an_image_is_an_error_of_its_framework_only(stack):
    with pytest.raises(ValueError, match="sglang_image pins no image for gfx90a"):
        ci_image.run_image("sglang", "gfx90a")
    assert ci_image.run_image("vllm", "gfx90a") == VLLM


def test_an_image_not_pinned_by_digest_is_an_error(stack):
    stack.write_text(
        json.dumps({"sglang_image": {"gfx950": "example.invalid/sglang:latest"}, "vllm_image": VLLM})
    )
    with pytest.raises(ValueError, match="sglang_image must be an image tag pinned by digest"):
        ci_image.run_image("sglang", "gfx950")


def test_stack_json_pins_each_framework_for_every_target_arch():
    for target in load_targets().values():
        images = ci_image.ci_images(target["arch"])
        assert all(ci_image.pinned_image(image) for image in images.values())
