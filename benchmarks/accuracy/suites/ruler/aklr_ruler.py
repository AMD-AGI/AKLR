# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""RULER NIAH datasets for lm-eval, lm-eval's own generator with a configurable number of samples.

lm-eval loads this file beside the aklr_* task YAMLs; the task YAML names a function per RULER task.
Metadata gives max_seq_lengths, num_samples, the essays' dataset (haystack_repo, haystack_revision) and the
tokenizer (from --model_args). lm-eval's get_haystack reads the essays from a fixed repository at no revision.
"""

import functools
import itertools
import re

import datasets
from lm_eval.tasks.ruler.common_utils import get_tokenizer, postprocess_pred, string_match_all
from lm_eval.tasks.ruler.niah_utils import TEMPLATE
from lm_eval.tasks.ruler.prepare_niah import generate_samples, get_haystack

# lm-eval's niah_utils.py arguments for each task.
VARIANTS = {
    "niah_single_1": {"type_haystack": "repeat", "type_needle_k": "words", "type_needle_v": "numbers"},
    "niah_single_2": {"type_haystack": "essay", "type_needle_k": "words", "type_needle_v": "numbers"},
    "niah_single_3": {"type_haystack": "essay", "type_needle_k": "words", "type_needle_v": "uuids"},
    "niah_multikey_1": {
        "type_haystack": "essay",
        "type_needle_k": "words",
        "type_needle_v": "numbers",
        "num_needle_k": 4,
    },
    "niah_multikey_2": {"type_haystack": "needle", "type_needle_k": "words", "type_needle_v": "numbers"},
    "niah_multikey_3": {"type_haystack": "needle", "type_needle_k": "uuids", "type_needle_v": "uuids"},
    "niah_multivalue": {
        "type_haystack": "essay",
        "type_needle_k": "words",
        "type_needle_v": "numbers",
        "num_needle_v": 4,
    },
    "niah_multiquery": {
        "type_haystack": "essay",
        "type_needle_k": "words",
        "type_needle_v": "numbers",
        "num_needle_q": 4,
    },
}


@functools.cache
def haystack(type_haystack, repo, revision):
    """get_haystack's haystack, with the essays read from the configured dataset at its revision."""
    if type_haystack != "essay":
        return get_haystack(type_haystack=type_haystack)
    essay = " ".join(datasets.load_dataset(repo, split="train", revision=revision)["text"])
    return re.sub(r"\s+", " ", essay).split(" ")


def build(task, **kwargs):
    variant = VARIANTS[task]
    tokenizer = get_tokenizer(tokenizer=kwargs.get("tokenizer"), pretrained=kwargs.get("pretrained"))
    samples = (
        generate_samples(
            haystack(variant["type_haystack"], kwargs["haystack_repo"], kwargs["haystack_revision"]),
            max_seq_length=length,
            template=TEMPLATE,
            num_samples=int(kwargs["num_samples"]),
            TOKENIZER=tokenizer,
            **variant,
        )
        for length in kwargs["max_seq_lengths"]
    )
    return {
        "test": datasets.Dataset.from_list(
            list(itertools.chain.from_iterable(samples)), split=datasets.Split.TEST
        )
    }


def niah_single_1(**kwargs):
    return build("niah_single_1", **kwargs)


def niah_single_2(**kwargs):
    return build("niah_single_2", **kwargs)


def niah_single_3(**kwargs):
    return build("niah_single_3", **kwargs)


def niah_multikey_1(**kwargs):
    return build("niah_multikey_1", **kwargs)


def niah_multikey_2(**kwargs):
    return build("niah_multikey_2", **kwargs)


def niah_multikey_3(**kwargs):
    return build("niah_multikey_3", **kwargs)


def niah_multivalue(**kwargs):
    return build("niah_multivalue", **kwargs)


def niah_multiquery(**kwargs):
    return build("niah_multiquery", **kwargs)


def process_results(doc, results):
    """Only this sample's length, as the task YAML declares only that metric."""
    return {str(doc["max_length"]): string_match_all(postprocess_pred(results), [doc["outputs"]])}


def aggregate_metrics(metrics):
    return sum(metrics) / len(metrics) if metrics else -1
