# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""DeepSeek-V4.1-Flash's code without a contract around SGLang's: the DSpark step and prefill glue on the monokernel's
forward and on SGLang's own (``glue``), and the DeepSeek-V4.1 monokernel spec's host helpers: every Engram layer's
rows of a step in one gather (``engram_rows``), read from SGLang's Engram table where it lives; a verify step's
embedding, mHC broadcast and Engram rows in one launch (``head``); every Engram layer's wkv projection split over the
TP group with its exchange in one launch (``engram_proj``)."""
