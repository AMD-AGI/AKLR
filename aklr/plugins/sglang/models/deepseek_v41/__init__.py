# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash's host helpers without a contract, which the DeepSeek-V4.1 monokernel's spec calls: every
Engram layer's rows of a step in one gather (``engram_rows``), read from SGLang's Engram table where it lives; a
verify step's embedding, mHC broadcast and Engram rows in one launch (``head``); every Engram layer's wkv projection
split over the TP group with its exchange in one launch (``engram_proj``)."""
