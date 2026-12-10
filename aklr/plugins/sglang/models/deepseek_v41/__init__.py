# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash's host helpers without a contract: every Engram layer's rows of a step in one gather
(``engram_rows``), read from SGLang's Engram table where it lives (a host-registered table under
``SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE``: no tensor an op could take). The DeepSeek-V4.1 monokernel's spec
calls it; sgl-amd-mono's (``monokernels/VENDORED.md``)."""
