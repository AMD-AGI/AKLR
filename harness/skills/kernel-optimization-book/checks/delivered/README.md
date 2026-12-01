# Definition files the library no longer holds

A test case times the kernel it names. When the library replaces or withdraws a definition file a test case was
measured on, the file as measured is kept here, under its own directory and file name, and `kbcheck.delivered`
finds it when the path in the checkout is gone.

| File | What happened to it in the library |
|---|---|
| `gemm_n6144_k16384/83ba6c53658c6b24.json` | The bf16 split-K GEMM at N 6144, K 16384 with a counter and a compare-and-swap retry. The library keeps this name with no kernel (`64b14e5cfe2686ea.json`, `"sources": []`) |
