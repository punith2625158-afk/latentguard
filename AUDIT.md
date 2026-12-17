# v0.4 engineering and methodology audit

| Finding | Severity | Remediation |
|---|---|---|
| Exact-format labels conflated answer quality with format compliance; one model had 100% strict failures | High research validity | Separate endpoints for exact correctness, initial yes/no correctness, and parse failures. Archive original results. |
| Public metric and policy helpers accepted nonbinary labels, broadcastable mismatches, invalid budgets or nonfinite values | High correctness | Explicit validation and regression tests. |
| Calibration discarded tied scores even when deterministic budget cap could yield a useful intervention | Medium | Use the same capped selection in calibration and inference. Ties still depend on stable input order. |
| Qwen emitted sliding-window SDPA warning | Medium | Explicit eager attention for HF runners; repeat benchmark to test sensitivity. |
| Mutable dataset revision; question normalization ties could depend on row order | Medium | Pin observed dataset revision and deterministic tie-break. |
| Original HF adapter could use non-safetensors weights | Medium supply chain | Require safetensors and disable remote code. |
| Greedy generation inherited sampling settings | Low | Explicit generation config. |
| Large temporary bootstrap allocation | Medium | Stream bootstrap resamples. |

Not resolved: open-ended causal intervention, independent replication, large-model GPU testing, dataset contamination, robust risk calibration, full dependency vulnerability scan, third-party penetration testing. Prefix answer parsing is a bounded metric, not semantic truth. Cloud benchmarks remain exploratory. Historical results are preserved. No independent security certification is implied. Verification of v0.4 requires fresh CI results.
