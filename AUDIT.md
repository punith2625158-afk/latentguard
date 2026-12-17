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

## Dependency security follow-up

Historical experiment environments pinned Transformers 4.51.3, affected by published package advisories including [CVE-2025-3933](https://github.com/advisories/GHSA-37mw-44qp-f5jm) and other later-fixed issues. This does not establish exploitability in this project's decoder-only execution path. New workflows use Transformers 5.27.1, Hub 2.7.0 and Datasets 5.2.0, and the optional package extra excludes the older Transformers line. Compatibility requires fresh model runs. Added a non-suppressing pip-audit CI job with a retained JSON report, and disabled checkout credential persistence. A successful dependency scan does not cover arbitrary unreported flaws, operating-system libraries or skipped distributions. Do not call the repository vulnerability-free.
