# Source-only transfer results

[Successful run 50094023541](https://github.com/punith2625158-afk/latentguard/actions/runs/50094023541), commit a120857ca089d19a3b6e787424070d19a6fce644. All 38 tests passed. Raw report: results/transfer.json. Each target split contains 120 examples.

| Source → target | Split | Full-vocabulary AUROC | Latent AUROC | Paired difference, 95% clustered bootstrap interval |
|---|---|---:|---:|---|
| SmolLM2 → Qwen | ID | .4183 | .5258 | +.1076 [-.0622, .2702] |
| SmolLM2 → Qwen | OOD | .5044 | .4273 | -.0771 [-.3194, .1431] |
| Qwen → SmolLM2 | ID | .4782 | .4382 | -.0400 [-.2620, .1546] |
| Qwen → SmolLM2 | OOD | .4387 | .5972 | +.1585 [-.0464, .3846] |

All four intervals include zero. The source-only latent probe does not demonstrate robust transfer. The SmolLM2-to-Qwen latent model accepted every example and assigned extremely low risks, yielding Brier scores above .84 on both splits. The reverse direction accepted no OOD examples. Source calibration did not generalize. These are important negative results; no safety guarantee follows.

A subsequent benchmark evaluates natural-language generation and an explicitly separate unlabeled feature-harmonization experiment. The latter is *not* zero-shot source-only transfer. Its hypothesis is that marginal rank normalization can reduce model-scale mismatch; it must be tested on held-out data, not assumed to work.
