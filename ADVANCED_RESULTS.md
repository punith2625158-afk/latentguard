# v0.2 exploratory results

23 local tests passed (11 original + 12 advanced). Three CPU runs with three training epochs completed.

| Seed | ID full-logit AUROC | ID latent AUROC | OOD full-logit AUROC | OOD latent AUROC | OOD learned steering gain (pp) | OOD random steering gain (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 7 | .80106 | .81782 | .76138 | .78888 | 0.00 | 0.00 |
| 19 | .88487 | .88933 | .79870 | .78561 | +0.48 | +0.95 |
| 42 | .90846 | .91865 | .82053 | .81419 | -0.24 | -0.48 |

ID descriptive mean: 0.8648 vs 0.8753. OOD mean: 0.7935 vs 0.7962. The latent probe beats the full-logit baseline on all three ID runs but only one OOD run. Seed 7 calibration selected zero steering. Seed 19 random control outperformed learned steering on OOD. Seed 42 reverse steering improved OOD accuracy by 1.67 pp, whereas the learned direction decreased it. No robust intervention benefit or validated shift detection is established. The shift gate rejected 7.38%, 6.67% and 16.19% of OOD examples respectively, with ID rejection of 3.15%, 8.47% and 5.75%. These experiments reuse the synthetic task family and seeds of v0.1. No pretrained LLM results or research novelty claims.
