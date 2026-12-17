# Historical BoolQ results (v0.3)

[Successful cloud run](https://github.com/punith2625158-afk/latentguard/actions/runs/50094971765), 80 held-out passages/model. Full logged report: results/boolq-v03.json.

| Model | Exact format + correctness | Initial yes/no accuracy | Exact-format invalid | Output AUROC | Latent AUROC |
|---|---:|---:|---:|---:|---:|
| SmolLM2 | 0% | 56.25% | 100% | undefined | undefined |
| Qwen | 62.5% | 63.75% | 3.75% | .6193 | .6327 |

Qwen paired AUROC gain .0133, 95% interval [-.0990,.1373]. No statistically supported improvement. SmolLM2 exact correctness was single-class, so AUROC is undefined. Rank harmonization did not establish latent transfer: SmolLM2→Qwen output AUROC .6387 vs latent .5247, paired interval [-.3412,.1199]. Neither strict nor prefix metrics measure general hallucination. v0.4 adds distinct probe endpoints and explicit eager attention. Results from changed implementations must be reported separately.
