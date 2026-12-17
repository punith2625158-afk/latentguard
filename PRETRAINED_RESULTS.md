# Pretrained evaluation: measured results

**Status:** Both jobs completed successfully in [GitHub Actions run 50093401178](https://github.com/punith2625158-afk/latentguard/actions/runs/50093401178), at commit `7c0ac9f1c9b9fb25d4e0f75ace18d897be66802d`. Each job also reported 29 passing tests. The original unbatched HF adapter is not independently tested; the batched backend is now validated with real downloaded weights.

The model-specific probes were fitted on 160 probe-training examples, selected using 160 calibration examples, then scored on 160 ID and 160 OOD examples per model. The comparator uses full ten-candidate logits plus conditional uncertainty features. The selected layer minimizes calibration Brier score, never test AUROC.

| Model | Selected layer (zero-based) | ID task accuracy | ID baseline AUROC | ID latent AUROC | OOD task accuracy | OOD baseline AUROC | OOD latent AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 13 | 20.625% | .6342 | .7783 | 13.75% | .5306 | .5599 |
| SmolLM2-135M-Instruct | 0 | 6.25% | .4613 | .5133 | 7.50% | .6402 | .6672 |

**Interpretation.** Both selected probes had higher descriptive AUROC than the corresponding candidate-logit probe on both held-out splits, but the ID SmolLM2 discrimination remained close to chance. The models' low arithmetic accuracy means that the failure labels are highly imbalanced. These four descriptive comparisons are not a significance claim. Qwen OOD Brier deteriorated from .1228 to .3680, despite a small AUROC improvement. SmolLM2 ID Brier also worsened (.0714 to .0796). Qwen's shift gate rejected 12.5% of ID rows and 97.5% of OOD rows; SmolLM2 rejected .625% and 25% respectively. The Qwen job emitted a sliding-window-attention SDPA compatibility warning; sensitivity to another attention implementation remains untested. These results are exploratory on restricted digit choices and cannot demonstrate general hallucination detection or robust safety intervention.

The JSON files in results/ preserve the logged metrics for every layer and split. The original full reports (including model revision and retry policy metrics) are available as workflow artifacts `pretrained-qwen` (ID 17134781974) and `pretrained-smollm2` (ID 17134653162). These artifact IDs and the run link are recorded for provenance. Artifact retention may expire. Separate source-only transfer and full-vocabulary controls are defined in TRANSFER_PROTOCOL.md; no results are asserted here.
