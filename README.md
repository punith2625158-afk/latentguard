# LatentGuard v0.4

Research toolkit for activation-based failure prediction and selective intervention in transformers. A research prototype, not a production safety system or general hallucination detector.

## Quick start

- Python 3.10+, CPU sufficient for the toy transformer.
- Create a virtual environment and run: pip install -e ".[dev]"
- Tests: python -m pytest -q
- Baseline: python -m latentguard.cli --epochs 3 --output results/baseline.json
- Advanced: python -m latentguard.advanced --seed 42 --output results/advanced-42.json

The advanced experiment adds centered full-logit features (a stronger baseline), a training-fitted standardized activation distance gate with an ID-calibrated 95th percentile threshold, realized-budget-matched random retry, and additive activation steering with reverse, norm-matched random and zero controls. Direction and layer are derived from probe-training/calibration; strength is selected on calibration only. These are exploratory results on the original task family, not independent confirmation. See ADVANCED_RESULTS.md.

## Architecture and research design

- Three-layer causal PyTorch transformer trained on synthetic final-digit arithmetic.
- Group-disjoint model-training, probe-training, calibration, and held-out test splits; OOD operands outside the training range.
- Logistic failure probes, output-only comparisons, and calibration-set layer selection.
- Ridge estimates of paired retry benefit, calibration-only policy thresholds, and bounded retries.
- Clustered bootstrap intervals, damage and correction counts, AUROC, AP, Brier score and intervention utility.
- Additive residual-stream steering at the final token with matched controls.

Reproduce v0.2 by running the advanced command above for seeds 7, 19 and 42 (three training epochs). Reports contain task fingerprints and package versions.

## Optional open-weight adapter

Install the hf extra and run: python -m latentguard.cli --backend hf --model-id YOUR_MODEL_ID --revision YOUR_COMMIT_SHA --device cuda --output results/hf.json

Only decoder-only models and ten distinct single-token digit continuations are supported. Remote code loading is disabled. The adapter has not been tested with downloaded pretrained weights or GPU hardware. The ten-way probabilities are conditional on the candidate digits.

## Limitations

Undertrained toy models and repeated synthetic task families are not independent, real-world LLM evaluation. Steering is not mechanistic proof, and the gate is not a validated OOD detector. Retry benefit and generalizable steering improvement are not established. Fresh task families, pretrained models, stronger controls, independent replication and a comprehensive literature review are required before claiming a novel scientific result.

## Pretrained model validation (v0.3)

Two real pretrained decoder-only models completed CPU experiments in [GitHub Actions](https://github.com/punith2625158-afk/latentguard/actions/runs/50093401178). See [PRETRAINED_RESULTS.md](PRETRAINED_RESULTS.md) for results and limitations and `results/pretrained-*-metrics.json` for the complete logged layer metrics. The earlier claim of untested pretrained weights applies to the original single-prompt adapter, not the validated batched evaluation backend. The [transfer protocol](TRANSFER_PROTOCOL.md) defines a separate source-only cross-model experiment with full-vocabulary controls; results require successful execution of that workflow.

## Cross-model and natural-language experiments

[Transfer results](TRANSFER_RESULTS.md) document mixed transfer and serious calibration failure. [Natural-language protocol](BOOLQ_PROTOCOL.md) adds actual generated answers on BoolQ and a separate unlabeled harmonization hypothesis; the latter is not source-only transfer. Workflows and raw results, when completed, are the verification source.

## v0.4 audit

See [AUDIT.md](AUDIT.md) for findings, [BOOLQ_RESULTS_V03.md](BOOLQ_RESULTS_V03.md) for the historical benchmark, and [results/boolq-v03.json](results/boolq-v03.json) for its logged report. The revised evaluator separately models exact-format correctness, initial yes/no correctness and initial-answer parse failure. Earlier results remain historical; the eager-attention benchmark is not equivalent to the previous SDPA run. No calibrated safety or robust transfer claim is made.
