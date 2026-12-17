# Cross-model transfer protocol

This extension tests an explicit hypothesis: fixed-dimensional activation summaries at relative transformer depths may carry failure signals that transfer across models without target-specific fitting. The comparator includes candidate logits, full-vocabulary entropy, top-token confidence, margin, digit probability mass and maximum digit log probability. The augmented probe adds normalized activation moments, sparsity and adjacent-depth cosine summaries. The two directions are trained independently on source probe-training rows; thresholds are selected exclusively on source calibration rows. No target labels enter fitting or threshold selection. Target test and OOD sets report AUROC, AP, Brier, selective risk/coverage and paired group-bootstrap AUROC differences. Single-class sources are reported as undefined rather than forced into an estimate.

This is exploratory, not an originality claim: summaries discard neuron-specific information, model tokenization differs, and normalized features need not be semantically comparable. The task seed is fresh but the arithmetic family is reused. The OOD split changes both range and operation; separate shift attribution and free-form evaluation remain necessary. Bootstrap intervals describe conditional sampling variation, not variation across model families. Full-vocabulary features are controls for uncertainty, while correctness is still candidate-restricted.

Run:
```
python -m latentguard.transfer --models HuggingFaceTB/SmolLM2-135M-Instruct Qwen/Qwen2.5-0.5B-Instruct --groups 60 --output results/transfer.json
```

Use --revisions with the two recorded model commit SHAs to reproduce exactly. CI uploads raw JSON. A completed experiment, not a workflow definition, is required before claiming transfer success.
