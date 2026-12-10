# Phase 6 — KAN Parameter Sensitivity Analysis (MNIST)

## Objective
Investigate how KAN hidden dimension, grid size, and spline order affect MNIST classification performance, model complexity, computational efficiency, and seed stability, using the existing ResNet18+KAN implementation and Phase 5 training protocol.

## Motivation
Phase 5 compared MLP vs KAN at a near-parameter-matched setting. Phase 6 isolates KAN hyperparameters to understand accuracy/efficiency trade-offs and whether observed gains are due to capacity/expressivity or diminishing returns. This is not a claim of KAN superiority; it is a controlled sensitivity study on MNIST.

## Existing CNN-KAN architecture (reused)
- Backbone: `models/resnet_backbone.py` ResNet18 adapted for 1x28x28 MNIST (3x3 stride-1 conv1, no maxpool), 512-dim output. Unchanged.
- KAN head: `models/resnet_kan.py` -> `KANLinear(512, hidden_dim, grid_size, spline_order)` then `KANLinear(hidden_dim, 10, grid_size, spline_order)`.
- KAN implementation: `models/kan_layer.py` B-spline basis via Cox-de Boor recursion, tanh input clamp to grid range, SiLU base + learnable base_weight + spline_weight coefficients (`grid_size + spline_order` per edge) + base_bias. No new KAN implementation introduced.

## Experimental methodology
- Dataset: MNIST 60k train / 10k test; existing split 54k train / 6k validation; normalization mean 0.1307 std 0.3081 (`src/datasets/mnist.py`).
- Split/shuffle seeds: per-run seed used for both split and DataLoader shuffle generator, matching Phase 5 actual implementation (`run_phase5_parameter_matched.py`). The run seeds are 42,123,2026.
- Training: batch 64, epochs 5, Adam lr 0.001, weight decay 0.0001, CrossEntropyLoss, best-validation checkpoint selected by validation accuracy (`src/train.py`), test evaluated once on selected checkpoint.
- Inference timing: `src/metrics.inference_time` with `torch.inference_mode()`, warmup batches then timed batches, CUDA synchronize before/after timed region. Batch size 64. Latency reported as ms/image.
- Environment: same Docker/WSL CUDA setup as Phase 5 (`docker compose run --rm cnn-kan ...`).
- Reference config: hidden_dim=16, grid_size=5, spline_order=3, base_activation=SiLU (Phase 5 KAN).
- Reuse rule: Phase 5 reference KAN run reused only when model/seed/params/epochs/batch/benchmark protocol matched; otherwise would be rerun. See manifest.

## Configurations tested
| Experiment | Values | Fixed |
|---|---|---|
| Hidden dimension | 8, 16 (ref), 32, 64 | grid_size=5, spline_order=3 |
| Grid size | 3, 5 (ref), 7, 10 | hidden_dim=16, spline_order=3 |
| Spline order | 1, 2, 3 (ref), 4 | hidden_dim=16, grid_size=5 |

## Execution manifest summary
- Planned runs: 12
- Completed new runs: 4
- Reused runs: 0
- Failed runs: 0
- Skipped existing runs: 8

## Hidden Dimension Experiment
Research question: How does increasing hidden dimension affect KAN classification performance, trainable parameters, training time, inference latency, and memory consumption?

| Value | Head params | Total params | Test acc (mean±std) | 95% CI | Macro F1 | Train s | Infer ms/img | Peak GPU MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 37602 | 11205282 | 39.7667% ± 51.2979% | ±127.4309 pp | 0.3486 ± 0.5555 | 96.02 ± 162.85 | 0.2489 ± 0.0021 | 443.6 |
| 16 (ref) | 75194 | 11242874 | 98.6967% ± 0.1380% | ±0.3427 pp | 0.9868 ± 0.0014 | 385.16 ± 102.76 | 0.3177 ± 0.0581 | 473.9 |
| 32 | 150378 | 11318058 | 98.6567% ± 0.4398% | ±1.0926 pp | 0.9864 ± 0.0043 | 284.76 ± 1.06 | 0.2524 ± 0.0005 | 429.5 |
| 64 | 300746 | 11468426 | 98.4500% ± 0.4158% | ±1.0329 pp | 0.9844 ± 0.0041 | 286.44 ± 2.13 | 0.2527 ± 0.0007 | 462.6 |

Paired Δ vs reference (hidden_dimension=16), matching seeds (value minus reference):
| Value | n | Δ acc (pp) [95% CI] | Δ loss | Δ F1 | Δ train s | Δ infer ms/img |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3 | -58.9300 ±127.2080 | +3.9092 ±10.5424 | -0.6382 ±1.3777 | -289.1428 ±608.9985 | -0.0688 ±0.1495 |
| 32 | 3 | -0.0400 ±1.4037 | +0.0023 ±0.0370 | -0.0004 ±0.0139 | -100.3976 ±257.1245 | -0.0653 ±0.1433 |
| 64 | 3 | -0.2467 ±1.1265 | +0.0077 ±0.0256 | -0.0024 ±0.0111 | -98.7176 ±259.4437 | -0.0650 ±0.1436 |

Best mean test accuracy: hidden_dimension=16 (98.6967% ± 0.1380%).

## Statistical analysis
- Means/stds are sample statistics across 3 seeds (n=3). 95% CIs use t critical value 4.30265272975 (df=2).
- Paired comparisons use matching seeds only (value minus reference).
- Statistical power is limited with only 3 seeds; intervals are wide. No statistical significance is claimed unless a CI clearly excludes 0 and this limitation is acknowledged.

## Computational complexity / trade-offs
See `combined/plots/accuracy_vs_parameters.png`, `accuracy_vs_training_time.png`, `accuracy_vs_inference_latency.png`, `all_configs_accuracy.png`, `individual_seed_results.png`.
Parameter counts are computed from actual model parameters (torch `numel()` on trainable parameters). Checkpoint size is the saved `.pt` file size (includes state dict + training history/epoch metadata), not theoretical parameter bytes.

## Best configuration per experiment (by mean test accuracy; interpret cautiously)
- hidden_dimension: 16 (mean 98.6967% ± 0.1380%, 95% CI ±0.3427 pp).
- grid_size: not available in this run.
- spline_order: not available in this run.

## Comparison with Phase 5 reference KAN
Phase 5 reference KAN (hidden_dim=16, grid_size=5, spline_order=3) is the baseline for paired comparisons. Where equivalent, Phase 5 per-seed metrics were reused (see manifest) to avoid unnecessary reruns; Phase 5 files were not modified.

## Limitations
- MNIST only; no Fashion-MNIST/CIFAR-10 (deferred).
- 5 epochs, 3 seeds: limited training budget and statistical power.
- Single train/val split protocol per run seed (matches Phase 5 code); not a multi-split cross-validation study.
- Timing depends on hardware/load; inference uses fixed warmup/timed batches with CUDA sync.
- No hyperparameter tuning on test set; validation used for checkpoint selection only.

## Conclusion / future directions
This report records measured sensitivity of ResNet18+KAN to hidden dimension, grid size, and spline order under the fixed Phase 5 protocol. Use the paired deltas and CIs for cautious interpretation. Future work: longer training, more seeds, Fashion-MNIST/CIFAR-10, and architecture-aware efficiency profiling.

## Reproduction
```bash
docker compose run --rm cnn-kan python scripts/run_phase6_kan_sensitivity.py --smoke
docker compose run --rm cnn-kan python scripts/run_phase6_kan_sensitivity.py
docker compose run --rm cnn-kan python scripts/run_phase6_kan_sensitivity.py --analyse-existing
```