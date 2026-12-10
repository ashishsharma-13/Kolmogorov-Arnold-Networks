# Phase 6 — Hidden Dimension Sensitivity

## Objective
Evaluate how KAN hidden dimension affects accuracy, complexity, and efficiency on MNIST (ResNet18 backbone unchanged).

## Fixed settings
- Dataset: MNIST (54k/6k/10k split, split/shuffle seed = run seed as in Phase 5).
- Training: Adam lr=0.001, wd=0.0001, batch=64, epochs=5, CE, best-validation checkpoint.
- Reference: hidden_dim=16, grid_size=5, spline_order=3, base_activation=SiLU.

## Results (mean ± sample std, 95% t CI, n=3)
| Value | Head params | Total params | Test acc | 95% CI | Test loss | Macro F1 | Train s | Infer ms/img | Peak GPU bytes | Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8  | 37602 | 11205282 | 39.7667% ± 51.2979% | ±127.4309 pp | 3.951583 ± 4.241872 | 0.3486 ± 0.5555 | 96.02 ± 162.85 | 0.2489 ± 0.0021 | 443572565 | completed,completed,completed |
| 16 (ref) | 75194 | 11242874 | 98.6967% ± 0.1380% | ±0.3427 pp | 0.042338 ± 0.002860 | 0.9868 ± 0.0014 | 385.16 ± 102.76 | 0.3177 ± 0.0581 | 473937237 | reused_phase5,reused_phase5,reused_phase5 |
| 32  | 150378 | 11318058 | 98.6567% ± 0.4398% | ±1.0926 pp | 0.044630 ± 0.012377 | 0.9864 ± 0.0043 | 284.76 ± 1.06 | 0.2524 ± 0.0005 | 429456554 | completed,completed,completed |
| 64  | 300746 | 11468426 | 98.4500% ± 0.4158% | ±1.0329 pp | 0.050075 ± 0.011532 | 0.9844 ± 0.0041 | 286.44 ± 2.13 | 0.2527 ± 0.0007 | 462586026 | completed,completed,completed |

## Paired difference vs reference (config minus reference, matching seeds)
Positive accuracy diff means config > reference. Only 3 seeds: limited statistical power; no significance claim unless CI excludes 0 and assumptions noted.
| Value | n | Δ test acc (pp) | 95% CI | Δ loss | Δ F1 | Δ train s | Δ infer ms/img |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3 | -58.9300 | ±127.2080 | +3.9092 | -0.6382 | -289.1428 | -0.0688 |
| 32 | 3 | -0.0400 | ±1.4037 | +0.0023 | -0.0004 | -100.3976 | -0.0653 |
| 64 | 3 | -0.2467 | ±1.1265 | +0.0077 | -0.0024 | -98.7176 | -0.0650 |

## Plots
See `plots/` for `hidden_dimension_test_accuracy.png`, `hidden_dimension_test_loss.png`, `hidden_dimension_parameters.png`, `hidden_dimension_training_time.png`, `hidden_dimension_inference_latency.png`.
