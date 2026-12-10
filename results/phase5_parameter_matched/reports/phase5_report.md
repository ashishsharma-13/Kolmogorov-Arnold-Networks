# Parameter-Matched Comparison of CNN-Based MLP and KAN Classification Heads

## Abstract
This Phase 5 experiment compares MLP and KAN classification heads on a common MNIST-adapted ResNet18 feature extractor after matching head parameter counts as closely as the architectures permit. Three end-to-end runs were conducted for each model using seeds 42, 123, 2026. The MLP head used a hidden width of 144 (75,322 parameters), compared with 75,194 for the unchanged KAN head. Measured test accuracy was 98.7767% +/- 0.1002%; 95% CI +/- 0.2488% for MLP and 98.6967% +/- 0.1380%; 95% CI +/- 0.3427% for KAN. Results are observational over three seeds and do not establish statistical significance.

## Research Motivation
The original 256-wide MLP head had 133,898 parameters while the KAN head had 75,194. That unequal budget confounded head architecture with capacity. This phase controls the head parameter budget while retaining the same ResNet18 backbone, KAN configuration, data protocol, and optimizer settings.

## Experimental Objectives
The experiment tests whether a KAN classification module offers a measurable accuracy, generalisation, or efficiency difference relative to a conventional MLP when their classification-head parameter budgets are nearly equal.

## Methodology
- **Shared backbone:** from-scratch torchvision ResNet18 with a 1-channel 3x3 stride-1 input convolution, no initial max-pool, and a 512-dimensional output.
- **MLP:** `Linear(512, 144) -> ReLU -> Dropout(0.2) -> Linear(144, 10)`.
- **KAN:** `KANLinear(512, 16) -> KANLinear(16, 10)`, grid size 5, spline order 3, and SiLU base activation. Every KAN edge contains a base weight and eight B-spline coefficients; the implementation has no spline scaling parameter.
- **Parameter matching:** widths were counted programmatically. The closest positive integer MLP width is 144. The head difference is 128 parameters (0.170% of KAN head parameters).
- **Data:** MNIST, normalised with mean 0.1307 and standard deviation 0.3081. Each seed uses a deterministic 54,000/6,000 train/validation split and the untouched 10,000-example official test set.
- **Training:** Adam, learning rate 0.001, weight decay 0.0001, batch size 64, five epochs, cross-entropy loss, seeds 42, 123, 2026. Minibatch-order generators are seeded independently from model initialisation. Both models are trained end-to-end. Corresponding runs reset the global seed before model construction, and backbone initialization checksums were recorded.
- **Evaluation:** best-validation checkpoint is tested once per run. Macro metrics use all ten classes. Timing uses `torch.inference_mode()`, 10 warm-up batches, 50 timed batches, and CUDA synchronization before/after timing.

## Parameter Analysis
| Quantity | MLP | KAN | Absolute difference | Percentage difference from KAN |
| --- | ---: | ---: | ---: | ---: |
| Backbone parameters | 11,167,680 | 11,167,680 | 0 | 0.000% |
| Head parameters | 75,322 | 75,194 | 128 | 0.170% |
| Total parameters | 11,243,002 | 11,242,874 | 128 | 0.001% |

## Experimental Results
Values are mean +/- sample standard deviation; 95% confidence intervals use a t critical value for n=3.

| Metric | MLP | KAN |
| --- | ---: | ---: |
| Test accuracy | 98.7767% +/- 0.1002%; 95% CI +/- 0.2488% | 98.6967% +/- 0.1380%; 95% CI +/- 0.3427% |
| Test loss | 0.0396 +/- 0.0068; 95% CI +/- 0.0168 | 0.0423 +/- 0.0029; 95% CI +/- 0.0071 |
| Macro precision | 0.9878 +/- 0.0010; 95% CI +/- 0.0025 | 0.9870 +/- 0.0012; 95% CI +/- 0.0029 |
| Macro recall | 0.9876 +/- 0.0010; 95% CI +/- 0.0025 | 0.9868 +/- 0.0016; 95% CI +/- 0.0039 |
| Macro F1 | 0.9877 +/- 0.0010; 95% CI +/- 0.0025 | 0.9868 +/- 0.0014; 95% CI +/- 0.0034 |
| Test errors | 122.3333 +/- 10.0167; 95% CI +/- 24.8827 | 130.3333 +/- 13.7961; 95% CI +/- 34.2715 |
| Checkpoint size (bytes) | 45056164.3333 +/- 163.0501; 95% CI +/- 405.0389 | 45057025.6667 +/- 139.0012; 95% CI +/- 345.2981 |
| Peak GPU memory (bytes) | 444072960.0000 +/- 26918414.7733; 95% CI +/- 66869049.2788 | 473937237.3333 +/- 45945476.8919; 95% CI +/- 114134891.8314 |
| Training time (s) | 392.5188 +/- 69.4896; 95% CI +/- 172.6218 | 385.1624 +/- 102.7573; 95% CI +/- 255.2632 |
| Inference latency (ms/image) | 0.3390 +/- 0.0144; 95% CI +/- 0.0359 | 0.3177 +/- 0.0581; 95% CI +/- 0.1443 |

### Results Across Seeds: MLP
| Seed | Test accuracy | Test loss | Macro F1 | Training seconds | Latency ms/image |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 98.7400% | 0.037139 | 0.9873 | 470.98 | 0.3227 |
| 123 | 98.8900% | 0.034503 | 0.9888 | 367.85 | 0.3502 |
| 2026 | 98.7000% | 0.047305 | 0.9869 | 338.73 | 0.3440 |

### Results Across Seeds: KAN
| Seed | Test accuracy | Test loss | Macro F1 | Training seconds | Latency ms/image |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 98.5400% | 0.044958 | 0.9853 | 500.27 | 0.3443 |
| 123 | 98.7500% | 0.039288 | 0.9873 | 352.54 | 0.3576 |
| 2026 | 98.8000% | 0.042767 | 0.9879 | 302.68 | 0.2511 |

## Visual Analysis
The plots are stored in `../plots/`: `test_accuracy.png`, `test_loss.png`, `macro_f1.png`, `training_time.png`, `inference_latency.png`, `head_parameters.png`, `total_parameters.png`, and `individual_seed_results.png`. Error bars in aggregate plots show sample standard deviation. The seed plot exposes run-to-run variation rather than concealing it in an average.

## Discussion
The observed mean test-accuracy difference (KAN minus MLP) is -0.0800 percentage points. With only three paired seeds, the corresponding 95% interval is wide (0.3943 percentage points half-width), so this experiment does not support a claim of statistical significance. Accuracy, loss, F1, and computational costs should be interpreted as estimates under this specific five-epoch MNIST protocol, not as general properties of KANs.

## Limitations
- MNIST is a limited, low-complexity image-classification setting.
- Training is limited to five epochs.
- Three seeds provide limited statistical power.
- The parameter match is approximate by 128 head parameters (0.170%).
- Training time, latency, and GPU-memory results are hardware- and software-dependent.
- The shared backbone is initialized identically for paired runs, but the heads are structurally different and therefore do not have identical complete-model initializations.

## Conclusion
This phase establishes a controlled, near-parameter-matched comparison of the two heads. It reports measured differences without treating small three-seed differences as proof of superiority. The results support conclusions only for this ResNet18/MNIST/five-epoch configuration.

## Future Work
Phase 6, involving extended datasets such as Fashion-MNIST and CIFAR-10, is deferred to a later stage.

## Reproducibility
- **Environment:** Python 3.11.12, PyTorch 2.7.0+cu128, CUDA 12.8, GPU `NVIDIA GeForce RTX 3050 Laptop GPU`, device `cuda`.
- **Dependencies:** `requirements-linux.txt` in the CUDA Docker environment defined by `Dockerfile` and `docker-compose.yml`.
- **Configuration:** `configs/phase5_parameter_matched.yaml`.
- **Command:** `docker compose run --rm cnn-kan python scripts/run_phase5_parameter_matched.py`.
- **Outputs:** per-run JSON files in `../metrics/`, aggregate JSON and CSV in `../metrics/`, checkpoints in `../checkpoints/`, logs in `../logs/`, and plots in `../plots/`.
