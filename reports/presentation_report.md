# CNN-KAN Research Presentation Report

## Presentation Title

**ResNet18 Feature Extraction with MLP versus KAN Classifiers on MNIST**

Subtitle: *A controlled initial comparison of conventional dense and spline-based classification heads*

## Executive Summary

This project evaluates whether a Kolmogorov-Arnold Network (KAN) classification
head produces meaningful differences from a conventional Multi-Layer Perceptron
(MLP) head when both operate on the same end-to-end trained ResNet18 feature
extractor. The experiment uses MNIST and matched five-epoch configurations on
an NVIDIA RTX 3050 GPU.

Both models achieved high test accuracy. The MLP achieved 98.97%, while the KAN
achieved 98.86%. The KAN had 58,704 fewer trainable parameters (0.52% fewer),
but required 12.42 more seconds to train (4.82% slower) and had 0.0117 ms more
inference latency per image (4.88% slower). These are single-seed, initial
results, so they do not establish a general advantage or disadvantage for KANs.

## Slide 1: Research Question

**Title:** Can KAN classifier heads offer a meaningful alternative to MLP heads?

- KANs learn a univariate function on each input-output edge.
- MLPs learn fixed linear projections followed by shared activations.
- The experiment isolates the classifier head as the primary variable.
- Research question: under matched ResNet18 features, how do MLP and KAN differ
  in accuracy, cost, training behaviour, and inspectability?

**Speaker point:** This is not a comparison between two different feature
extractors. Both models train the same ResNet18 architecture from scratch.

## Slide 2: Why KAN?

- A KAN layer computes: `y_j = sum_i phi_(j,i)(x_i)`.
- Each `phi_(j,i)` is a learned univariate edge function.
- In this implementation, each edge function combines a SiLU base term and a
  learnable B-spline expansion.
- Potential value: the learned one-dimensional edge functions can be plotted
  and inspected after training.

**Speaker point:** KAN is genuine here, not a renamed MLP. Each edge has its own
spline coefficients rather than sharing one activation function.

## Slide 3: Dataset

- Dataset: MNIST handwritten digits.
- 60,000 training images and 10,000 untouched official test images.
- Ten classes, grayscale, 28 x 28 pixels.
- Training split: 54,000 training and 6,000 validation examples.
- Preprocessing: tensor conversion and normalization with mean 0.1307 and
  standard deviation 0.3081.
- The random split is reproducible with seed 42.

**Visual:** `results/plots/mnist_samples.png`

## Slide 4: Shared Feature Extractor

**Title:** MNIST-adapted ResNet18 backbone

- Started from `torchvision.models.resnet18(weights=None)`.
- Replaced the input convolution with a one-channel, 3 x 3, stride-1
  convolution.
- Removed the initial max-pooling operation for 28 x 28 images.
- Preserved all four residual stages and adaptive global average pooling.
- Output: one 512-dimensional feature vector per image.
- Both backbones are trained end-to-end from random initialization.

**Visual suggestion:** Draw `28x28x1 -> adapted ResNet18 -> 512 features`.

## Slide 5: Compared Heads

| Model | Head architecture | Key configurable settings |
| --- | --- | --- |
| ResNet18 + MLP | `Linear(512,256) -> ReLU -> Dropout(0.2) -> Linear(256,10)` | hidden size 256, dropout 0.2 |
| ResNet18 + KAN | `KANLinear(512,16) -> KANLinear(16,10)` | hidden size 16, grid 5, spline order 3 |

- Both output ten logits and use cross-entropy loss.
- The KAN and MLP heads are intentionally not parameter-matched because their
  parameterizations differ; actual parameter counts are reported.

## Slide 6: Fair Experimental Protocol

- Same ResNet18 backbone design and from-scratch initialization policy.
- Same MNIST split, preprocessing, seed, batch size, epochs, optimizer,
  learning rate, weight decay, and CUDA device.
- Seed: 42.
- Batch size: 64.
- Epochs: 5.
- Optimizer: Adam, learning rate 0.001, weight decay 0.0001.
- Test set reserved for final evaluation only.

**Speaker point:** The main planned experimental difference is the classification
head, while unavoidable parameterization differences are measured and disclosed.

## Slide 7: Reproducible GPU Environment

- Ubuntu WSL2 with Docker Desktop and NVIDIA RTX 3050 Laptop GPU (4 GiB VRAM).
- Docker image: PyTorch 2.7.0, CUDA 12.8, cuDNN 9, Python 3.11.
- CUDA was verified with `torch.cuda.is_available()`, a GPU tensor operation,
  model forward/backward checks, and two-step optimizer smoke training.
- Windows Smart App Control remained enabled; no Windows Python environment or
  Linux display driver was used.

## Slide 8: Training Behaviour

| Metric at epoch 5 | ResNet18 + MLP | ResNet18 + KAN |
| --- | ---: | ---: |
| Training loss | 0.0512 | 0.0468 |
| Training accuracy | 98.53% | 98.56% |
| Validation loss | 0.0504 | 0.0452 |
| Validation accuracy | 98.58% | 98.60% |

- Both models converged quickly from approximately 96% training accuracy after
  the first epoch.
- Final validation accuracy was extremely close: 98.58% MLP versus 98.60% KAN.
- The KAN validation curve was less stable in the early epochs; its second epoch
  validation accuracy was 96.83% before recovering.

**Visual:** `results/plots/training_comparison.png`

## Slide 9: Final Test Metrics

| Metric | ResNet18 + MLP | ResNet18 + KAN |
| --- | ---: | ---: |
| Test accuracy | **98.97%** | 98.86% |
| Test loss | **0.0333** | 0.0352 |
| Macro precision | 98.97% | 98.89% |
| Macro recall | 98.96% | 98.85% |
| Macro F1 | **98.96%** | 98.86% |
| Test errors out of 10,000 | **103** | 114 |

- Difference in test accuracy: 0.11 percentage points in favour of the MLP.
- This small difference should not be interpreted as statistically conclusive
  because only one random seed was evaluated.

## Slide 10: Computational Comparison

| Metric | ResNet18 + MLP | ResNet18 + KAN | Difference |
| --- | ---: | ---: | ---: |
| Trainable parameters | 11,301,578 | **11,242,874** | KAN: 58,704 fewer |
| Model size | 43.11 MiB | **42.89 MiB** | KAN: 0.22 MiB smaller |
| Training time | **257.79 s** | 270.22 s | KAN: 12.42 s slower |
| Inference latency/image | **0.240 ms** | 0.252 ms | KAN: 0.0117 ms slower |
| Peak GPU allocation | 410.39 MiB | **409.50 MiB** | Near equivalent |

**Timing methodology:** Inference uses one test batch, ten warm-up passes,
fifty timed passes, `torch.inference_mode()`, and CUDA synchronization before
and after timing.

## Slide 11: Error Analysis

- Use both confusion matrices to show errors are uncommon but not identical.
- MLP: 103 total errors; 26 of the errors occur on digit 7.
- KAN: 114 total errors; 38 of the errors occur on digit 7.
- KAN's most notable single confusion is digit 4 classified as digit 9 (16
  examples).
- Review representative correct and incorrect predictions before making claims
  about error mechanisms.

**Visuals:**

- `results/plots/resnet_mlp_confusion.png`
- `results/plots/resnet_kan_confusion.png`
- `results/plots/resnet_mlp_misclassified.png`
- `results/plots/resnet_kan_misclassified.png`

## Slide 12: KAN Interpretability Evidence

- The KAN layer stores a learnable spline coefficient tensor for every
  input-output edge.
- Selected learned first-layer edge functions were rendered from the saved
  ResNet-KAN checkpoint.
- These plots display the actual learned spline-plus-SiLU functions for chosen
  edges, not a theoretical illustration.
- They support inspection of local edge behaviour, but do not by themselves
  prove that the whole classifier is human-interpretable.

**Visual:** `results/kan_functions/resnet_kan_learned_edges.png`

## Slide 13: Conclusion

- Both heads achieved approximately 99% test accuracy with the shared ResNet18
  feature extractor.
- In this initial run, MLP had a small accuracy and speed advantage.
- KAN was slightly smaller and offered inspectable learned edge functions.
- The observed trade-off is: similar predictive performance, modest KAN
  computational overhead, and additional function-level visualization.

**One-sentence conclusion:** On MNIST with this five-epoch, single-seed setup,
KAN did not provide an accuracy improvement over the MLP, but it retained
competitive performance while enabling direct visualization of learned edge
functions.

## Slide 14: Limitations And Next Steps

- Only one random seed and five epochs were evaluated.
- MNIST is a small, relatively simple image-classification benchmark.
- The MLP and KAN heads have different hidden widths and parameter structures.
- No hyperparameter sweep was performed for either model.
- Inference timing is batch-based local GPU timing, not deployment latency.

Recommended follow-up experiments:

1. Run three or more seeds and report mean, standard deviation, and confidence
   intervals.
2. Compare matched parameter budgets and tune both heads with equal budget.
3. Test on Fashion-MNIST, CIFAR-10, or a domain dataset.
4. Vary KAN grid size, spline order, and hidden dimension.
5. Analyze edge-function stability across seeds and relate selected functions
   to class behaviour.

## Appendix: Reproduction Commands

```bash
docker compose build
docker compose run --rm cnn-kan python scripts/smoke_test.py
docker compose run --rm cnn-kan python scripts/explore_mnist.py
docker compose run --rm cnn-kan python scripts/train_resnet_mlp.py
docker compose run --rm cnn-kan python scripts/train_resnet_kan.py
docker compose run --rm cnn-kan python scripts/compare_models.py
docker compose run --rm cnn-kan python scripts/plot_kan_functions.py
```

Source experiment records:

- `configs/resnet_mlp.yaml`
- `configs/resnet_kan.yaml`
- `results/metrics/resnet_mlp.json`
- `results/metrics/resnet_kan.json`
- `results/metrics/comparison.json`
