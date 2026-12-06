# Supervisor Demonstration Report

## Status

The experiment uses a shared MNIST-adapted ResNet18 feature extractor. The MLP
head is `512 -> 256 -> 10`; the KAN head is `512 -> 16 -> 10`, with
differentiable B-spline edge functions implemented in `models/kan_layer.py`.

## Completed

- Reproducible MNIST split and normalization code in `src/datasets/mnist.py`.
- Docker CUDA environment and GPU smoke checks.
- Shared ResNet18 architecture adapted for 28 x 28 grayscale MNIST.
- Standalone, configurable KAN layer implementation.
- CUDA forward/backward and two-step training checks for both ResNet variants.

## Initial Experimental Evidence

Matched five-epoch CUDA experiments completed on the official MNIST test set:

- ResNet18 + MLP: 98.97% accuracy, 11,301,578 parameters, 257.79 seconds.
- ResNet18 + KAN: 98.86% accuracy, 11,242,874 parameters, 270.22 seconds.

This is a single-seed initial comparison, not a general performance claim. The
full JSON metrics, confusion matrices, training curves, and learned KAN edge
plots are retained under `results/` for review.
