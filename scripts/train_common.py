import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import ResNetKAN, ResNetMLP
from src.datasets import get_mnist_loaders
from src.evaluate import (
    classification_metrics, get_confusion_matrix, prediction_examples
)
from src.metrics import evaluate, inference_time
from src.train import fit
from src.utils import count_parameters, save_json, seed_everything
from src.visualize import (
    plot_confusion, plot_kan_edges, plot_prediction_examples
)


def build_model(config):
    name = config["model"]
    if name == "resnet_mlp":
        return ResNetMLP(config.get("hidden_dim", 256), config.get("dropout", 0.2))
    if name == "resnet_kan":
        return ResNetKAN(
            config.get("hidden_dim", 16), config.get("grid_size", 5),
            config.get("spline_order", 3),
        )
    raise ValueError(f"unknown model: {name}")


def run(config_path, max_train_batches=None, max_val_batches=None, max_test_batches=None):
    config = yaml.safe_load(Path(config_path).read_text())
    seed_everything(config["seed"])
    requested_device = config.get("device", "cuda")
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested by the experiment configuration but is unavailable.")
    dev = torch.device(requested_device)
    train_loader, val_loader, test_loader = get_mnist_loaders(
        data_dir=config.get("data_dir", "data"),
        batch_size=config["batch_size"], seed=config["seed"],
        num_workers=config.get("num_workers", 0)
    )
    model = build_model(config)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    started = time.perf_counter()
    history = fit(
        model, train_loader, val_loader, config["epochs"],
        config["learning_rate"], dev,
        config.get("checkpoint_path", f"results/checkpoints/{config['model']}.pt"),
        weight_decay=config.get("weight_decay", 0.0),
        optimizer_name=config.get("optimizer", "adam"),
        max_train_batches=max_train_batches,
        max_val_batches=max_val_batches,
    )
    train_time = time.perf_counter() - started
    checkpoint_path = config.get("checkpoint_path", f"results/checkpoints/{config['model']}.pt")
    checkpoint = torch.load(checkpoint_path, map_location=dev, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    criterion = torch.nn.CrossEntropyLoss()
    if max_test_batches:
        raise ValueError("Smoke runs do not produce partial-test research metrics.")
    test_stats = evaluate(model, test_loader, criterion, dev)
    matrix = get_confusion_matrix(model, test_loader, dev)
    test_metrics = classification_metrics(model, test_loader, dev)
    result = {
        "model": config["model"], "device": str(dev),
        "parameters": count_parameters(model), "training_seconds": train_time,
        "model_size_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "gpu_peak_memory_bytes": (
            torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None
        ),
        "inference_seconds_per_sample": inference_time(model, test_loader, dev),
        "test_loss": test_stats["loss"], **test_metrics,
        "test_accuracy": test_metrics["accuracy"],
        "history": history, "confusion_matrix": matrix.tolist(),
    }
    save_json(result, f"results/metrics/{config['model']}.json")
    plot_confusion(matrix, config["model"], f"results/plots/{config['model']}_confusion.png")
    correct, incorrect = prediction_examples(model, test_loader, dev)
    plot_prediction_examples(
        correct, f"{config['model']} correct predictions",
        f"results/plots/{config['model']}_correct.png"
    )
    plot_prediction_examples(
        incorrect, f"{config['model']} misclassified predictions",
        f"results/plots/{config['model']}_misclassified.png"
    )
    if config["model"] == "resnet_kan":
        plot_kan_edges(model, "results/kan_functions/learned_edges.png")
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    args = parser.parse_args()
    run(args.config, args.max_train_batches, args.max_val_batches)


def main(default_config):
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    args = parser.parse_args()
    run(default_config, args.max_train_batches, args.max_val_batches)
