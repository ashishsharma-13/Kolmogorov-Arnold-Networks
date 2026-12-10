"""Execute and analyse the Phase 5 parameter-matched MLP/KAN experiment."""

import argparse
import csv
import json
import logging
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models import ResNetKAN, ResNetMLP
from src.datasets import get_mnist_loaders
from src.evaluate import classification_metrics, get_confusion_matrix
from src.metrics import evaluate, inference_time
from src.train import fit
from src.utils import count_parameters, save_json, seed_everything


MODEL_LABELS = {"mlp": "ResNet18 + MLP", "kan": "ResNet18 + KAN"}
T_CRITICAL_95_N3 = 4.30265272975


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase5_parameter_matched.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", help="Override configured seeds.")
    parser.add_argument("--models", choices=("mlp", "kan"), nargs="+", default=("mlp", "kan"))
    parser.add_argument("--smoke", action="store_true", help="Use one train and validation batch only.")
    parser.add_argument(
        "--analyse-existing", action="store_true",
        help="Regenerate aggregate files, plots, and report from saved per-run metrics.",
    )
    return parser.parse_args()


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    required = ("seeds", "batch_size", "epochs", "learning_rate", "weight_decay", "models")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"missing required configuration keys: {missing}")
    if config["models"]["mlp"]["hidden_dim"] < 1:
        raise ValueError("MLP hidden_dim must be positive")
    kan = config["models"]["kan"]
    if kan["hidden_dim"] < 1 or kan["grid_size"] < 2 or kan["spline_order"] < 1:
        raise ValueError("invalid KAN hidden_dim, grid_size, or spline_order")
    return config


def build_model(name, config):
    if name == "mlp":
        values = config["models"]["mlp"]
        return ResNetMLP(values["hidden_dim"], values["dropout"])
    values = config["models"]["kan"]
    return ResNetKAN(values["hidden_dim"], values["grid_size"], values["spline_order"])


def parameter_counts(model):
    backbone = count_parameters(model.backbone)
    head = count_parameters(model.classifier)
    return {"backbone": backbone, "head": head, "total": backbone + head}


def state_signature(module):
    """Stable checksum used only to verify equivalent backbone initialization."""
    import hashlib

    digest = hashlib.sha256()
    for tensor in module.state_dict().values():
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def setup_logger(path):
    logger = logging.getLogger("phase5")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    return logger


def run_one(name, seed, config, output_dir, smoke=False):
    device_name = config.get("device", "cuda")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Phase 5 requires CUDA as configured, but CUDA is unavailable.")
    device = torch.device(device_name)
    run_id = f"{name}_seed{seed}"
    metrics_path = output_dir / "metrics" / f"{run_id}.json"
    checkpoint_path = output_dir / "checkpoints" / f"{run_id}.pt"
    logger = setup_logger(output_dir / "logs" / f"{run_id}.log")

    # Reset before every construction: both model types receive an identical
    # randomly initialized shared ResNet18 backbone for a corresponding seed.
    seed_everything(seed)
    model = build_model(name, config)
    counts = parameter_counts(model)
    backbone_signature = state_signature(model.backbone)
    train_loader, val_loader, test_loader = get_mnist_loaders(
        data_dir=config["data_dir"], batch_size=config["batch_size"], seed=seed,
        shuffle_seed=seed, num_workers=config.get("num_workers", 0),
    )
    logger.info("run=%s seed=%s device=%s counts=%s", name, seed, device, counts)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    history = fit(
        model, train_loader, val_loader, config["epochs"], config["learning_rate"],
        device, checkpoint_path, weight_decay=config["weight_decay"],
        optimizer_name=config["optimizer"], max_train_batches=1 if smoke else None,
        max_val_batches=1 if smoke else None,
    )
    training_seconds = time.perf_counter() - started
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    criterion = torch.nn.CrossEntropyLoss()
    test_stats = evaluate(model, test_loader, criterion, device)
    test_metrics = classification_metrics(model, test_loader, device)
    confusion = get_confusion_matrix(model, test_loader, device)
    benchmark = config["benchmark"]
    latency = inference_time(
        model, test_loader, device, batches=benchmark["timed_batches"],
        warmup=benchmark["warmup_batches"],
    )
    test_errors = int(confusion.sum() - np.trace(confusion))
    result = {
        "phase": "phase5_parameter_matched",
        "model": name,
        "model_label": MODEL_LABELS[name],
        "seed": seed,
        "device": str(device),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": counts,
        "backbone_initialization_sha256": backbone_signature,
        "training_seconds": training_seconds,
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "gpu_peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "inference_seconds_per_image": latency,
        "inference_protocol": {
            "batch_size": config["batch_size"], "warmup_batches": benchmark["warmup_batches"],
            "timed_batches": benchmark["timed_batches"], "inference_mode": True,
            "cuda_synchronized": device.type == "cuda",
        },
        "best_validation_epoch": checkpoint["epoch"],
        "best_validation_loss": history["val_loss"][checkpoint["epoch"] - 1],
        "best_validation_accuracy": history["val_accuracy"][checkpoint["epoch"] - 1],
        "final_training_loss": history["train_loss"][-1],
        "final_training_accuracy": history["train_accuracy"][-1],
        "test_loss": test_stats["loss"], "test_accuracy": test_metrics["accuracy"],
        "macro_precision": test_metrics["macro_precision"], "macro_recall": test_metrics["macro_recall"],
        "macro_f1": test_metrics["macro_f1"], "test_errors": test_errors,
        "history": history, "confusion_matrix": confusion.tolist(),
    }
    save_json(result, metrics_path)
    logger.info("completed test_accuracy=%.6f test_loss=%.6f", result["test_accuracy"], result["test_loss"])
    return result


def statistics(values):
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    ci = T_CRITICAL_95_N3 * std / math.sqrt(len(array)) if len(array) == 3 else None
    return {"mean": mean, "std": std, "ci95_half_width": ci, "n": len(array)}


def aggregate(results, config):
    metrics = (
        "test_loss", "test_accuracy", "macro_precision", "macro_recall", "macro_f1",
        "test_errors", "training_seconds", "inference_seconds_per_image",
        "gpu_peak_memory_bytes", "checkpoint_size_bytes", "final_training_loss",
        "final_training_accuracy", "best_validation_loss", "best_validation_accuracy",
    )
    by_model = {name: sorted([r for r in results if r["model"] == name], key=lambda r: r["seed"])
                for name in ("mlp", "kan")}
    output = {"config": config, "models": {}, "paired_differences_kan_minus_mlp": {}}
    for name, runs in by_model.items():
        output["models"][name] = {
            "parameter_counts": runs[0]["parameters"],
            "metrics": {metric: statistics([run[metric] for run in runs]) for metric in metrics},
        }
    mlp_head = output["models"]["mlp"]["parameter_counts"]["head"]
    kan_head = output["models"]["kan"]["parameter_counts"]["head"]
    mlp_total = output["models"]["mlp"]["parameter_counts"]["total"]
    kan_total = output["models"]["kan"]["parameter_counts"]["total"]
    output["parameter_differences"] = {
        "head_absolute": abs(mlp_head - kan_head),
        "head_percent_of_kan": abs(mlp_head - kan_head) / kan_head * 100,
        "total_absolute": abs(mlp_total - kan_total),
        "total_percent_of_kan": abs(mlp_total - kan_total) / kan_total * 100,
    }
    mlp_by_seed = {r["seed"]: r for r in by_model["mlp"]}
    kan_by_seed = {r["seed"]: r for r in by_model["kan"]}
    common_seeds = sorted(set(mlp_by_seed) & set(kan_by_seed))
    for metric in ("test_accuracy", "test_loss", "macro_f1", "training_seconds", "inference_seconds_per_image"):
        output["paired_differences_kan_minus_mlp"][metric] = statistics(
            [kan_by_seed[s][metric] - mlp_by_seed[s][metric] for s in common_seeds]
        )
    return output, by_model


def plot_bar(by_model, metric, title, ylabel, path, scale=1.0):
    names = ("mlp", "kan")
    means = [np.mean([r[metric] for r in by_model[name]]) * scale for name in names]
    stds = [np.std([r[metric] for r in by_model[name]], ddof=1) * scale for name in names]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar([MODEL_LABELS[n] for n in names], means, yerr=stds, capsize=6,
                  color=("#377eb8", "#e41a1c"), alpha=0.9)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4g}", ha="center", va="bottom")
    ax.set(title=title, ylabel=ylabel)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def generate_plots(by_model, output_dir):
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_bar(by_model, "test_accuracy", "MNIST Test Accuracy", "Accuracy", plot_dir / "test_accuracy.png")
    plot_bar(by_model, "test_loss", "MNIST Test Loss", "Cross-entropy loss", plot_dir / "test_loss.png")
    plot_bar(by_model, "macro_f1", "MNIST Macro F1", "Macro F1-score", plot_dir / "macro_f1.png")
    plot_bar(by_model, "training_seconds", "Training Time", "Seconds for five epochs", plot_dir / "training_time.png")
    plot_bar(by_model, "inference_seconds_per_image", "Inference Latency", "Milliseconds per image", plot_dir / "inference_latency.png", 1000)
    for field, title, filename in (("head", "Classification-Head Parameters", "head_parameters.png"),
                                   ("total", "Total Trainable Parameters", "total_parameters.png")):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        values = [by_model[n][0]["parameters"][field] for n in ("mlp", "kan")]
        ax.bar([MODEL_LABELS[n] for n in ("mlp", "kan")], values, color=("#377eb8", "#e41a1c"))
        ax.set(title=title, ylabel="Trainable parameters")
        ax.ticklabel_format(axis="y", style="plain")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / filename, dpi=220)
        plt.close(fig)
    seeds = sorted(r["seed"] for r in by_model["mlp"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, metric, title, scale in zip(axes.flat,
                                        ("test_accuracy", "test_loss", "macro_f1", "training_seconds"),
                                        ("Test accuracy", "Test loss", "Macro F1", "Training time"),
                                        (1, 1, 1, 1)):
        for name, color in (("mlp", "#377eb8"), ("kan", "#e41a1c")):
            values = [next(r[metric] for r in by_model[name] if r["seed"] == seed) * scale for seed in seeds]
            ax.plot(seeds, values, marker="o", label=MODEL_LABELS[name], color=color)
        ax.set(title=title, xlabel="Random seed")
        ax.grid(alpha=0.25)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "individual_seed_results.png", dpi=220)
    plt.close(fig)


def write_csv(results, path):
    fields = ["model", "seed", "test_loss", "test_accuracy", "macro_precision", "macro_recall", "macro_f1",
              "test_errors", "training_seconds", "inference_seconds_per_image", "gpu_peak_memory_bytes",
              "checkpoint_size_bytes", "final_training_loss", "final_training_accuracy", "best_validation_loss",
              "best_validation_accuracy"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{field: result[field] for field in fields} for result in results])


def fmt(stat, percent=False):
    factor = 100 if percent else 1
    suffix = "%" if percent else ""
    ci = stat["ci95_half_width"]
    ci_text = f"; 95% CI +/- {ci * factor:.4f}{suffix}" if ci is not None else ""
    return f"{stat['mean'] * factor:.4f}{suffix} +/- {stat['std'] * factor:.4f}{suffix}{ci_text}"


def fmt_ms(stat):
    scaled = dict(stat)
    scaled["mean"] *= 1000
    scaled["std"] *= 1000
    if scaled["ci95_half_width"] is not None:
        scaled["ci95_half_width"] *= 1000
    return fmt(scaled)


def write_report(aggregate_data, by_model, output_dir):
    counts = aggregate_data["models"]
    diff = aggregate_data["parameter_differences"]
    mlp = counts["mlp"]["metrics"]
    kan = counts["kan"]["metrics"]
    seeds = ", ".join(map(str, sorted(r["seed"] for r in by_model["mlp"])))
    rows = "\n".join(
        f"| {r['seed']} | {r['test_accuracy']:.4%} | {r['test_loss']:.6f} | {r['macro_f1']:.4f} | {r['training_seconds']:.2f} | {r['inference_seconds_per_image'] * 1000:.4f} |"
        for r in by_model["mlp"]
    )
    kan_rows = "\n".join(
        f"| {r['seed']} | {r['test_accuracy']:.4%} | {r['test_loss']:.6f} | {r['macro_f1']:.4f} | {r['training_seconds']:.2f} | {r['inference_seconds_per_image'] * 1000:.4f} |"
        for r in by_model["kan"]
    )
    report = f"""# Parameter-Matched Comparison of CNN-Based MLP and KAN Classification Heads

## Abstract
This Phase 5 experiment compares MLP and KAN classification heads on a common MNIST-adapted ResNet18 feature extractor after matching head parameter counts as closely as the architectures permit. Three end-to-end runs were conducted for each model using seeds {seeds}. The MLP head used a hidden width of 144 ({counts['mlp']['parameter_counts']['head']:,} parameters), compared with {counts['kan']['parameter_counts']['head']:,} for the unchanged KAN head. Measured test accuracy was {fmt(mlp['test_accuracy'], True)} for MLP and {fmt(kan['test_accuracy'], True)} for KAN. Results are observational over three seeds and do not establish statistical significance.

## Research Motivation
The original 256-wide MLP head had 133,898 parameters while the KAN head had 75,194. That unequal budget confounded head architecture with capacity. This phase controls the head parameter budget while retaining the same ResNet18 backbone, KAN configuration, data protocol, and optimizer settings.

## Experimental Objectives
The experiment tests whether a KAN classification module offers a measurable accuracy, generalisation, or efficiency difference relative to a conventional MLP when their classification-head parameter budgets are nearly equal.

## Methodology
- **Shared backbone:** from-scratch torchvision ResNet18 with a 1-channel 3x3 stride-1 input convolution, no initial max-pool, and a 512-dimensional output.
- **MLP:** `Linear(512, 144) -> ReLU -> Dropout(0.2) -> Linear(144, 10)`.
- **KAN:** `KANLinear(512, 16) -> KANLinear(16, 10)`, grid size 5, spline order 3, and SiLU base activation. Every KAN edge contains a base weight and eight B-spline coefficients; the implementation has no spline scaling parameter.
- **Parameter matching:** widths were counted programmatically. The closest positive integer MLP width is 144. The head difference is {diff['head_absolute']:,} parameters ({diff['head_percent_of_kan']:.3f}% of KAN head parameters).
- **Data:** MNIST, normalised with mean 0.1307 and standard deviation 0.3081. Each seed uses a deterministic 54,000/6,000 train/validation split and the untouched 10,000-example official test set.
- **Training:** Adam, learning rate 0.001, weight decay 0.0001, batch size 64, five epochs, cross-entropy loss, seeds {seeds}. Minibatch-order generators are seeded independently from model initialisation. Both models are trained end-to-end. Corresponding runs reset the global seed before model construction, and backbone initialization checksums were recorded.
- **Evaluation:** best-validation checkpoint is tested once per run. Macro metrics use all ten classes. Timing uses `torch.inference_mode()`, 10 warm-up batches, 50 timed batches, and CUDA synchronization before/after timing.

## Parameter Analysis
| Quantity | MLP | KAN | Absolute difference | Percentage difference from KAN |
| --- | ---: | ---: | ---: | ---: |
| Backbone parameters | {counts['mlp']['parameter_counts']['backbone']:,} | {counts['kan']['parameter_counts']['backbone']:,} | 0 | 0.000% |
| Head parameters | {counts['mlp']['parameter_counts']['head']:,} | {counts['kan']['parameter_counts']['head']:,} | {diff['head_absolute']:,} | {diff['head_percent_of_kan']:.3f}% |
| Total parameters | {counts['mlp']['parameter_counts']['total']:,} | {counts['kan']['parameter_counts']['total']:,} | {diff['total_absolute']:,} | {diff['total_percent_of_kan']:.3f}% |

## Experimental Results
Values are mean +/- sample standard deviation; 95% confidence intervals use a t critical value for n=3.

| Metric | MLP | KAN |
| --- | ---: | ---: |
| Test accuracy | {fmt(mlp['test_accuracy'], True)} | {fmt(kan['test_accuracy'], True)} |
| Test loss | {fmt(mlp['test_loss'])} | {fmt(kan['test_loss'])} |
| Macro precision | {fmt(mlp['macro_precision'])} | {fmt(kan['macro_precision'])} |
| Macro recall | {fmt(mlp['macro_recall'])} | {fmt(kan['macro_recall'])} |
| Macro F1 | {fmt(mlp['macro_f1'])} | {fmt(kan['macro_f1'])} |
| Test errors | {fmt(mlp['test_errors'])} | {fmt(kan['test_errors'])} |
| Checkpoint size (bytes) | {fmt(mlp['checkpoint_size_bytes'])} | {fmt(kan['checkpoint_size_bytes'])} |
| Peak GPU memory (bytes) | {fmt(mlp['gpu_peak_memory_bytes'])} | {fmt(kan['gpu_peak_memory_bytes'])} |
| Training time (s) | {fmt(mlp['training_seconds'])} | {fmt(kan['training_seconds'])} |
| Inference latency (ms/image) | {fmt_ms(mlp['inference_seconds_per_image'])} | {fmt_ms(kan['inference_seconds_per_image'])} |

### Results Across Seeds: MLP
| Seed | Test accuracy | Test loss | Macro F1 | Training seconds | Latency ms/image |
| ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

### Results Across Seeds: KAN
| Seed | Test accuracy | Test loss | Macro F1 | Training seconds | Latency ms/image |
| ---: | ---: | ---: | ---: | ---: | ---: |
{kan_rows}

## Visual Analysis
The plots are stored in `../plots/`: `test_accuracy.png`, `test_loss.png`, `macro_f1.png`, `training_time.png`, `inference_latency.png`, `head_parameters.png`, `total_parameters.png`, and `individual_seed_results.png`. Error bars in aggregate plots show sample standard deviation. The seed plot exposes run-to-run variation rather than concealing it in an average.

## Discussion
The observed mean test-accuracy difference (KAN minus MLP) is {aggregate_data['paired_differences_kan_minus_mlp']['test_accuracy']['mean'] * 100:.4f} percentage points. With only three paired seeds, the corresponding 95% interval is wide ({aggregate_data['paired_differences_kan_minus_mlp']['test_accuracy']['ci95_half_width'] * 100:.4f} percentage points half-width), so this experiment does not support a claim of statistical significance. Accuracy, loss, F1, and computational costs should be interpreted as estimates under this specific five-epoch MNIST protocol, not as general properties of KANs.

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
- **Environment:** Python {platform.python_version()}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU `{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}`, device `{by_model['mlp'][0]['device']}`.
- **Dependencies:** `requirements-linux.txt` in the CUDA Docker environment defined by `Dockerfile` and `docker-compose.yml`.
- **Configuration:** `configs/phase5_parameter_matched.yaml`.
- **Command:** `docker compose run --rm cnn-kan python scripts/run_phase5_parameter_matched.py`.
- **Outputs:** per-run JSON files in `../metrics/`, aggregate JSON and CSV in `../metrics/`, checkpoints in `../checkpoints/`, logs in `../logs/`, and plots in `../plots/`.
"""
    (output_dir / "reports" / "phase5_report.md").write_text(report, encoding="utf-8")


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.seeds:
        config["seeds"] = args.seeds
    output_dir = ROOT / config["output_dir"]
    for name in ("metrics", "plots", "checkpoints", "logs", "reports"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    if args.analyse_existing:
        if args.smoke or set(args.models) != {"mlp", "kan"}:
            raise ValueError("--analyse-existing requires both models and cannot be combined with --smoke")
        results = []
        for seed in config["seeds"]:
            for name in args.models:
                path = output_dir / "metrics" / f"{name}_seed{seed}.json"
                if not path.exists():
                    raise FileNotFoundError(f"missing per-run metrics: {path}")
                results.append(json.loads(path.read_text(encoding="utf-8")))
    else:
        results = []
        for seed in config["seeds"]:
            for name in args.models:
                results.append(run_one(name, seed, config, output_dir, args.smoke))
    if set(args.models) != {"mlp", "kan"}:
        return
    aggregate_data, by_model = aggregate(results, config)
    save_json(aggregate_data, output_dir / "metrics" / "comparison.json")
    write_csv(results, output_dir / "metrics" / "summary.csv")
    generate_plots(by_model, output_dir)
    write_report(aggregate_data, by_model, output_dir)


if __name__ == "__main__":
    main()
