import json
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.visualize import plot_history


def main(names):
    results = {}
    for name in names:
        path = ROOT / "results" / "metrics" / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Run both training scripts first: {path}")
        results[name] = json.loads(path.read_text())
    plot_history(
        {name: result["history"] for name, result in results.items()},
        ROOT / "results" / "plots" / "training_comparison.png",
    )
    summary = {
        name: {
            "test_accuracy": result.get("test_accuracy", result["accuracy"]),
            "parameters": result["parameters"],
            "training_seconds": result["training_seconds"],
            "inference_seconds_per_sample": result["inference_seconds_per_sample"],
        }
        for name, result in results.items()
    }
    (ROOT / "results" / "metrics" / "comparison.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs=2, default=("resnet_mlp", "resnet_kan"),
        metavar=("MODEL_A", "MODEL_B"),
    )
    main(parser.parse_args().models)
