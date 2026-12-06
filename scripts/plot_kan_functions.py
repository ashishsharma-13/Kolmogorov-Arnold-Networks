"""Render learned KAN edge functions from a completed KAN checkpoint."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from models import ResNetKAN
from src.visualize import plot_kan_edges


def main(config_path):
    config = yaml.safe_load(Path(config_path).read_text())
    if config["model"] == "resnet_kan":
        model = ResNetKAN(
            config.get("hidden_dim", 16), config.get("grid_size", 5),
            config.get("spline_order", 3),
        )
    else:
        raise ValueError("a ResNet-KAN experiment configuration is required")
    checkpoint_path = config.get("checkpoint_path", f"results/checkpoints/{config['model']}.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    output = ROOT / "results" / "kan_functions" / f"{config['model']}_learned_edges.png"
    plot_kan_edges(model, output)
    print(f"saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="configs/resnet_kan.yaml")
    main(parser.parse_args().config)
