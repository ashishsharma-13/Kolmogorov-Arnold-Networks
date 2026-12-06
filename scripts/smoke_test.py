"""Fail-fast environment, GPU, model-forward, and gradient verification."""
import argparse
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torchvision
from models import ResNetMLP, ResNetKAN
from models.kan_layer import KANLinear


def main(allow_cpu=False):
    print("Python:", platform.python_version())
    print("PyTorch:", torch.__version__)
    print("torchvision:", torchvision.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Torch CUDA build:", torch.version.cuda)
    expected_cuda = not allow_cpu and (
        __import__("os").environ.get("CNN_KAN_EXPECT_CUDA", "1") == "1"
    )
    if expected_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was expected but is unavailable. Refusing to silently run on CPU."
        )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        print(f"GPU memory: {props.total_memory / 1024**3:.2f} GiB")
        x_gpu = torch.randn(1024, 1024, device=dev)
        y_gpu = (x_gpu @ x_gpu.T).mean()
        torch.cuda.synchronize()
        print("CUDA tensor computation: PASS", float(y_gpu))

    x = torch.randn(4, 1, 28, 28, device=dev)
    for model in (ResNetMLP(), ResNetKAN()):
        model.to(dev)
        logits = model(x)
        assert logits.shape == (4, 10), logits.shape
        logits.sum().backward()
        missing = [n for n, p in model.named_parameters()
                   if p.requires_grad and p.grad is None]
        assert not missing, f"missing gradients: {missing}"
        print(type(model).__name__, "forward and gradients: PASS")
    layer = KANLinear(3, 2).to(dev)
    y = layer(torch.randn(5, 3, device=dev))
    assert y.shape == (5, 2)
    y.square().mean().backward()
    assert all(p.grad is not None for p in layer.parameters())
    print("KANLinear standalone gradient test: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Permit CPU smoke tests; GPU mode is the default.")
    main(parser.parse_args().allow_cpu)
