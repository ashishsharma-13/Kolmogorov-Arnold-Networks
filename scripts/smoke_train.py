"""Run two optimizer steps for each new ResNet experiment without saving results."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from models import ResNetKAN, ResNetMLP
from src.datasets import get_mnist_loaders


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the ResNet smoke-training check.")
    device = torch.device("cuda:0")
    train_loader, _, _ = get_mnist_loaders(batch_size=32, num_workers=0)
    batches = iter(train_loader)
    criterion = torch.nn.CrossEntropyLoss()
    for model in (ResNetMLP(), ResNetKAN()):
        model.to(device).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(2):
            images, targets = next(batches)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        torch.cuda.synchronize()
        print(f"{type(model).__name__} two-step training: PASS; losses={losses}")


if __name__ == "__main__":
    main()
