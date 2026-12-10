"""Reproducible MNIST datasets and loaders shared by all experiments."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def get_mnist_loaders(
    data_dir="data", batch_size=64, seed=42, num_workers=0, shuffle_seed=None
):
    """Download MNIST as needed and return 54k/6k/10k train/validation/test loaders."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ])
    root = Path(data_dir)
    train_full = datasets.MNIST(root, train=True, download=True, transform=transform)
    test = datasets.MNIST(root, train=False, download=True, transform=transform)
    train, validation = random_split(
        train_full,
        [54_000, 6_000],
        generator=torch.Generator().manual_seed(seed),
    )
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_common = dict(common)
    if shuffle_seed is not None:
        # Keep minibatch order independent of model parameter initialization.
        train_common["generator"] = torch.Generator().manual_seed(shuffle_seed)
    return (
        DataLoader(train, shuffle=True, **train_common),
        DataLoader(validation, shuffle=False, **common),
        DataLoader(test, shuffle=False, **common),
    )
