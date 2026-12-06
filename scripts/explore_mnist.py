"""Download MNIST, print shapes, and save one example from each class."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets import get_mnist_loaders


def main():
    train_loader, validation_loader, test_loader = get_mnist_loaders()
    images, labels = next(iter(train_loader))
    print("batch images:", tuple(images.shape), "batch labels:", tuple(labels.shape))
    print("single image:", tuple(images[0].shape), "image dimensions: 28 x 28")
    print("split sizes:", len(train_loader.dataset), len(validation_loader.dataset),
          len(test_loader.dataset))
    print("test label range:", int(test_loader.dataset.targets.min()),
          int(test_loader.dataset.targets.max()))
    chosen = {}
    for batch_images, batch_labels in train_loader:
        for image, label in zip(batch_images, batch_labels):
            chosen.setdefault(int(label), image)
        if len(chosen) == 10:
            break
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for label, ax in enumerate(axes.flat):
        image = chosen[label].squeeze().numpy() * 0.3081 + 0.1307
        ax.imshow(image, cmap="gray")
        ax.set_title(f"class {label}")
        ax.axis("off")
    fig.tight_layout()
    Path("results/plots").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/plots/mnist_samples.png", dpi=160)
    print("saved results/plots/mnist_samples.png")


if __name__ == "__main__":
    main()
