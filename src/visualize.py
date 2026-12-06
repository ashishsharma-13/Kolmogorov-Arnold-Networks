from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_history(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in histories.items():
        axes[0].plot(h["train_loss"], label=f"{name} train")
        axes[0].plot(h["val_loss"], "--", label=f"{name} val")
        axes[1].plot(h["val_accuracy"], label=name)
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(matrix, name, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(matrix, display_labels=np.arange(10)).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"{name} confusion matrix")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_kan_edges(model, path, edges=((0, 0), (1, 0), (2, 1), (3, 1))):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    layer = model.classifier[0]
    for ax, (i, o) in zip(axes.flat, edges):
        x, y = layer.edge_function(i, o)
        ax.plot(x.numpy(), y.numpy())
        ax.set_title(f"KAN layer 1 edge: input {i} -> output {o}")
        ax.grid(alpha=.25)
    fig.suptitle("Selected learned univariate edge functions")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_prediction_examples(examples, title, path):
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for ax, (image, target, predicted) in zip(axes.flat, examples):
        ax.imshow(image, cmap="gray")
        ax.set_title(f"true {target} / pred {predicted}")
        ax.axis("off")
    for ax in axes.flat[len(examples):]:
        ax.axis("off")
    fig.suptitle(title)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
