import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support
)


def predictions(model, loader, device):
    model.eval()
    all_targets, all_predictions = [], []
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device))
            all_predictions.extend(logits.argmax(1).cpu().numpy())
            all_targets.extend(targets.numpy())
    return np.asarray(all_targets), np.asarray(all_predictions)


def get_confusion_matrix(model, loader, device):
    targets, predicted = predictions(model, loader, device)
    return confusion_matrix(targets, predicted, labels=list(range(10)))


def classification_metrics(model, loader, device):
    targets, predicted = predictions(model, loader, device)
    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predicted, labels=list(range(10)), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(targets, predicted)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
    }


def prediction_examples(model, loader, device, limit=12):
    """Return small correct and incorrect prediction samples for plotting."""
    model.eval()
    correct, incorrect = [], []
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device))
            predicted = logits.argmax(1).cpu()
            for image, target, pred in zip(images, targets, predicted):
                item = (image.squeeze(0).numpy(), int(target), int(pred))
                (correct if item[1] == item[2] else incorrect).append(item)
                if len(correct) >= limit and len(incorrect) >= limit:
                    return correct[:limit], incorrect[:limit]
    return correct[:limit], incorrect[:limit]
