import time
import torch


def accuracy_from_logits(logits, targets):
    return (logits.argmax(1) == targets).sum().item()


def evaluate(model, loader, criterion, device, max_batches=None):
    model.eval()
    total_loss = total_correct = total = 0
    with torch.inference_mode():
        for batch_index, (images, targets) in enumerate(loader, start=1):
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            total_loss += criterion(logits, targets).item() * targets.size(0)
            total_correct += accuracy_from_logits(logits, targets)
            total += targets.size(0)
            if max_batches and batch_index >= max_batches:
                break
    return {"loss": total_loss / total, "accuracy": total_correct / total}


def inference_time(model, loader, device, batches=50, warmup=10):
    model.eval()
    images, _ = next(iter(loader))
    images = images.to(device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(batches):
            model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - start) / (batches * images.size(0))
