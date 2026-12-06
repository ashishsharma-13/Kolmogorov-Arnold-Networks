from pathlib import Path
import time
import torch
from tqdm import tqdm
from .metrics import accuracy_from_logits, evaluate


def fit(model, train_loader, val_loader, epochs, learning_rate, device,
        checkpoint_path=None, weight_decay=0.0, optimizer_name="adam",
        max_train_batches=None, max_val_batches=None):
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    if optimizer_name.lower() != "adam":
        raise ValueError(f"unsupported optimizer: {optimizer_name}")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    history = {"train_loss": [], "train_accuracy": [],
                "val_loss": [], "val_accuracy": [], "epoch_seconds": []}
    best_val = -1.0
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        total_loss = total_correct = total = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for images, targets in progress:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * targets.size(0)
            total_correct += accuracy_from_logits(logits, targets)
            total += targets.size(0)
            progress.set_postfix(loss=f"{loss.item():.4f}")
            if max_train_batches and progress.n >= max_train_batches:
                break
        train_stats = {"loss": total_loss / total, "accuracy": total_correct / total}
        val_stats = evaluate(model, val_loader, criterion, device, max_val_batches)
        for key, value in (("train_loss", train_stats["loss"]),
                            ("train_accuracy", train_stats["accuracy"]),
                            ("val_loss", val_stats["loss"]),
                            ("val_accuracy", val_stats["accuracy"]),
                            ("epoch_seconds", time.perf_counter() - started)):
            history[key].append(value)
        print(f"epoch={epoch} train_acc={train_stats['accuracy']:.4f} "
              f"val_acc={val_stats['accuracy']:.4f}")
        if checkpoint_path and val_stats["accuracy"] > best_val:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "history": history,
                        "epoch": epoch}, checkpoint_path)
            best_val = val_stats["accuracy"]
    return history
