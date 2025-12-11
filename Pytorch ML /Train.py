import os
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


# ---------- Config ----------
DATA_DIR = Path("data")
MODELS_DIR = Path("models")
BATCH_SIZE = 128
NUM_EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4  # adjust based on your CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRINT_EVERY = 100  # batches


# ---------- Data pipeline ----------
def get_dataloaders(batch_size: int = BATCH_SIZE) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders for CIFAR-10 with proper transforms.
    """
    # CIFAR-10 mean/std (approx) for normalization
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std),
        ]
    )

    train_dataset = datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=train_transform
    )
    val_dataset = datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    return train_loader, val_loader


# ---------- Model ----------
def build_model(num_classes: int = 10) -> nn.Module:
    """
    Create a ResNet18 model adapted for CIFAR-10.
    We'll fine-tune a pretrained ImageNet backbone.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Replace the final fully connected layer to fit CIFAR-10
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


# ---------- Training & evaluation loops ----------
def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion,
    optimizer,
    epoch: int,
) -> float:
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(dataloader):
        inputs = inputs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total += labels.size(0)

        if (batch_idx + 1) % PRINT_EVERY == 0:
            batch_loss = running_loss / total
            batch_acc = running_corrects / total
            print(
                f"Epoch [{epoch}] Batch [{batch_idx+1}/{len(dataloader)}] "
                f"Loss: {batch_loss:.4f} Acc: {batch_acc:.4f}"
            )

    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total

    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    for inputs, labels in dataloader:
        inputs = inputs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total

    return epoch_loss, epoch_acc


def save_checkpoint(model: nn.Module, path: Path):
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, path)
    print(f"✅ Saved best model to {path}")


# ---------- Main training routine ----------
def main():
    print(f"Using device: {DEVICE}")

    train_loader, val_loader = get_dataloaders()

    model = build_model(num_classes=10)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_val_acc = 0.0
    best_model_path = MODELS_DIR / "best_model.pt"

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n----- Epoch {epoch}/{NUM_EPOCHS} -----")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, epoch
        )
        print(
            f"Train: Loss: {train_loss:.4f} Acc: {train_acc:.4f}"
        )

        val_loss, val_acc = evaluate(model, val_loader, criterion)
        print(
            f"Val:   Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, best_model_path)

    print(f"\n🎉 Training complete. Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
