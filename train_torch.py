"""
train_torch.py — CNN Image Classifier using PyTorch
Train the same 3-block CNN architecture on CIFAR-10 using PyTorch.

Usage:
    python train_torch.py
    python train_torch.py --epochs 50 --batch-size 128 --device cuda
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

torch.manual_seed(42)
CLASS_NAMES = ["airplane","automobile","bird","cat","deer",
               "dog","frog","horse","ship","truck"]
os.makedirs("outputs", exist_ok=True)


def get_loaders(batch_size: int):
    """Return train and test DataLoaders with augmentation on train set."""
    train_transform = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomCrop(32, padding=4),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_ds = torchvision.datasets.CIFAR10("data", train=True,  download=True, transform=train_transform)
    test_ds  = torchvision.datasets.CIFAR10("data", train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


class CNNBlock(nn.Module):
    """Conv2D → Conv2D → BatchNorm → MaxPool → Dropout block."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_ch),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
        )

    def forward(self, x):
        return self.block(x)


class CIFAR10CNN(nn.Module):
    """
    3-block CNN for CIFAR-10 classification.

    Input:  (B, 3, 32, 32)
    Output: (B, 10) logits
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            CNNBlock(3,   32, dropout=0.25),   # 32→16
            CNNBlock(32,  64, dropout=0.25),   # 16→8
            CNNBlock(64, 128, dropout=0.40),   # 8→4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512), nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train_epoch(model, loader, criterion, optimizer, device):
    """Run one training epoch and return average loss and accuracy."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    """Run evaluation and return average loss and accuracy."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs     = model(images)
        total_loss += criterion(outputs, labels).item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += images.size(0)
    return total_loss / total, correct / total


def train(model, train_loader, test_loader, epochs: int, device):
    """Full training loop with cosine LR schedule and early stopping."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    best_acc, patience_count, patience = 0.0, 0, 7

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = eval_epoch(model,  test_loader,  criterion, device)
        scheduler.step()

        history["train_acc"].append(tr_acc);  history["val_acc"].append(va_acc)
        history["train_loss"].append(tr_loss); history["val_loss"].append(va_loss)

        print(f"Epoch {epoch:3d}/{epochs} | "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc*100:.1f}% | "
              f"val_loss={va_loss:.4f} val_acc={va_acc*100:.1f}%")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), "outputs/best_model_torch.pth")
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"\nBest val accuracy: {best_acc*100:.2f}%")
    return history


def plot_history(history: dict):
    """Save training/validation accuracy and loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history["train_acc"], label="Train"); ax1.plot(history["val_acc"], label="Val")
    ax1.set_title("Accuracy"); ax1.legend()
    ax2.plot(history["train_loss"], label="Train"); ax2.plot(history["val_loss"], label="Val")
    ax2.set_title("Loss"); ax2.legend()
    plt.tight_layout()
    plt.savefig("outputs/training_curves_torch.png", dpi=150)
    plt.close()
    print("Saved: outputs/training_curves_torch.png")


@torch.no_grad()
def evaluate(model, test_loader, device):
    """Print classification report and save confusion matrix."""
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in test_loader:
        preds = model(images.to(device)).argmax(1).cpu()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("Confusion Matrix — PyTorch"); plt.ylabel("True"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix_torch.png", dpi=150)
    plt.close()
    print("Saved: outputs/confusion_matrix_torch.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device",     default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Using device: {args.device}")
    train_loader, test_loader = get_loaders(args.batch_size)
    model   = CIFAR10CNN().to(args.device)
    history = train(model, train_loader, test_loader, args.epochs, args.device)
    plot_history(history)

    model.load_state_dict(torch.load("outputs/best_model_torch.pth", map_location=args.device))
    evaluate(model, test_loader, args.device)
    print("\nDone. All outputs saved to ./outputs/")
