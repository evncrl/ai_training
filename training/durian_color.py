"""
Durian Color Classification Script (EfficientNet-B0)

- Dataset downloaded from Roboflow
- Augmentations ALREADY applied in Roboflow
- PyTorch uses resize + normalization ONLY
- GPU enabled automatically if available

Classes:
- green
- brown
- yellow

Run:
    python durian_color.py
"""

import os
from pathlib import Path
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm
from roboflow import Roboflow
from dotenv import load_dotenv

# ==================== CONFIG ====================

load_dotenv(Path(__file__).parent / ".env")

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
ROBOFLOW_WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "towppys-nest")
ROBOFLOW_PROJECT = os.getenv("ROBOFLOW_PROJECT", "duriancolor")
ROBOFLOW_VERSION = int(os.getenv("ROBOFLOW_VERSION", "1"))

EPOCHS = 30
BATCH_SIZE = 32              # 🔥 Bigger batch for B0
IMAGE_SIZE = 224             # ✅ EfficientNet-B0 default
LEARNING_RATE = 1e-4

BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "roboflow_color"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("🖥️ Using device:", DEVICE)
if torch.cuda.is_available():
    print("🚀 GPU:", torch.cuda.get_device_name(0))

# ==================== DOWNLOAD DATASET ====================

def download_dataset():
    print("📥 Downloading dataset from Roboflow...")
    if not ROBOFLOW_API_KEY:
        raise ValueError("ROBOFLOW_API_KEY not found")

    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    project.version(ROBOFLOW_VERSION).download(
        "folder",
        location=str(DATASET_DIR)
    )

    print(f"✅ Dataset ready at: {DATASET_DIR}")
    return DATASET_DIR

# ==================== DATA LOADERS ====================

def get_loaders(dataset_path: Path):
    train_dir = dataset_path / "train"
    val_dir   = dataset_path / "valid"

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = ImageFolder(train_dir, transform=transform)
    val_dataset   = ImageFolder(val_dir, transform=transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    return train_loader, val_loader, train_dataset.classes

# ==================== MODEL ====================

def build_model(num_classes: int):
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=True
    )
    model.classifier = nn.Linear(
        model.classifier.in_features,
        num_classes
    )
    return model.to(DEVICE)

# ==================== TRAINING ====================

def train_model(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    best_model_path = MODELS_DIR / "durian_color_b0_best.pth"

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # ---------- Validation ----------
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)

                outputs = model(images)
                preds = outputs.argmax(dim=1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

    print("\n✅ Training finished")
    print(f"🏆 Best Val Accuracy: {best_val_acc:.4f}")
    print(f"💾 Model saved at: {best_model_path}")

# ==================== MAIN ====================

def main():
    dataset_path = download_dataset()
    train_loader, val_loader, classes = get_loaders(dataset_path)

    print("📂 Classes:", classes)

    model = build_model(len(classes))
    train_model(model, train_loader, val_loader)

if __name__ == "__main__":
    main()
