"""
Durian Shape Classification Script (EfficientNet-B3)
Downloads shape classification dataset from Roboflow and trains EfficientNet-B3

Usage:
    python durian_shape.py

Requirements:
    pip install roboflow torch torchvision timm
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm
from roboflow import Roboflow
from dotenv import load_dotenv

# ==================== CONFIGURATION ====================

# Load environment variables
load_dotenv(Path(__file__).parent / ".env")
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
ROBOFLOW_WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "towppys-nest")
ROBOFLOW_PROJECT = os.getenv("ROBOFLOW_PROJECT", "durianshape")
ROBOFLOW_VERSION = int(os.getenv("ROBOFLOW_VERSION", "1"))

EPOCHS = 30
BATCH_SIZE = 16
IMAGE_SIZE = 300  # EfficientNet-B3 default input size
LEARNING_RATE = 1e-4

BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "roboflow_shape"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================== DOWNLOAD DATASET ====================

def download_dataset():
    print("📥 Downloading dataset from Roboflow...")
    if not ROBOFLOW_API_KEY:
        raise ValueError("ROBOFLOW_API_KEY not found in environment variables")
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    dataset = project.version(ROBOFLOW_VERSION).download("folder", location=str(DATASET_DIR))
    print(f"✅ Dataset downloaded to {DATASET_DIR}")
    return DATASET_DIR

# ==================== DATA LOADERS ====================

def get_loaders(dataset_path: Path):
    train_dir = dataset_path / "train"
    val_dir   = dataset_path / "valid"

    train_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    train_dataset = ImageFolder(train_dir, transform=train_transforms)
    val_dataset   = ImageFolder(val_dir, transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, train_dataset.classes

# ==================== MODEL ====================

def build_model(num_classes: int):
    model = timm.create_model("efficientnet_b3", pretrained=True)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model.to(DEVICE)

# ==================== TRAINING ====================

def train_model(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    best_model_path = MODELS_DIR / f"durian_shape_best.pth"

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / total

        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

    print(f"✅ Training complete. Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved to {best_model_path}")
    return best_model_path

# ==================== INFERENCE ====================

def test_inference(model, classes, test_images_dir):
    from PIL import Image
    model.eval()
    print("🔍 Testing inference...")
    for img_path in Path(test_images_dir).glob("*.jpg"):
        img = Image.open(img_path)
        transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            outputs = model(img_tensor)
            pred_class = classes[outputs.argmax(dim=1).item()]
            print(f"{img_path.name} -> {pred_class}")

# ==================== MAIN ====================

def main():
    dataset_path = download_dataset()
    train_loader, val_loader, classes = get_loaders(dataset_path)
    model = build_model(len(classes))
    best_model_path = train_model(model, train_loader, val_loader)
    model.load_state_dict(torch.load(best_model_path))
    
    # Optional: test on a folder of images
    test_dir = dataset_path / "valid"  # or any folder with test images
    test_inference(model, classes, test_dir)

if __name__ == "__main__":
    main()
