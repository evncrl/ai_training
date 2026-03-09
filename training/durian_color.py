"""
Durian Color Classification (2 Classes)
---------------------------------------

Classes:
- brownish
- greenish

Dataset:
datasets/durian_color/

Run:
    python durian_color.py
"""

import json
from pathlib import Path
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm

# ================= CONFIG =================

EPOCHS = 25
BATCH_SIZE = 32
IMAGE_SIZE = 224
LEARNING_RATE = 1e-4
PATIENCE = 5

BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "durian_color"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("🖥 Using device:", DEVICE)

# ================= DATA =================

def get_loaders():

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = ImageFolder(DATASET_DIR / "train", transform=transform)
    val_dataset   = ImageFolder(DATASET_DIR / "valid", transform=transform)
    test_dataset  = ImageFolder(DATASET_DIR / "test", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader, train_dataset.classes

# ================= MODEL =================

def build_model(num_classes):
    model = timm.create_model("efficientnet_b0", pretrained=True)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model.to(DEVICE)

# ================= TRAIN =================

def train_model(model, train_loader, val_loader, classes):

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    patience_counter = 0

    best_model_path = MODELS_DIR / "durian_color_binary_best.pth"

    for epoch in range(EPOCHS):

        # ----- TRAIN -----
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # ----- VALIDATION -----
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                preds = outputs.argmax(1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        # ----- SAVE BEST -----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            torch.save(model.state_dict(), best_model_path)

            # Save class names
            with open(MODELS_DIR / "durian_color_binary_classes.json", "w") as f:
                json.dump(classes, f)

            print("💾 Best model saved")

        else:
            patience_counter += 1

        # ----- EARLY STOP -----
        if patience_counter >= PATIENCE:
            print("⛔ Early stopping triggered")
            break

    print("\n🏆 Best Validation Accuracy:", round(best_val_acc, 4))

# ================= TEST =================

def test_model(model, test_loader):

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            preds = outputs.argmax(1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    print("🧪 Test Accuracy:", round(correct / total, 4))

# ================= MAIN =================

def main():

    train_loader, val_loader, test_loader, classes = get_loaders()

    print("📂 Classes detected:", classes)
    # Should print: ['brownish', 'greenish']

    model = build_model(len(classes))

    train_model(model, train_loader, val_loader, classes)

    model.load_state_dict(torch.load(MODELS_DIR / "durian_color_binary_best.pth"))
    test_model(model, test_loader)

if __name__ == "__main__":
    main()