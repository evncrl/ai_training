"""
Durian Shape Classification (EfficientNet-B3)
Local dataset only (no Roboflow download)
Updated with Training Visualization for Results & Discussion
"""

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from pathlib import Path
import timm
import matplotlib.pyplot as plt  # ✅ Idinagdag para sa graph generation
import json

# ================= CONFIG =================

EPOCHS = 30
BATCH_SIZE = 16
IMAGE_SIZE = 300
LEARNING_RATE = 1e-4

BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "durian_shape"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🖥 Using device:", DEVICE)

# ================= DATA LOADERS =================

def get_loaders():
    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "valid"
    test_dir = DATASET_DIR / "test"

    transform_train = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    transform_val = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = ImageFolder(train_dir, transform=transform_train)
    val_dataset = ImageFolder(val_dir, transform=transform_val)
    test_dataset = ImageFolder(test_dir, transform=transform_val)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader, train_dataset.classes

# ================= MODEL =================

def build_model(num_classes):
    model = timm.create_model("efficientnet_b3", pretrained=True)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model.to(DEVICE)

# ================= TRAIN =================

def train_model(model, train_loader, val_loader, classes):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    
    # ✅ Dictionary para i-record ang performance bawat epoch
    history = {
        'train_loss': [],
        'val_acc': []
    }

    best_model_path = MODELS_DIR / "durian_shape_best.pth"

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

        # VALIDATION
        model.eval()
        correct, total = 0, 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total

        # ✅ I-store ang metrics bawat epoch
        history['train_loss'].append(train_loss)
        history['val_acc'].append(val_acc)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            print("💾 Best model saved")

    print(f"\n🏆 Best validation accuracy: {best_val_acc:.4f}")
    return history  # ✅ I-return ang history para sa plotting

# ✅ BAGONG FUNCTION PARA SA GRAPH GENERATION
def plot_results(history):
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))

    # Plot 1: Training Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'r-o', label='Training Loss')
    plt.title('Shape Training Loss per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # Plot 2: Validation Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['val_acc'], 'b-o', label='Validation Accuracy')
    plt.title('Shape Validation Accuracy per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    
    # ✅ I-save bilang image para sa five-pager niyo
    graph_path = MODELS_DIR / "shape_training_results.png"
    plt.savefig(graph_path)
    print(f"\n📊 Performance Graph saved at: {graph_path}")
    plt.show()

# ================= TEST =================

def test_inference(model, classes, test_loader):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    print(f"🧪 Test Accuracy: {correct / total:.4f}")

# ================= MAIN =================

def main():
    train_loader, val_loader, test_loader, classes = get_loaders()
    print("📂 Classes:", classes)

    model = build_model(len(classes))
    
    # ✅ Kunin ang history habang nag-te-train
    history = train_model(model, train_loader, val_loader, classes)
    
    # ✅ I-generate ang visual reports
    plot_results(history)

    # Load best model and test
    model.load_state_dict(torch.load(MODELS_DIR / "durian_shape_best.pth"))
    test_inference(model, classes, test_loader)

if __name__ == "__main__":
    main()