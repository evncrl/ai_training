"""
Durian Color Classification (2 Classes)
---------------------------------------
Updated with Training Visualization and Confusion Matrix
"""

import json
from pathlib import Path
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm
import matplotlib.pyplot as plt
import numpy as np
# ✅ Idinagdag para sa Confusion Matrix calculation
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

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

    history = {
        'train_loss': [],
        'val_acc': []
    }

    best_model_path = MODELS_DIR / "durian_color_binary_best.pth"

    for epoch in range(EPOCHS):
        # ----- TRAIN -----
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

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
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                preds = outputs.argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        history['train_loss'].append(train_loss)
        history['val_acc'].append(val_acc)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            with open(MODELS_DIR / "durian_color_binary_classes.json", "w") as f:
                json.dump(classes, f)
            print("💾 Best model saved")
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("⛔ Early stopping triggered")
            break

    print("\n🏆 Best Validation Accuracy:", round(best_val_acc, 4))
    return history

# ================= VISUALIZATION =================

def plot_results(history):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'r-o', label='Training Loss')
    plt.title('Training Loss per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['val_acc'], 'b-o', label='Validation Accuracy')
    plt.title('Validation Accuracy per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    graph_path = MODELS_DIR / "training_results.png"
    plt.savefig(graph_path)
    print(f"\n📊 Performance Graph saved at: {graph_path}")
    plt.show()

def generate_confusion_matrix(all_labels, all_preds, classes):
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    
    plt.title('Durian Color Model Confusion Matrix (Test)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    cm_path = MODELS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path)
    print(f"📉 Confusion Matrix saved at: {cm_path}")
    plt.show()

# ================= TEST =================

def test_model(model, test_loader, classes):
    model.eval()
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(1)
            
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = correct / total
    print(f"🧪 Test Accuracy: {test_acc:.4f}")
    
    generate_confusion_matrix(all_labels, all_preds, classes)

# ================= MAIN =================

def main():
    train_loader, val_loader, test_loader, classes = get_loaders()

    print("📂 Classes detected:", classes)
    model = build_model(len(classes))

    history = train_model(model, train_loader, val_loader, classes)
    
    plot_results(history)

    best_path = MODELS_DIR / "durian_color_binary_best.pth"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path))
        test_model(model, test_loader, classes)
    else:
        print("❌ Error: Best model not found for testing.")

if __name__ == "__main__":
    main()