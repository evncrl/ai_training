"""
Durian Shape Classification (EfficientNet-B3)
Local dataset only (no Roboflow download)
Updated with Train vs Val Accuracy & Loss Visualization
"""

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from pathlib import Path
import timm
import matplotlib.pyplot as plt
import json
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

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
    
    # ✅ Updated History to track all 4 metrics
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

    best_model_path = MODELS_DIR / "durian_shape_best.pth"

    for epoch in range(EPOCHS):
        # --- TRAINING PHASE ---
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            
            # Calculate train accuracy
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = train_correct / train_total

        # --- VALIDATION PHASE ---
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                
                v_loss = criterion(outputs, labels)
                val_running_loss += v_loss.item() * imgs.size(0)
                
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        epoch_val_loss = val_running_loss / len(val_loader.dataset)
        epoch_val_acc = val_correct / val_total
        
        # ✅ Store all metrics in history
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Tr. Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | "
            f"Tr. Acc: {epoch_train_acc:.4f} | Val Acc: {epoch_val_acc:.4f}"
        )

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), best_model_path)
            print("💾 Best model saved")

    print(f"\n🏆 Best validation accuracy: {best_val_acc:.4f}")
    return history

# ================= VISUALIZATION =================

def plot_results(history):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(15, 6))

    # ✅ Plot 1: Training vs Validation Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'r-o', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'orange', linestyle='--', label='Validation Loss')
    plt.title('Training vs Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # ✅ Plot 2: Training vs Validation Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-o', label='Training Accuracy')
    plt.plot(epochs, history['val_acc'], 'cyan', linestyle='--', label='Validation Accuracy')
    plt.title('Training vs Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    graph_path = MODELS_DIR / "shape_training_results_full.png"
    plt.savefig(graph_path)
    print(f"\n📊 Performance Graph (Full) saved at: {graph_path}")
    plt.show()

# ✅ CONFUSION MATRIX
def generate_confusion_matrix(all_labels, all_preds, classes):
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap=plt.cm.Blues, values_format='d')
    
    plt.title('Durian Shape Model Confusion Matrix (Test)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    cm_path = MODELS_DIR / "shape_confusion_matrix.png"
    plt.savefig(cm_path)
    print(f"📉 Shape Confusion Matrix saved at: {cm_path}")
    plt.show()

# ================= TEST =================

def test_inference(model, classes, test_loader):
    model.eval()
    correct, total = 0, 0
    
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1)
            
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print(f"🧪 Test Accuracy: {correct / total:.4f}")
    
    # ✅ Generate the matrix
    generate_confusion_matrix(all_labels, all_preds, classes)

# ================= MAIN =================

def main():
    train_loader, val_loader, test_loader, classes = get_loaders()
    print("📂 Classes detected:", classes)

    model = build_model(len(classes))
    
    # Record history with full metrics
    history = train_model(model, train_loader, val_loader, classes)
    
    # Plot training graphs (Train vs Val)
    plot_results(history)

    # Load best model and test
    best_path = MODELS_DIR / "durian_shape_best.pth"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path))
        test_inference(model, classes, test_loader)
    else:
        print("❌ Error: Best model file not found.")

if __name__ == "__main__":
    main()