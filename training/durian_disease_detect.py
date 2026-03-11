import os
import csv
import yaml
import shutil
import numpy as np
from pathlib import Path
from ultralytics import YOLO, settings
from datetime import datetime
import matplotlib.pyplot as plt
# ✅ Idinagdag para sa Confusion Matrix calculation
from sklearn.metrics import ConfusionMatrixDisplay

# ==================== CONFIGURATION ====================
DATASET_DIR = Path(r"C:\Users\Elaine\Desktop\SYSTEMS\AI-TRAINING\datasets\durian_disease_yolo2")
MODELS_DIR = Path(r"C:\Users\Elaine\Desktop\SYSTEMS\AI-TRAINING\models")
RUNS_DIR = Path(r"C:\Users\Elaine\Desktop\SYSTEMS\AI-TRAINING\training_scripts\runs")

# Training Settings
EPOCHS = 50
PATIENCE = 20
IMAGE_SIZE = 640
BATCH_SIZE = 16  
# =======================================================

def fix_yaml_paths(yaml_path):
    """Sinisiguro na absolute paths ang gamit sa data.yaml para hindi mag-error si YOLO"""
    if yaml_path and yaml_path.exists():
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        if 'path' in config: del config['path']
        
        config['train'] = str((DATASET_DIR / "train" / "images").absolute()).replace("\\", "/")
        config['val'] = str((DATASET_DIR / "valid" / "images").absolute()).replace("\\", "/")
        config['test'] = str((DATASET_DIR / "test" / "images").absolute()).replace("\\", "/")
        
        with open(yaml_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        print("🔧 data.yaml paths updated to absolute mapping.")

# ✅ BAGONG FUNCTION: Confusion Matrix Generator (Strict Format Sync)
def generate_confusion_matrix(model, yaml_path):
    """Extracts matrix from YOLO validation and plots in 'Blues' format"""
    print("\n📊 Generating custom Confusion Matrix...")
    
    # ✅ FIX: Idinagdag ang 'conf=0.1' para lumabas ang detections kahit mababa ang accuracy
    results = model.val(
        data=str(yaml_path.resolve()), 
        split='test', 
        plots=False, 
        conf=0.1, 
        iou=0.5
    )
    
    # YOLO confusion matrix includes 'background' class as the last index
    cm_array = results.confusion_matrix.matrix
    
    if np.sum(cm_array) == 0:
        print("⚠️ Warning: Confusion Matrix is still zero. Check if your /test folder has images and labels.")
    
    names = list(model.names.values())
    display_labels = names + ['background']
    
    plt.figure(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_array, display_labels=display_labels)
    
    # Format sync with durian_color.py (Blues colormap)
    disp.plot(cmap=plt.cm.Blues, values_format='.2f') 
    
    plt.title('Durian Disease Model Confusion Matrix (Test)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    cm_path = MODELS_DIR / "disease_confusion_matrix.png"
    plt.savefig(cm_path)
    print(f"📉 Disease Confusion Matrix saved at: {cm_path}")
    plt.show()

def plot_results(run_name):
    """Binabasa ang YOLO results.csv at ginagawa ang 1x2 graph format"""
    csv_path = RUNS_DIR / run_name / "results.csv"
    if not csv_path.exists():
        print(f"⚠️ Warning: results.csv not found at {csv_path}")
        return

    epochs, train_loss, val_map50 = [], [], []

    with open(csv_path, mode='r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items()}
            epochs.append(int(row['epoch']))
            # Combined Loss including DFL (Distribution Focal Loss)
            loss = float(row['train/box_loss']) + float(row['train/cls_loss']) + float(row['train/dfl_loss'])
            train_loss.append(loss)
            val_map50.append(float(row['metrics/mAP50(B)']))

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, 'r-o', label='Training Loss')
    plt.title('Disease Training Loss per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_map50, 'b-o', label='Validation Accuracy (mAP50)')
    plt.title('Disease mAP50 per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('mAP50 (0-1)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    graph_path = MODELS_DIR / "disease_training_results.png"
    plt.savefig(graph_path)
    print(f"\n📊 Performance Graph saved at: {graph_path}")
    plt.show()

def train_model(yaml_path):
    print("\n" + "="*50 + "\n🚀 STARTING DISEASE TRAINING (YOLOv8)\n" + "="*50)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    fix_yaml_paths(yaml_path)
    settings.reset() 

    # Load base model
    model = YOLO("yolov8n.pt") 
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"durian_disease_final_{timestamp}"

    # Train logic
    model.train(
        data=str(yaml_path.resolve()).replace("\\", "/"), 
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        project=str(RUNS_DIR),
        name=run_name,
        device=0,       
        exist_ok=True,
        plots=True       
    )
    
    # ✅ 1. Custom Accuracy/Loss Plot
    plot_results(run_name)
    
    # ✅ 2. Custom Confusion Matrix (Sync with others)
    generate_confusion_matrix(model, yaml_path)

    # Copy best weights
    best_weights = RUNS_DIR / run_name / "weights" / "best.pt"
    if best_weights.exists():
        final_dest = MODELS_DIR / "durian_disease_v8_best.pt"
        shutil.copy(best_weights, final_dest)
        print(f"⭐ Success! Best Weights saved to: {final_dest}")

def main():
    print(f"🌿 Durian Disease Pipeline Started at: {datetime.now()}")
    
    # Hanapin ang YAML file sa datasets folder
    yaml_files = list(DATASET_DIR.rglob("data.yaml"))
    if yaml_files:
        train_model(yaml_files[0])
    else:
        print(f"❌ Error: Can't find data.yaml in {DATASET_DIR}")

if __name__ == "__main__":
    main()