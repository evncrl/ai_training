import os
import csv
import yaml
import shutil
from pathlib import Path
from ultralytics import YOLO, settings
from datetime import datetime
import matplotlib.pyplot as plt # ✅ Para sa custom graph format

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
        
        # Burahin ang conflict 'path' key at gamitin ang direct paths
        if 'path' in config: del config['path']
        
        config['train'] = str((DATASET_DIR / "train" / "images").absolute()).replace("\\", "/")
        config['val'] = str((DATASET_DIR / "valid" / "images").absolute()).replace("\\", "/")
        config['test'] = str((DATASET_DIR / "test" / "images").absolute()).replace("\\", "/")
        
        with open(yaml_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        print("🔧 data.yaml paths updated to absolute mapping.")

# ✅ BAGONG FUNCTION: Gaya ng format sa durian_color.py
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
            # Nililinis ang spaces sa headers ni YOLO
            row = {k.strip(): v.strip() for k, v in row.items()}
            epochs.append(int(row['epoch']))
            # Pinagsama ang Box at Class loss para sa 'Training Loss'
            loss = float(row['train/box_loss']) + float(row['train/cls_loss'])
            train_loss.append(loss)
            # mAP50 ang standard 'Accuracy' para sa detection
            val_map50.append(float(row['metrics/mAP50(B)']))

    # 📊 Graph Construction (Format strictly from durian_color.py)
    plt.figure(figsize=(12, 5))

    # Plot 1: Training Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, 'r-o', label='Training Loss')
    plt.title('Training Loss per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # Plot 2: Validation Accuracy (mAP50)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_map50, 'b-o', label='Validation Accuracy')
    plt.title('Validation Accuracy per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    
    # Save image para sa five-pager niyo
    graph_path = MODELS_DIR / "disease_training_results.png"
    plt.savefig(graph_path)
    print(f"\n📊 Performance Graph saved at: {graph_path}")
    plt.show()

def train_model(yaml_path):
    print("\n" + "="*50 + "\n🚀 STARTING TRAINING ON RTX 2050\n" + "="*50)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Fix paths bago mag-train
    fix_yaml_paths(yaml_path)
    settings.reset() # Iwas sa double-slash error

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
    
    # ✅ Generate the custom graph right after training
    plot_results(run_name)

    # Copy best weights
    best_weights = RUNS_DIR / run_name / "weights" / "best.pt"
    if best_weights.exists():
        final_dest = MODELS_DIR / "durian_disease_v8_best.pt"
        shutil.copy(best_weights, final_dest)
        print(f"⭐ Success! Model saved to: {final_dest}")

def main():
    print(f"🌿 Durian Disease Pipeline Started at: {datetime.now()}")
    
    # Hanapin ang YAML file
    yaml_files = list(DATASET_DIR.rglob("data.yaml"))
    if yaml_files:
        train_model(yaml_files[0])
    else:
        print("❌ Error: Can't find data.yaml")

if __name__ == "__main__":
    main()