"""
Durian Detection Model Training Script
Final Path Fix for Windows & Training Visualization
"""

import os
import sys
import csv
import shutil
import yaml
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def install_dependencies():
    """Install required packages if not available"""
    import subprocess
    packages = ["roboflow", "ultralytics", "torch", "torchvision", "pyyaml", "matplotlib"]
    for package in packages:
        try:
            __import__(package)
        except ImportError:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Ensure dependencies are installed
install_dependencies()

from roboflow import Roboflow
from ultralytics import YOLO, settings
from dotenv import load_dotenv

# Load environment variables
load_dotenv(Path(__file__).parent / ".env")

# ==================== CONFIGURATION ====================

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
ROBOFLOW_WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "towppys-nest")
ROBOFLOW_PROJECT = os.getenv("ROBOFLOW_PROJECT", "duriandetect")
ROBOFLOW_VERSION = int(os.getenv("ROBOFLOW_VERSION", "7"))

MODEL_SIZE = "yolov8n"
EPOCHS = 50
IMAGE_SIZE = 640
BATCH_SIZE = 16
PATIENCE = 20

BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "datasets" / "roboflow_yolov8"
MODELS_DIR = BASE_DIR / "models"
RUNS_DIR = BASE_DIR / "training_scripts" / "runs"

# ===========================================================

def download_dataset():
    """Download dataset and strictly fix pathing for YOLOv8 on Windows"""
    print("\n" + "="*50)
    print("📥 DOWNLOADING DATASET FROM ROBOFLOW")
    print("="*50)
    
    if not ROBOFLOW_API_KEY:
        print("❌ Error: ROBOFLOW_API_KEY missing")
        sys.exit(1)
    
    try:
        rf = Roboflow(api_key=ROBOFLOW_API_KEY)
        project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
        
        dataset = project.version(ROBOFLOW_VERSION).download(
            "yolov8",
            location=str(DATASET_DIR)
        )
        print(f"✅ Dataset downloaded to: {DATASET_DIR}")
        
        # ✅ THE ULTIMATE PATH FIX:
        data_yaml_path = DATASET_DIR / "data.yaml"
        if data_yaml_path.exists():
            with open(data_yaml_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # 1. Gamitin ang forward slashes para sa Windows compatibility ni YOLO
            root_path = str(DATASET_DIR.absolute()).replace("\\", "/")
            config['path'] = root_path
            
            # 2. Check kung nasaan talaga ang images (minsan walang '/images' subfolder)
            def find_img_folder(split):
                img_path = DATASET_DIR / split / "images"
                return f"{split}/images" if img_path.exists() else split

            config['train'] = find_img_folder("train")
            config['val'] = find_img_folder("valid")
            config['test'] = find_img_folder("test")
            
            with open(data_yaml_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
            print(f"🔧 data.yaml strictly mapped to: {root_path}")
            
        return dataset
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

def train_model(dataset_path: Path):
    """Train YOLOv8 model after resetting global settings"""
    print("\n" + "="*50)
    print("🚀 STARTING MODEL TRAINING")
    print("="*50)
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    
    # ✅ RESET ULTRALYTICS SETTINGS: Mawawala ang double-slash error
    settings.reset() 
    
    data_yaml = dataset_path / "data.yaml"
    model = YOLO(f"{MODEL_SIZE}.pt")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"durian_detection_{timestamp}"
    
    # Clean string path using forward slashes
    clean_yaml_path = str(data_yaml.absolute()).replace("\\", "/")
    
    model.train(
        data=clean_yaml_path,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        seed=42,
        deterministic=True,
        plots=True,
        save=True,
    )
    
    return model, run_name

def plot_results(run_name):
    """Plot custom metrics graph (Format same as durian_color.py)"""
    csv_path = RUNS_DIR / run_name / "results.csv"
    if not csv_path.exists():
        print("⚠️ No results.csv found for plotting.")
        return

    epochs, train_loss, val_map50 = [], [], []
    with open(csv_path, mode='r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {k.strip(): v.strip() for k, v in row.items()}
            epochs.append(int(row['epoch']))
            # Combined Loss (Box + Cls)
            loss = float(row['train/box_loss']) + float(row['train/cls_loss'])
            train_loss.append(loss)
            val_map50.append(float(row['metrics/mAP50(B)']))

    plt.figure(figsize=(12, 5))
    # Plot 1: Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, 'r-o', label='Training Loss')
    plt.title('Detection Training Loss per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # Plot 2: mAP50 (Accuracy)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_map50, 'b-o', label='mAP50 Accuracy')
    plt.title('Validation mAP50 per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (mAP50)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    graph_path = MODELS_DIR / f"detection_results_{run_name}.png"
    plt.savefig(graph_path)
    print(f"\n📊 Performance Graph saved at: {graph_path}")
    plt.show()

def validate_model(model, dataset_path: Path):
    print("\n📊 VALIDATING MODEL...")
    clean_yaml = str((dataset_path / "data.yaml").absolute()).replace("\\", "/")
    return model.val(data=clean_yaml)

def export_model(model, run_name: str):
    print("\n📦 EXPORTING MODEL...")
    best_model_src = RUNS_DIR / run_name / "weights" / "best.pt"
    best_model_dst = MODELS_DIR / f"durian_detector_{run_name}.pt"
    if best_model_src.exists():
        shutil.copy(best_model_src, best_model_dst)
        print(f"✅ Best weight saved to: {best_model_dst}")
    return best_model_dst

def test_inference(model, dataset_path: Path):
    print("\n🔍 TESTING INFERENCE...")
    test_dirs = [dataset_path / "test" / "images", dataset_path / "valid" / "images", dataset_path]
    for test_dir in test_dirs:
        if test_dir.exists():
            test_images = list(test_dir.glob("*.jpg"))[:3]
            for img in test_images:
                results = model.predict(str(img), conf=0.25)
                print(f"   📷 {img.name}: {len(results[0].boxes)} detection(s)")
            if test_images: break

def main():
    print("\n" + "="*60)
    print("🍈 DURIAN DETECTION MODEL TRAINING PIPELINE 🍈")
    print("="*60)
    print(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    download_dataset()
    model, run_name = train_model(DATASET_DIR)
    plot_results(run_name)
    validate_model(model, DATASET_DIR)
    export_model(model, run_name)
    test_inference(model, DATASET_DIR)
    
    print("\n" + "="*60)
    print("🎉 TRAINING PIPELINE COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main()