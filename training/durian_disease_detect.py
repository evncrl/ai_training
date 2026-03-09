import os
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime
import shutil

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

def get_yaml_path():
    """Find the data.yaml file in the dataset directory."""
    yaml_files = list(DATASET_DIR.rglob("data.yaml"))
    if not yaml_files:
        print(f"❌ Error: Can't find data.yaml in {DATASET_DIR}")
        print("💡 Make sure the dataset is properly extracted and contains a 'data.yaml' file.")
        return None
    return yaml_files[0]

def train_model(yaml_path):
    print("\n" + "="*50 + "\n🚀 STARTING TRAINING ON RTX 2050\n" + "="*50)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    model = YOLO("yolov8n.pt") # Using the nano model for faster training
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"durian_disease_final_{timestamp}"

    model.train(
        data=str(yaml_path.resolve()), 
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
    
    # Copy best weights after training
    best_weights = RUNS_DIR / run_name / "weights" / "best.pt"
    if best_weights.exists():
        final_dest = MODELS_DIR / "durian_disease_v8_best.pt"
        shutil.copy(best_weights, final_dest)
        print(f"⭐ Success! Model saved to: {final_dest}")

def main():
    print(f"🌿 Durian Disease Pipeline (Offline) Started at: {datetime.now()}")
    
    yaml_file = get_yaml_path()
    if yaml_file:
        train_model(yaml_file)
    else:
        print("❌ Training aborted: No dataset config found.")

if __name__ == "__main__":
    main()