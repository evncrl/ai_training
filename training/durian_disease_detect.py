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

# ✅ BAGONG FUNCTION: Model Testing Bar Graph (Blue Format)
def plot_model_testing(results):
    """
    Ginagawa ang Precision, Recall, at mAP bar graph base sa image_b78499.png.
    Kulay Blue ang mga bars.
    """
    print("\n📊 Generating Model Testing Bar Graph...")
    
    # Extract metrics mula sa YOLO validation results
    metrics = {
        'Precision': results.results_dict['metrics/precision(B)'],
        'Recall': results.results_dict['metrics/recall(B)'],
        'Average Precision (AP)': results.results_dict['metrics/mAP50(B)']
    }

    names = list(metrics.keys())
    values = list(metrics.values())

    plt.figure(figsize=(10, 7))
    # 'royalblue' para sa professional blue look
    bars = plt.bar(names, values, color='#3498db', width=0.5)

    # Idagdag ang value labels sa taas ng bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                 f'{height:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.title('Model Testing Performance Metrics', fontsize=14, pad=20)
    plt.ylabel('Score (0.0 - 1.0)', fontsize=12)
    plt.ylim(0, 1.15) # Buffer para sa labels sa taas
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    
    # Label sa ilalim (bold format)
    plt.xlabel('Model Testing', fontsize=16, fontweight='bold', labelpad=15)

    test_plot_path = MODELS_DIR / "disease_model_testing.png"
    plt.savefig(test_plot_path)
    print(f"📈 Model Testing plot saved at: {test_plot_path}")
    plt.show()

# ✅ Confusion Matrix Generator
def generate_confusion_matrix(model, yaml_path):
    """Extracts matrix from YOLO validation and plots in 'Blues' format"""
    print("\n📊 Generating custom Confusion Matrix...")
    
    # Run validation sa test set para makuha ang data
    results = model.val(
        data=str(yaml_path.resolve()), 
        split='test', 
        plots=False, 
        conf=0.1, 
        iou=0.5
    )
    
    cm_array = results.confusion_matrix.matrix
    
    if np.sum(cm_array) == 0:
        print("⚠️ Warning: Confusion Matrix is still zero.")
    
    names = list(model.names.values())
    display_labels = names + ['background']
    
    plt.figure(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_array, display_labels=display_labels)
    disp.plot(cmap=plt.cm.Blues, values_format='.2f') 
    
    plt.title('Durian Disease Model Confusion Matrix (Test)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    cm_path = MODELS_DIR / "disease_confusion_matrix.png"
    plt.savefig(cm_path)
    print(f"📉 Disease Confusion Matrix saved at: {cm_path}")
    plt.show()
    
    # ✅ I-return ang results para magamit sa plot_model_testing
    return results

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
            loss = float(row['train/box_loss']) + float(row['train/cls_loss']) + float(row['train/dfl_loss'])
            train_loss.append(loss)
            val_map50.append(float(row['metrics/mAP50(B)']))

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, 'r-o', label='Training Loss')
    plt.title('Disease Training Loss per Epoch')
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.grid(True); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_map50, 'b-o', label='Validation Accuracy (mAP50)')
    plt.title('Disease mAP50 per Epoch')
    plt.xlabel('Epochs'); plt.ylabel('mAP50 (0-1)'); plt.grid(True); plt.legend()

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
    
    # ✅ 1. Accuracy/Loss Plot
    plot_results(run_name)
    
    # ✅ 2. Confusion Matrix (at kukunin ang val object)
    val_results = generate_confusion_matrix(model, yaml_path)
    
    # ✅ 3. Model Testing Bar Graph (BLUE)
    plot_model_testing(val_results)

    # Copy best weights
    best_weights = RUNS_DIR / run_name / "weights" / "best.pt"
    if best_weights.exists():
        final_dest = MODELS_DIR / "durian_disease_v8_best.pt"
        shutil.copy(best_weights, final_dest)
        print(f"⭐ Success! Best Weights saved to: {final_dest}")

def main():
    print(f"🌿 Durian Disease Pipeline Started at: {datetime.now()}")
    
    yaml_files = list(DATASET_DIR.rglob("data.yaml"))
    if yaml_files:
        train_model(yaml_files[0])
    else:
        print(f"❌ Error: Can't find data.yaml in {DATASET_DIR}")

if __name__ == "__main__":
    main()