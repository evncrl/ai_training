import os
import random
import shutil
from pathlib import Path

# Path to the dataset
DATASET_DIR = Path(r"C:\Users\Elaine\Desktop\SYSTEMS\AI-TRAINING\datasets\durian_disease_yolo")

def repair_and_split():
    train_images = DATASET_DIR / "train" / "images"
    train_labels = DATASET_DIR / "train" / "labels"
    
    valid_images = DATASET_DIR / "valid" / "images"
    valid_labels = DATASET_DIR / "valid" / "labels"

    # 1. Make sure may 'train/images' folder ka at may laman ito
    if not train_images.exists():
        print(f"❌ Error: Cannot find {train_images}. Make sure the dataset is properly extracted.")
        return

    # 2. Make 'valid/images' at 'valid/labels' folders
    valid_images.mkdir(parents=True, exist_ok=True)
    valid_labels.mkdir(parents=True, exist_ok=True)

    # 3. Fetch all images from 'train/images' and randomly move 20% to 'valid/images'
    images = [f for f in os.listdir(train_images) if f.endswith(('.jpg', '.png', '.jpeg'))]
    num_to_move = int(len(images) * 0.2)
    files_to_move = random.sample(images, num_to_move)

    print(f"🚚 Moving {num_to_move} images from train to valid...")

    for f in files_to_move:
        shutil.move(str(train_images / f), str(valid_images / f))
        
        label_file = Path(f).with_suffix('.txt')
        if (train_labels / label_file).exists():
            shutil.move(str(train_labels / label_file), str(valid_labels / label_file))

    print("✅ Dataset repaired! Train and valid folders are now properly set up.")

if __name__ == "__main__":
    repair_and_split()