import yaml
from pathlib import Path
import os
import shutil

# dataset path
DATASET_DIR = Path(r"C:\Users\Elaine\Desktop\SYSTEMS\AI-TRAINING\datasets\durian_disease_yolo")

def fix_dataset():
    print("🔍 Searching for data folders...")
    train_paths = list(DATASET_DIR.rglob("train"))
    
    if not train_paths:
        print("❌ Can't find 'train' folder. Make sure the dataset is properly extracted.")
        return

    # dataset structure check
    actual_parent = train_paths[0].parent
    if actual_parent != DATASET_DIR:
        print(f"🚚 Moving files from {actual_parent.name} to main folder...")
        for item in actual_parent.iterdir():
            dest = DATASET_DIR / item.name
            if not dest.exists():
                shutil.move(str(item), str(DATASET_DIR))
        print("✅ Files moved.")

    yaml_file = DATASET_DIR / "data.yaml"
    if yaml_file.exists():
        with open(yaml_file, 'r') as f:
            data = yaml.safe_load(f)

        # CHANGE PATHS IN data.yaml
        data['path'] = str(DATASET_DIR.resolve())
        data['train'] = "train/images"
        data['val'] = "valid/images"
        
        if (DATASET_DIR / "test").exists():
            data['test'] = "test/images"

        with open(yaml_file, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
        print(f"✅ data.yaml updated with correct paths.")
    else:
        print("❌ data.yaml not found!")

if __name__ == "__main__":
    fix_dataset()