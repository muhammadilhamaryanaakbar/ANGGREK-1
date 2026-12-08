# 1_cek_dataset.py
import os
import glob
from PIL import Image
import sys

def validate_dataset(base_dir: str):
    print(f"🔍 Validasi dataset di: {base_dir}\n" + "="*50)
    expected = {"train": 200, "test": 100}
    actual_counts = {}
    corrupt_files = []
    
    for split in ["train", "test"]:
        split_path = os.path.join(base_dir, split)
        if not os.path.isdir(split_path):
            print(f"❌ Folder tidak ditemukan: {split_path}")
            return False
            
        images = []
        for root, _, files in os.walk(split_path):
            images.extend([os.path.join(root, f) for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))])
            
        valid = 0
        for img_path in images:
            try:
                img = Image.open(img_path)
                img.verify()  # Cek corruption
                valid += 1
            except Exception as e:
                corrupt_files.append((img_path, str(e)))
                
        actual_counts[split] = valid
        status = "✅" if valid == expected[split] else "⚠️"
        print(f"{status} {split.upper():<6} : {valid}/{expected[split]} gambar valid")
        
    if corrupt_files:
        print(f"\n❌ Ditemukan {len(corrupt_files)} file rusak:")
        for f, err in corrupt_files:
            print(f"  - {f} : {err}")
            
    all_valid = all(actual_counts[s] == expected[s] for s in expected)
    print("\n" + "="*50)
    print("✅ Dataset VALID" if all_valid else "⚠️ Dataset TIDAK SESUAI")
    return all_valid

if __name__ == "__main__":
    if not validate_dataset("./dataset"):
        sys.exit(1)