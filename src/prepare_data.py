# src/prepare_data.py
import os
import shutil
import argparse
from sklearn.model_selection import train_test_split

def prepare_data(raw_dir, out_dir, test_size=0.2, seed=42):
    train_dir = os.path.join(out_dir, "train")
    test_dir = os.path.join(out_dir, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    classes = sorted(os.listdir(raw_dir))
    for cls in classes:
        cls_path = os.path.join(raw_dir, cls)
        if not os.path.isdir(cls_path):
            continue
        images = os.listdir(cls_path)
        train_imgs, test_imgs = train_test_split(images, test_size=test_size, random_state=seed)
        
        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(test_dir, cls), exist_ok=True)
        
        for img in train_imgs:
            shutil.copy(os.path.join(cls_path, img), os.path.join(train_dir, cls, img))
        for img in test_imgs:
            shutil.copy(os.path.join(cls_path, img), os.path.join(test_dir, cls, img))
        
        print(f"{cls}: {len(train_imgs)} train, {len(test_imgs)} test")

    print("Dataset prepared successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=str, required=True, help="Raw images directory")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for train/test")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_data(args.raw_dir, args.out_dir, args.test_size, args.seed)
