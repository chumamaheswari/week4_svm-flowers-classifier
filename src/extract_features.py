# src/extract_features.py
import os
import numpy as np
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
import joblib
import argparse
from skimage.transform import resize

def extract_color_hist(image, bins=(8, 8, 8)):
    """Compute normalized color histogram for RGB image."""
    hist_r, _ = np.histogram(image[:,:,0], bins=bins[0], range=(0,255), density=True)
    hist_g, _ = np.histogram(image[:,:,1], bins=bins[1], range=(0,255), density=True)
    hist_b, _ = np.histogram(image[:,:,2], bins=bins[2], range=(0,255), density=True)
    return np.concatenate([hist_r, hist_g, hist_b])

def extract_features_from_image(image_path, resize_shape=(64,64)):
    image = imread(image_path)
    if image.shape[2] == 4:  # handle alpha channel
        image = image[:,:,:3]
    image_resized = resize(image, resize_shape, anti_aliasing=True, preserve_range=True).astype(np.uint8)
    gray = rgb2gray(image_resized)
    hog_feat = hog(gray, pixels_per_cell=(8,8), cells_per_block=(2,2), block_norm='L2-Hys')
    color_feat = extract_color_hist(image_resized)
    return np.concatenate([hog_feat, color_feat])

def load_images_and_labels(data_dir):
    X, y = [], []
    classes = sorted(os.listdir(data_dir))
    for label_idx, cls in enumerate(classes):
        cls_path = os.path.join(data_dir, cls)
        for fname in os.listdir(cls_path):
            fpath = os.path.join(cls_path, fname)
            X.append(extract_features_from_image(fpath))
            y.append(label_idx)
    return np.array(X), np.array(y), classes

def main(data_dir, out_file, scaler_file):
    print(f"Loading images from {data_dir} ...")
    X, y, classes = load_images_and_labels(data_dir)
    print("Scaling features ...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    np.savez(out_file, X=X_scaled, y=y, classes=classes)
    joblib.dump(scaler, scaler_file)
    print(f"Features saved to {out_file}")
    print(f"Scaler saved to {scaler_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--scaler-file", required=True)
    args = parser.parse_args()
    main(args.data_dir, args.out_file, args.scaler_file)
