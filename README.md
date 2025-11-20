# SVM Image Classification — Flowers Dataset

## 1. Project Overview
This project implements a **Support Vector Machine (SVM)** classifier to distinguish between different flower classes using images. The model uses **HOG (Histogram of Oriented Gradients) features** combined with **color histograms**, and an **RBF kernel SVM** for classification.

The pipeline includes:
- Dataset preparation (train/test split)
- Feature extraction (HOG + color histogram)
- SVM training with GridSearchCV
- Evaluation using metrics, confusion matrix, and ROC curve
- Plots for visual inspection

**Business Scenario:**  
The project demonstrates ML techniques for image classification workflows, applicable in scenarios like flower recognition, plant health monitoring, or similar visual diagnostics.

---

## 2. Dataset

We use a subset of the **Flowers dataset**:

- **Classes used:** daisy, rose, sunflower  
- **Images per class:** ~600 training, ~150 testing  
- **Dataset source:** [Kaggle — Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)

### Folder Structure


---

## 3. Environment Setup

Install required packages:

```bash
pip install -r requirements.txt
requirements.txt should include:

numpy
scikit-learn
scikit-image
matplotlib
seaborn
joblib

4. Running the Project

1.Prepare Dataset

python src/prepare_data.py --raw-dir data/raw --out-dir data --test-size 0.2 --seed 42


2.Extract Features

python src/extract_features.py --data-dir data/train --out-file outputs/features/train_features.npz --scaler-file outputs/features/train_scaler.joblib

python src/extract_features.py --data-dir data/test --out-file outputs/features/test_features.npz --scaler-file outputs/features/test_scaler.joblib


3.Train SVM

python src/train_svm.py --train-features outputs/features/train_features.npz --out-model outputs/models/best_svm.joblib


4.Evaluate Model

python src/evaluate.py --model outputs/models/best_svm.joblib --test-features outputs/features/test_features.npz --out-dir outputs/results


Outputs:

Confusion matrix: outputs/results/confusion_matrix.png

ROC curve: outputs/results/roc_curve.png

Metrics displayed in console (accuracy, precision, recall, F1-score)

5. Results
Metric	Value
Accuracy	0.5799
Precision	0.5824
Recall	0.5785
F1 Score	0.5785

Per-class F1 Scores:

Class	F1-score
daisy	0.56
rose	0.61
sunflower	0.57

Plots:

Confusion matrix and ROC curve saved in outputs/results/

6. Notes & Next Steps

Current pipeline uses HOG + color features with RBF SVM.

Accuracy can be improved by:

Using more sophisticated features (CNN embeddings)

Increasing image resolution for HOG

Adding data augmentation

Dataset is small (~1800 images) for three classes; more data improves generalization.

7. Responsible Modeling

Only public images used.

No sensitive data included.

Scalers and transforms applied within training fold to prevent leakage.

Dataset source cited: Flowers Recognition Kaggle Dataset