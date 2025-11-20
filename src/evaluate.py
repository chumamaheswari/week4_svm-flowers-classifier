# src/evaluate.py
import numpy as np
import joblib
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import os

def main(model_file, test_features_file, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    model = joblib.load(model_file)
    data = np.load(test_features_file)
    X_test, y_test, classes = data["X"], data["y"], data["classes"]

    y_pred = model.predict(X_test)
    print("\n===== Metrics =====")
    print("Accuracy: {:.4f}".format(accuracy_score(y_test, y_pred)))
    print("Precision: {:.4f}".format(precision_score(y_test, y_pred, average="macro")))
    print("Recall: {:.4f}".format(recall_score(y_test, y_pred, average="macro")))
    print("F1 Score: {:.4f}".format(f1_score(y_test, y_pred, average="macro")))
    print("\n===== Classification Report =====")
    print(classification_report(y_test, y_pred, target_names=classes))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.show()
    print(f"Confusion matrix saved to {os.path.join(out_dir, 'confusion_matrix.png')}")

    # ROC Curve (multiclass)
    y_test_bin = label_binarize(y_test, classes=range(len(classes)))
    y_score = model.predict_proba(X_test)
    plt.figure()
    for i in range(len(classes)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{classes[i]} (AUC={roc_auc:.2f})")
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (multiclass)")
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(out_dir, "roc_curve.png"))
    plt.show()
    print(f"ROC curve saved to {os.path.join(out_dir, 'roc_curve.png')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test-features", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    main(args.model, args.test_features, args.out_dir)
