# src/train_svm.py
import numpy as np
import joblib
import argparse
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

def main(train_features_file, out_model_file):
    data = np.load(train_features_file)
    X, y = data["X"], data["y"]

    print(f"Training samples: {X.shape}")
    param_grid = {
        'C': [0.1, 1],
        'gamma': ['scale', 0.01]
    }

    clf = GridSearchCV(SVC(kernel='rbf', probability=True), param_grid, cv=3, n_jobs=-1)
    clf.fit(X, y)

    print(f"Best score: {clf.best_score_}")
    print(f"Best params: {clf.best_params_}")
    joblib.dump(clf, out_model_file)
    print(f"Model saved to {out_model_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-features", required=True)
    parser.add_argument("--out-model", required=True)
    args = parser.parse_args()
    main(args.train_features, args.out_model)
