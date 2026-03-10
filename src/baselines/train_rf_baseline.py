import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# ====== PATHS ======
PROCESSED_DIR = Path(r"E:\FDL\data\processed")
RESULTS_DIR = Path(r"E:\FDL\results")


# To avoid killing the machine with 4.6M rows in RF
MAX_TRAIN_SAMPLES = 1_000_000  # you can tweak this if your RAM/CPU can handle more
RANDOM_STATE = 42


def load_data():
    print("=== FDL: train_rf_baseline.py ===")
    print(f"[INFO] Loading data from: {PROCESSED_DIR}")

    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    X_val = np.load(PROCESSED_DIR / "X_val.npy")
    X_test = np.load(PROCESSED_DIR / "X_test.npy")

    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    y_val = np.load(PROCESSED_DIR / "y_val.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    print(f"[INFO] X_train shape: {X_train.shape}, y_train: {y_train.shape}")
    print(f"[INFO] X_val   shape: {X_val.shape},   y_val:   {y_val.shape}")
    print(f"[INFO] X_test  shape: {X_test.shape},  y_test:  {y_test.shape}")

    return X_train, X_val, X_test, y_train, y_val, y_test


def maybe_subsample_train(X_train, y_train):
    n_samples = X_train.shape[0]
    if n_samples <= MAX_TRAIN_SAMPLES:
        print(f"[INFO] No subsampling needed. Train samples: {n_samples}")
        return X_train, y_train

    print(f"[INFO] Subsampling train set from {n_samples} to {MAX_TRAIN_SAMPLES} (stratified).")
    X_sub, _, y_sub, _ = train_test_split(
        X_train,
        y_train,
        train_size=MAX_TRAIN_SAMPLES,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )
    print(f"[INFO] Subsampled train shape: {X_sub.shape}, {y_sub.shape}")
    return X_sub, y_sub


def train_random_forest(X_train, y_train):
    print("[INFO] Training RandomForestClassifier baseline...")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",  # helpful for imbalance
    )

    rf.fit(X_train, y_train)
    print("[INFO] RandomForest training complete.")
    return rf


def evaluate_model(model, X, y, split_name: str):
    print(f"[INFO] Evaluating on {split_name} set...")
    y_pred = model.predict(X)

    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, average="macro", zero_division=0)
    rec = recall_score(y, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y, y_pred)
    report_dict = classification_report(y, y_pred, output_dict=True, zero_division=0)

    print(f"[METRICS] {split_name} Accuracy:    {acc:.4f}")
    print(f"[METRICS] {split_name} Precision(macro): {prec:.4f}")
    print(f"[METRICS] {split_name} Recall(macro):    {rec:.4f}")
    print(f"[METRICS] {split_name} F1(macro):        {f1:.4f}")
    print(f"[INFO] {split_name} Confusion matrix:\n{cm}")

    metrics = {
        "accuracy": acc,
        "precision_macro": prec,
        "recall_macro": rec,
        "f1_macro": f1,
    }

    return metrics, cm, report_dict


def save_confusion_matrix_plot(cm, split_name: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Benign (0)", "Attack (1)"],
        yticklabels=["Benign (0)", "Attack (1)"],
        ylabel="True label",
        xlabel="Predicted label",
        title=f"RandomForest Confusion Matrix ({split_name})",
    )

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved confusion matrix plot to: {out_path}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = load_data()

    # Optionally subsample train for RF
    X_train_sub, y_train_sub = maybe_subsample_train(X_train, y_train)

    # Train RF
    rf = train_random_forest(X_train_sub, y_train_sub)

    # Evaluate on val and test
    val_metrics, val_cm, val_report = evaluate_model(rf, X_val, y_val, "val")
    test_metrics, test_cm, test_report = evaluate_model(rf, X_test, y_test, "test")

    # Save metrics to JSON
    metrics_out = {
        "val": val_metrics,
        "test": test_metrics,
    }
    metrics_path = RESULTS_DIR / "rf_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_out, f, indent=4)
    print(f"[INFO] Saved metrics JSON to: {metrics_path}")

    # Save classification reports
    report_out = {
        "val": val_report,
        "test": test_report,
    }
    report_path = RESULTS_DIR / "rf_classification_report.json"
    with open(report_path, "w") as f:
        json.dump(report_out, f, indent=4)
    print(f"[INFO] Saved classification report JSON to: {report_path}")

    # Save confusion matrices
    val_cm_path = RESULTS_DIR / "rf_val_confusion_matrix.npy"
    test_cm_path = RESULTS_DIR / "rf_test_confusion_matrix.npy"
    np.save(val_cm_path, val_cm)
    np.save(test_cm_path, test_cm)
    print(f"[INFO] Saved val confusion matrix to:  {val_cm_path}")
    print(f"[INFO] Saved test confusion matrix to: {test_cm_path}")

    # Save a test confusion matrix plot for viva
    test_cm_plot_path = RESULTS_DIR / "rf_test_confusion_matrix.png"
    save_confusion_matrix_plot(test_cm, "test", test_cm_plot_path)

    print("=== Done: train_rf_baseline.py ===")


if __name__ == "__main__":
    main()
