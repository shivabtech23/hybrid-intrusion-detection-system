import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


RESULTS_DIR = Path(r"E:\FDL\results")

# Small grid for thresholds
MLP_THRESH_GRID = np.linspace(0.3, 0.9, 13)  # 0.30, 0.35, ..., 0.90
AE_THRESH_STEPS = 20  # AE threshold grid over normalized scores


def load_arrays():
    print("=== FDL: fuse_mlp_ae.py ===")
    print(f"[INFO] RESULTS_DIR: {RESULTS_DIR}")

    mlp_val_probs = np.load(RESULTS_DIR / "mlp_val_probs.npy")
    mlp_test_probs = np.load(RESULTS_DIR / "mlp_test_probs.npy")

    ae_val_scores = np.load(RESULTS_DIR / "ae_v2_val_scores.npy")
    ae_test_scores = np.load(RESULTS_DIR / "ae_v2_test_scores.npy")

    val_labels = np.load(RESULTS_DIR / "val_labels.npy")
    test_labels = np.load(RESULTS_DIR / "test_labels.npy")

    print(f"[INFO] mlp_val_probs shape: {mlp_val_probs.shape}")
    print(f"[INFO] mlp_test_probs shape:{mlp_test_probs.shape}")
    print(f"[INFO] ae_val_scores shape:  {ae_val_scores.shape}")
    print(f"[INFO] ae_test_scores shape: {ae_test_scores.shape}")
    print(f"[INFO] val_labels shape:     {val_labels.shape}")
    print(f"[INFO] test_labels shape:    {test_labels.shape}")

    # Sanity checks
    assert mlp_val_probs.shape[0] == ae_val_scores.shape[0] == val_labels.shape[0], "Val shapes mismatch"
    assert mlp_test_probs.shape[0] == ae_test_scores.shape[0] == test_labels.shape[0], "Test shapes mismatch"

    return (
        mlp_val_probs,
        mlp_test_probs,
        ae_val_scores,
        ae_test_scores,
        val_labels,
        test_labels,
    )


def normalize_ae_scores(ae_val_scores: np.ndarray, ae_test_scores: np.ndarray):
    # z-score normalization based on val distribution
    mean = ae_val_scores.mean()
    std = ae_val_scores.std()
    if std == 0:
        std = 1.0

    ae_val_norm = (ae_val_scores - mean) / std
    ae_test_norm = (ae_test_scores - mean) / std

    print("[INFO] Normalized AE scores using val mean/std.")
    print(f"       val mean={mean:.6f}, std={std:.6f}")
    print(f"       val norm range: [{ae_val_norm.min():.3f}, {ae_val_norm.max():.3f}]")
    print(f"       test norm range:[{ae_test_norm.min():.3f}, {ae_test_norm.max():.3f}]")

    return ae_val_norm, ae_test_norm


def evaluate_fusion(
    mlp_probs: np.ndarray,
    ae_scores_norm: np.ndarray,
    labels: np.ndarray,
    t_mlp: float,
    t_ae: float,
):
    # Fusion rule:
    #   predict attack (1) if MLP prob >= t_mlp OR AE normalized score >= t_ae
    preds = ((mlp_probs >= t_mlp) | (ae_scores_norm >= t_ae)).astype(int)
    labels_int = labels.astype(int)

    acc = accuracy_score(labels_int, preds)
    prec = precision_score(labels_int, preds, average="macro", zero_division=0)
    rec = recall_score(labels_int, preds, average="macro", zero_division=0)
    f1 = f1_score(labels_int, preds, average="macro", zero_division=0)
    cm = confusion_matrix(labels_int, preds)
    report = classification_report(labels_int, preds, output_dict=True, zero_division=0)

    return acc, prec, rec, f1, cm, report


def main():
    (
        mlp_val_probs,
        mlp_test_probs,
        ae_val_scores,
        ae_test_scores,
        val_labels,
        test_labels,
    ) = load_arrays()

    # Normalize AE scores
    ae_val_norm, ae_test_norm = normalize_ae_scores(ae_val_scores, ae_test_scores)

    # Build AE threshold grid on normalized scores
    thr_min, thr_max = float(ae_val_norm.min()), float(ae_val_norm.max())
    ae_thresh_grid = np.linspace(thr_min, thr_max, AE_THRESH_STEPS)

    print("[INFO] Tuning fusion thresholds on validation set...")
    best_f1 = -1.0
    best_combo = None
    best_val_metrics = None
    best_val_cm = None
    best_val_report = None

    for t_mlp in MLP_THRESH_GRID:
        for t_ae in ae_thresh_grid:
            acc, prec, rec, f1, cm, report = evaluate_fusion(
                mlp_val_probs, ae_val_norm, val_labels, t_mlp, t_ae
            )
            if f1 > best_f1:
                best_f1 = f1
                best_combo = (float(t_mlp), float(t_ae))
                best_val_metrics = (acc, prec, rec, f1)
                best_val_cm = cm
                best_val_report = report

    print(
        f"[INFO] Best fusion on VAL: F1={best_val_metrics[3]:.4f}, "
        f"acc={best_val_metrics[0]:.4f}, prec={best_val_metrics[1]:.4f}, "
        f"rec={best_val_metrics[2]:.4f}, "
        f"t_mlp={best_combo[0]:.3f}, t_ae={best_combo[1]:.3f}"
    )
    print(f"[INFO] Best val confusion matrix:\n{best_val_cm}")

    # Evaluate on TEST using best combo
    t_mlp_best, t_ae_best = best_combo

    test_acc, test_prec, test_rec, test_f1, test_cm, test_report = evaluate_fusion(
        mlp_test_probs, ae_test_norm, test_labels, t_mlp_best, t_ae_best
    )

    print("[INFO] Fusion metrics on TEST using tuned thresholds:")
    print(f"    Accuracy:        {test_acc:.4f}")
    print(f"    Precision(macro):{test_prec:.4f}")
    print(f"    Recall(macro):   {test_rec:.4f}")
    print(f"    F1(macro):       {test_f1:.4f}")
    print(f"[INFO] Test confusion matrix:\n{test_cm}")

    # Save everything
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "best_thresholds": {
            "t_mlp": t_mlp_best,
            "t_ae_norm": t_ae_best,
        },
        "val": {
            "accuracy": best_val_metrics[0],
            "precision_macro": best_val_metrics[1],
            "recall_macro": best_val_metrics[2],
            "f1_macro": best_val_metrics[3],
        },
        "test": {
            "accuracy": test_acc,
            "precision_macro": test_prec,
            "recall_macro": test_rec,
            "f1_macro": test_f1,
        },
    }

    metrics_path = RESULTS_DIR / "fusion_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"[INFO] Saved fusion metrics to: {metrics_path}")

    reports = {
        "val": best_val_report,
        "test": test_report,
    }
    report_path = RESULTS_DIR / "fusion_report.json"
    with open(report_path, "w") as f:
        json.dump(reports, f, indent=4)
    print(f"[INFO] Saved fusion classification reports to: {report_path}")

    cm_path = RESULTS_DIR / "fusion_confusion_matrix.npy"
    np.save(cm_path, test_cm)
    print(f"[INFO] Saved fusion test confusion matrix to: {cm_path}")

    print("=== Done: fuse_mlp_ae.py ===")


if __name__ == "__main__":
    main()
