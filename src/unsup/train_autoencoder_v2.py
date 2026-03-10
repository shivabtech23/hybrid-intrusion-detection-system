import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ====== PATHS ======
PROCESSED_DIR = Path(r"E:\FDL\data\processed")
RESULTS_DIR = Path(r"E:\FDL\results")

# ====== HYPERPARAMS ======
BATCH_SIZE = 4096
LR = 1e-3
MAX_EPOCHS = 30
PATIENCE = 5
RANDOM_STATE = 42

# threshold grid will be defined over val reconstruction errors later
N_THRESH_STEPS = 50  # how many candidate thresholds to scan


class NumpyDataset(Dataset):
    def __init__(self, X: np.ndarray):
        self.X = X

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx])


class AutoEncoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon


def set_seed(seed: int = 42):
    import random
    import os

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[WARN] CUDA not available, using CPU.")
    return device


def load_data():
    print("=== FDL: train_autoencoder_v2.py ===")
    print(f"[INFO] Loading data from: {PROCESSED_DIR}")

    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    X_val = np.load(PROCESSED_DIR / "X_val.npy")
    X_test = np.load(PROCESSED_DIR / "X_test.npy")

    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    y_val = np.load(PROCESSED_DIR / "y_val.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    print(f"[INFO] X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"[INFO] X_val:   {X_val.shape},   y_val:   {y_val.shape}")
    print(f"[INFO] X_test:  {X_test.shape},  y_test:  {y_test.shape}")

    input_dim = X_train.shape[1]
    print(f"[INFO] input_dim: {input_dim}")

    return X_train, X_val, X_test, y_train, y_val, y_test, input_dim


def standardize_data(X_train, X_val, X_test):
    # For AE, we still standardize using TRAIN benign-only mean/std.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0.0] = 1.0

    X_train_std = (X_train - mean) / std
    X_val_std = (X_val - mean) / std
    X_test_std = (X_test - mean) / std

    print("[INFO] Standardized features using train mean/std.")
    return (
        X_train_std.astype(np.float32),
        X_val_std.astype(np.float32),
        X_test_std.astype(np.float32),
    )


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    n_samples = 0

    for X_batch in loader:
        X_batch = X_batch.to(device)

        optimizer.zero_grad()
        recon = model(X_batch)
        loss = criterion(recon, X_batch)
        loss.backward()
        optimizer.step()

        batch_size = X_batch.size(0)
        running_loss += loss.item() * batch_size
        n_samples += batch_size

    avg_loss = running_loss / n_samples
    return avg_loss


@torch.no_grad()
def compute_recon_errors(model, X: np.ndarray, device, batch_size: int = BATCH_SIZE):
    model.eval()
    dataset = NumpyDataset(X)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_errors = []

    criterion = nn.MSELoss(reduction="none")

    for X_batch in loader:
        X_batch = X_batch.to(device)
        recon = model(X_batch)
        # per-sample MSE
        mse_per_feature = criterion(recon, X_batch)
        mse_per_sample = mse_per_feature.mean(dim=1)  # [batch]
        all_errors.append(mse_per_sample.cpu().numpy())

    all_errors = np.concatenate(all_errors, axis=0)
    return all_errors


def evaluate_with_threshold(errors: np.ndarray, labels: np.ndarray, threshold: float):
    # High error => anomaly/attack => label 1
    y_pred = (errors >= threshold).astype(int)
    labels_int = labels.astype(int)

    acc = accuracy_score(labels_int, y_pred)
    prec = precision_score(labels_int, y_pred, average="macro", zero_division=0)
    rec = recall_score(labels_int, y_pred, average="macro", zero_division=0)
    f1 = f1_score(labels_int, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(labels_int, y_pred)
    report = classification_report(labels_int, y_pred, output_dict=True, zero_division=0)

    return acc, prec, rec, f1, cm, report


def main():
    set_seed(RANDOM_STATE)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, input_dim = load_data()

    # Filter benign-only for training
    benign_mask_train = (y_train == 0)
    X_train_benign = X_train[benign_mask_train]

    print(f"[INFO] Benign-only train samples: {X_train_benign.shape[0]} / {X_train.shape[0]}")

    # Standardize using benign-only train statistics but apply to all sets
    X_train_std, X_val_std, X_test_std = standardize_data(X_train_benign, X_val, X_test)

    device = get_device()

    # Train only on benign train data
    train_dataset = NumpyDataset(X_train_std)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = AutoEncoder(input_dim=input_dim).to(device)
    criterion = nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float("inf")
    best_epoch = -1
    epochs_no_improve = 0

    best_model_path = RESULTS_DIR / "ae_v2.pt"

    print("[INFO] Starting AE training loop...")
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)

        # For early stopping, compute val loss (on ALL val samples)
        with torch.no_grad():
            model.eval()
            val_dataset_tmp = NumpyDataset(X_val_std)
            val_loader_tmp = DataLoader(val_dataset_tmp, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

            running_val_loss = 0.0
            n_val_samples = 0
            for X_batch in val_loader_tmp:
                X_batch = X_batch.to(device)
                recon = model(X_batch)
                loss = criterion(recon, X_batch)
                batch_size = X_batch.size(0)
                running_val_loss += loss.item() * batch_size
                n_val_samples += batch_size

            val_loss = running_val_loss / n_val_samples

        print(f"[EPOCH {epoch:02d}] train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"[INFO] New best AE model saved at epoch {epoch} with val_loss={best_val_loss:.6f}")
        else:
            epochs_no_improve += 1
            print(f"[INFO] No improvement. epochs_no_improve={epochs_no_improve}/{PATIENCE}")

        if epochs_no_improve >= PATIENCE:
            print(f"[INFO] Early stopping triggered at epoch {epoch}. Best epoch was {best_epoch}.")
            break

    print("[INFO] AE training finished.")
    print(f"[INFO] Best val_loss={best_val_loss:.6f} at epoch={best_epoch}")

    # ===== Load best model and compute reconstruction errors =====
    best_model = AutoEncoder(input_dim=input_dim).to(device)
    best_model.load_state_dict(torch.load(best_model_path, map_location=device))

    print("[INFO] Computing reconstruction errors on val and test...")
    val_errors = compute_recon_errors(best_model, X_val_std, device)
    test_errors = compute_recon_errors(best_model, X_test_std, device)

    # ===== Threshold tuning on validation errors =====
    # Define candidate thresholds between min and max of val errors
    thr_min, thr_max = float(val_errors.min()), float(val_errors.max())
    thresholds = np.linspace(thr_min, thr_max, N_THRESH_STEPS)

    best_val_f1 = -1.0
    best_threshold = None
    best_val_metrics = None
    best_val_cm = None
    best_val_report = None

    print("[INFO] Tuning threshold on validation set...")
    for t in thresholds:
        acc, prec, rec, f1, cm, report = evaluate_with_threshold(val_errors, y_val, threshold=t)
        if f1 > best_val_f1:
            best_val_f1 = f1
            best_threshold = float(t)
            best_val_metrics = (acc, prec, rec, f1)
            best_val_cm = cm
            best_val_report = report

    print(
        f"[INFO] Best val F1={best_val_f1:.4f} at threshold={best_threshold:.6f} "
        f"(acc={best_val_metrics[0]:.4f}, prec={best_val_metrics[1]:.4f}, "
        f"rec={best_val_metrics[2]:.4f})"
    )

    # ===== Evaluate on test using best_threshold =====
    test_acc, test_prec, test_rec, test_f1, test_cm, test_report = evaluate_with_threshold(
        test_errors, y_test, threshold=best_threshold
    )

    print("[INFO] Test metrics using tuned AE threshold:")
    print(f"    Accuracy:        {test_acc:.4f}")
    print(f"    Precision(macro):{test_prec:.4f}")
    print(f"    Recall(macro):   {test_rec:.4f}")
    print(f"    F1(macro):       {test_f1:.4f}")
    print(f"[INFO] Test confusion matrix:\n{test_cm}")

    # ===== Save scores and metrics =====
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    np.save(RESULTS_DIR / "ae_v2_val_scores.npy", val_errors)
    np.save(RESULTS_DIR / "ae_v2_test_scores.npy", test_errors)

    metrics = {
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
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

    metrics_path = RESULTS_DIR / "ae_v2_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"[INFO] Saved AE metrics JSON to: {metrics_path}")

    cm_path = RESULTS_DIR / "ae_v2_confusion_matrix.npy"
    np.save(cm_path, test_cm)
    print(f"[INFO] Saved AE test confusion matrix to: {cm_path}")

    # Optionally we could also save the val confusion matrix separately
    val_cm_path = RESULTS_DIR / "ae_v2_val_confusion_matrix.npy"
    np.save(val_cm_path, best_val_cm)
    print(f"[INFO] Saved AE val confusion matrix to: {val_cm_path}")

    # Save classification reports
    reports = {
        "val": best_val_report,
        "test": test_report,
    }
    report_path = RESULTS_DIR / "ae_v2_classification_report.json"
    with open(report_path, "w") as f:
        json.dump(reports, f, indent=4)
    print(f"[INFO] Saved AE classification reports JSON to: {report_path}")

    print("=== Done: train_autoencoder_v2.py ===")


if __name__ == "__main__":
    main()
