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
PATIENCE = 5  # epochs without improvement before early stop
RANDOM_STATE = 42
THRESH_GRID = np.linspace(0.1, 0.9, 17)  # candidate thresholds for F1 tuning


# ====== DATASET WRAPPER ======
class NumpyDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),
            torch.from_numpy(np.array(self.y[idx], dtype=np.float32)),
        )


# ====== MODEL ======
class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1),  # logits
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # [batch]


def set_seed(seed: int = 42):
    import random
    import os

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_data():
    print("=== FDL: train_mlp.py ===")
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

    input_dim = X_train.shape[1]
    print(f"[INFO] Number of features (input_dim): {input_dim}")

    return X_train, X_val, X_test, y_train, y_val, y_test, input_dim


def standardize_data(X_train, X_val, X_test):
    # mean/std from TRAIN ONLY
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0.0] = 1.0  # avoid div by zero

    X_train_std = (X_train - mean) / std
    X_val_std = (X_val - mean) / std
    X_test_std = (X_test - mean) / std

    print("[INFO] Standardized features using train mean/std.")
    return X_train_std.astype(np.float32), X_val_std.astype(np.float32), X_test_std.astype(np.float32)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[WARN] CUDA not available, using CPU.")
    return device


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)

    avg_loss = running_loss / len(loader.dataset)
    return avg_loss


@torch.no_grad()
def get_probs_and_labels(model, loader, device):
    model.eval()
    all_probs = []
    all_labels = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        logits = model(X_batch)
        probs = torch.sigmoid(logits)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y_batch.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    return all_probs, all_labels


def evaluate_with_threshold(probs: np.ndarray, labels: np.ndarray, threshold: float):
    y_pred = (probs >= threshold).astype(int)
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
    X_train, X_val, X_test = standardize_data(X_train, X_val, X_test)

    device = get_device()

    train_dataset = NumpyDataset(X_train, y_train)
    val_dataset = NumpyDataset(X_val, y_val)
    test_dataset = NumpyDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = MLPClassifier(input_dim=input_dim).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_f1 = -1.0
    best_threshold = 0.5
    best_epoch = -1
    epochs_no_improve = 0

    best_model_path = RESULTS_DIR / "mlp.pt"

    print("[INFO] Starting training loop...")
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)

        # Get validation probabilities
        val_probs, val_labels = get_probs_and_labels(model, val_loader, device)

        # Threshold tuning on validation
        best_epoch_f1 = -1.0
        best_epoch_thresh = None

        for t in THRESH_GRID:
            _, _, _, f1_val, _, _ = evaluate_with_threshold(val_probs, val_labels, threshold=t)
            if f1_val > best_epoch_f1:
                best_epoch_f1 = f1_val
                best_epoch_thresh = t

        print(
            f"[EPOCH {epoch:02d}] train_loss={train_loss:.4f} | "
            f"best_val_f1_this_epoch={best_epoch_f1:.4f} @ threshold={best_epoch_thresh:.3f}"
        )

        # Early stopping check: track global best val F1
        if best_epoch_f1 > best_val_f1:
            best_val_f1 = best_epoch_f1
            best_threshold = float(best_epoch_thresh)
            best_epoch = epoch
            epochs_no_improve = 0

            # Save best model weights
            torch.save(model.state_dict(), best_model_path)
            print(f"[INFO] New best model saved at epoch {epoch} with val F1={best_val_f1:.4f}, threshold={best_threshold:.3f}")
        else:
            epochs_no_improve += 1
            print(f"[INFO] No improvement. epochs_no_improve={epochs_no_improve}/{PATIENCE}")

        if epochs_no_improve >= PATIENCE:
            print(f"[INFO] Early stopping triggered at epoch {epoch}. Best epoch was {best_epoch}.")
            break

    print("[INFO] Training finished.")
    print(f"[INFO] Best val F1={best_val_f1:.4f} at epoch={best_epoch} with threshold={best_threshold:.3f}")

    # ===== Evaluate best model on val and test =====
    # Reload best model state to be safe
    best_model = MLPClassifier(input_dim=input_dim).to(device)
    best_model.load_state_dict(torch.load(best_model_path, map_location=device))

    # Val evaluation
    val_probs, val_labels = get_probs_and_labels(best_model, val_loader, device)
    val_acc, val_prec, val_rec, val_f1, val_cm, val_report = evaluate_with_threshold(
        val_probs, val_labels, threshold=best_threshold
    )

    # Test evaluation
    test_probs, test_labels = get_probs_and_labels(best_model, test_loader, device)
    test_acc, test_prec, test_rec, test_f1, test_cm, test_report = evaluate_with_threshold(
        test_probs, test_labels, threshold=best_threshold
    )

    metrics = {
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "val": {
            "accuracy": val_acc,
            "precision_macro": val_prec,
            "recall_macro": val_rec,
            "f1_macro": val_f1,
        },
        "test": {
            "accuracy": test_acc,
            "precision_macro": test_prec,
            "recall_macro": test_rec,
            "f1_macro": test_f1,
        },
    }

    metrics_path = RESULTS_DIR / "mlp_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"[INFO] Saved metrics JSON to: {metrics_path}")

    reports = {
        "val": val_report,
        "test": test_report,
    }
    report_path = RESULTS_DIR / "mlp_classification_report.json"
    with open(report_path, "w") as f:
        json.dump(reports, f, indent=4)
    print(f"[INFO] Saved classification report JSON to: {report_path}")

    # Save confusion matrices
    val_cm_path = RESULTS_DIR / "mlp_val_confusion_matrix.npy"
    test_cm_path = RESULTS_DIR / "mlp_test_confusion_matrix.npy"
    np.save(val_cm_path, val_cm)
    np.save(test_cm_path, test_cm)
    print(f"[INFO] Saved val confusion matrix to:  {val_cm_path}")
    print(f"[INFO] Saved test confusion matrix to: {test_cm_path}")

    # Also save test CM with generic name for later convenience
    generic_cm_path = RESULTS_DIR / "mlp_confusion_matrix.npy"
    np.save(generic_cm_path, test_cm)
    print(f"[INFO] Saved test confusion matrix (alias) to: {generic_cm_path}")

    print("=== Done: train_mlp.py ===")


if __name__ == "__main__":
    main()
