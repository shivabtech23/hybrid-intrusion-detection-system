import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ====== PATHS ======
PROCESSED_DIR = Path(r"E:\FDL\data\processed")
RESULTS_DIR = Path(r"E:\FDL\results")

BATCH_SIZE = 4096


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

            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[WARN] CUDA not available, using CPU.")
    return device


def standardize_data(X_train, X_val, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0.0] = 1.0

    X_train_std = (X_train - mean) / std
    X_val_std = (X_val - mean) / std
    X_test_std = (X_test - mean) / std

    print("[INFO] Standardized features using train mean/std (same as train_mlp).")
    return (
        X_train_std.astype(np.float32),
        X_val_std.astype(np.float32),
        X_test_std.astype(np.float32),
    )


@torch.no_grad()
def get_probs(model, loader, device):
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


def main():
    print("=== FDL: dump_mlp_scores.py ===")
    print(f"[INFO] PROCESSED_DIR: {PROCESSED_DIR}")
    print(f"[INFO] RESULTS_DIR:   {RESULTS_DIR}")

    # Load arrays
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

    # Standardize like in train_mlp.py
    X_train_std, X_val_std, X_test_std = standardize_data(X_train, X_val, X_test)

    device = get_device()

    val_dataset = NumpyDataset(X_val_std, y_val)
    test_dataset = NumpyDataset(X_test_std, y_test)

    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Load best model
    best_model_path = RESULTS_DIR / "mlp.pt"
    if not best_model_path.exists():
        raise FileNotFoundError(f"Could not find mlp.pt at {best_model_path}. Run train_mlp.py first.")

    model = MLPClassifier(input_dim=input_dim).to(device)
    print(f"[INFO] Loading model weights from: {best_model_path}")
    state_dict = torch.load(best_model_path, map_location=device)
    model.load_state_dict(state_dict)

    # Get probabilities
    print("[INFO] Computing validation probabilities...")
    val_probs, val_labels = get_probs(model, val_loader, device)

    print("[INFO] Computing test probabilities...")
    test_probs, test_labels = get_probs(model, test_loader, device)

    # Save outputs
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    np.save(RESULTS_DIR / "mlp_val_probs.npy", val_probs)
    np.save(RESULTS_DIR / "mlp_test_probs.npy", test_probs)

    np.save(RESULTS_DIR / "val_labels.npy", val_labels.astype(np.int64))
    np.save(RESULTS_DIR / "test_labels.npy", test_labels.astype(np.int64))

    print(f"[INFO] Saved val probs to:   {RESULTS_DIR / 'mlp_val_probs.npy'}")
    print(f"[INFO] Saved test probs to:  {RESULTS_DIR / 'mlp_test_probs.npy'}")
    print(f"[INFO] Saved val labels to:  {RESULTS_DIR / 'val_labels.npy'}")
    print(f"[INFO] Saved test labels to: {RESULTS_DIR / 'test_labels.npy'}")

    print("=== Done: dump_mlp_scores.py ===")


if __name__ == "__main__":
    main()
