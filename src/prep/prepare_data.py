import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ====== PATHS (EXPLICIT) ======
RAW_DATA_DIR = Path(r"C:\Users\Murthy\Desktop\archive")  # where your parquet files live
PROCESSED_DIR = Path(r"E:\FDL\data\processed")           # where .npy outputs will be saved


def find_parquet_files(raw_dir: Path):
    if not raw_dir.exists():
        raise FileNotFoundError(f"RAW_DATA_DIR does not exist: {raw_dir}")

    files = list(raw_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No .parquet files found under {raw_dir}")

    print(f"[INFO] Found {len(files)} parquet files under {raw_dir}")
    for f in files:
        print(f"    - {f}")
    return files


def load_and_concat(files):
    dfs = []
    for f in files:
        print(f"[INFO] Reading {f} ...")
        df = pd.read_parquet(f, engine="pyarrow")
        dfs.append(df)
    df_all = pd.concat(dfs, axis=0, ignore_index=True)
    print(f"[INFO] Concatenated shape: {df_all.shape}")
    return df_all


def detect_label_column(df: pd.DataFrame) -> str:
    # Common label column name in CIC-IDS is "Label"
    # But we’ll detect case-insensitively just in case.
    candidates = [c for c in df.columns if c.lower() == "label"]
    if not candidates:
        raise ValueError(
            f"Could not find a 'Label' column. Available columns: {list(df.columns)[:50]} "
            f"(showing up to 50)"
        )
    if len(candidates) > 1:
        print(f"[WARN] Multiple label-like columns found, using first: {candidates}")
    label_col = candidates[0]
    print(f"[INFO] Using label column: {label_col}")
    return label_col


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    # Replace inf with NaN, then drop NaNs.
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    after = len(df)
    print(f"[INFO] Dropped {before - after} rows due to NaN/inf. Remaining: {after}")
    return df


def encode_labels(df: pd.DataFrame, label_col: str):
    labels_raw = df[label_col].astype(str)
    # 0 = Benign, 1 = Attack
    is_benign = labels_raw.str.lower().str.strip() == "benign"
    y = np.where(is_benign, 0, 1).astype(np.int64)
    print("[INFO] Label distribution (0=Benign, 1=Attack) in full data:")
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"    Label {u}: {c} samples")
    # Drop label col from features
    X = df.drop(columns=[label_col])
    return X, y


def split_data(X: pd.DataFrame, y: np.ndarray, random_state: int = 42):
    # We do a 70/15/15 split via two stratified splits.
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.17647,  # approx 0.15 / 0.85 so final ~70/15/15
        stratify=y_temp,
        random_state=random_state,
    )

    print("[INFO] Final splits:")
    print(f"    Train: X={X_train.shape}, y={y_train.shape}")
    print(f"    Val:   X={X_val.shape},   y={y_val.shape}")
    print(f"    Test:  X={X_test.shape},  y={y_test.shape}")

    def print_split_dist(name, labels):
        u, c = np.unique(labels, return_counts=True)
        print(f"    {name} label distribution:")
        for uu, cc in zip(u, c):
            print(f"        Label {uu}: {cc} samples")

    print_split_dist("Train", y_train)
    print_split_dist("Val", y_val)
    print_split_dist("Test", y_test)

    return X_train, X_val, X_test, y_train, y_val, y_test


def save_numpy_arrays(
    X_train, X_val, X_test, y_train, y_val, y_test, out_dir: Path
):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Convert to float32 for DL
    X_train = X_train.to_numpy(dtype=np.float32)
    X_val = X_val.to_numpy(dtype=np.float32)
    X_test = X_test.to_numpy(dtype=np.float32)

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "X_test.npy", X_test)

    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "y_test.npy", y_test)

    print("[INFO] Saved numpy arrays to:", out_dir)
    print(f"    X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"    X_val:   {X_val.shape},   y_val:   {y_val.shape}")
    print(f"    X_test:  {X_test.shape},  y_test:  {y_test.shape}")


def main():
    print("=== FDL: prepare_data.py ===")
    print(f"[INFO] RAW_DATA_DIR: {RAW_DATA_DIR}")
    print(f"[INFO] PROCESSED_DIR: {PROCESSED_DIR}")

    files = find_parquet_files(RAW_DATA_DIR)
    df_all = load_and_concat(files)
    label_col = detect_label_column(df_all)
    df_all = clean_data(df_all)

    X, y = encode_labels(df_all, label_col)
    print(f"[INFO] Features shape after dropping label: {X.shape}")
    print(f"[INFO] Number of features: {X.shape[1]}")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    save_numpy_arrays(X_train, X_val, X_test, y_train, y_val, y_test, PROCESSED_DIR)

    print("=== Done: prepare_data.py ===")


if __name__ == "__main__":
    main()
