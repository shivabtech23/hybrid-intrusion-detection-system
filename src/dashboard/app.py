import json
from pathlib import Path

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

# ====== PATHS ======
# Resolve data relative to this file so the dashboard runs from any checkout location.
BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


# ====== BASIC HELPERS ======
def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def load_npy(path: Path):
    return np.load(path)


def load_all_metrics():
    metrics = {}

    # Random Forest
    rf_path = RESULTS_DIR / "rf_metrics.json"
    if rf_path.exists():
        rf = load_json(rf_path)
        metrics["RF"] = rf.get("test", rf)
    else:
        metrics["RF"] = None

    # MLP
    mlp_path = RESULTS_DIR / "mlp_metrics.json"
    if mlp_path.exists():
        mlp = load_json(mlp_path)
        metrics["MLP"] = mlp.get("test", mlp)
    else:
        metrics["MLP"] = None

    # AE v2
    ae_path = RESULTS_DIR / "ae_v2_metrics.json"
    if ae_path.exists():
        ae = load_json(ae_path)
        metrics["AE_v2"] = ae.get("test", ae)
    else:
        metrics["AE_v2"] = None

    # Fusion
    fusion_path = RESULTS_DIR / "fusion_metrics.json"
    if fusion_path.exists():
        fusion = load_json(fusion_path)
        metrics["Fusion"] = fusion.get("test", fusion)
    else:
        metrics["Fusion"] = None

    return metrics


def metrics_to_table(metrics_dict):
    rows = []
    for name, m in metrics_dict.items():
        if m is None:
            continue

        acc = m.get("accuracy", None)
        prec = m.get("precision_macro", None)
        rec = m.get("recall_macro", None)
        f1 = m.get("f1_macro", None)

        rows.append(
            {
                "Model": name,
                "Accuracy": acc,
                "Precision (macro)": prec,
                "Recall (macro)": rec,
                "F1 (macro)": f1,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.set_index("Model")
    return df


def plot_confusion_matrix(cm, class_names=("Benign", "Attack"), title="Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=120)
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")

    # Write counts inside cells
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
    return fig


# ====== FUSION & SIMULATION HELPERS ======
def load_fusion_simulation_artifacts():
    """
    Load everything needed to simulate on test samples:
      - mlp_test_probs
      - ae_v2_val_scores (for normalization)
      - ae_v2_test_scores
      - ae_v2_test_scores normalized
      - test_labels
      - fusion thresholds (t_mlp, t_ae_norm)
    """
    mlp_test_probs = load_npy(RESULTS_DIR / "mlp_test_probs.npy")
    ae_val_scores = load_npy(RESULTS_DIR / "ae_v2_val_scores.npy")
    ae_test_scores = load_npy(RESULTS_DIR / "ae_v2_test_scores.npy")
    test_labels = load_npy(RESULTS_DIR / "test_labels.npy")

    fusion_metrics = load_json(RESULTS_DIR / "fusion_metrics.json")
    t_mlp = fusion_metrics["best_thresholds"]["t_mlp"]
    t_ae_norm = fusion_metrics["best_thresholds"]["t_ae_norm"]

    # Normalize AE test scores using val mean/std (same as fuse_mlp_ae.py)
    mean = ae_val_scores.mean()
    std = ae_val_scores.std()
    if std == 0:
        std = 1.0
    ae_test_norm = (ae_test_scores - mean) / std

    return (
        mlp_test_probs,
        ae_val_scores,
        ae_test_scores,
        ae_test_norm,
        test_labels,
        t_mlp,
        t_ae_norm,
        mean,
        std,
    )


def compute_fusion_predictions(
    mlp_probs: np.ndarray,
    ae_scores_norm: np.ndarray,
    t_mlp: float,
    t_ae_norm: float,
):
    # Vectorized fusion predictions
    preds = ((mlp_probs >= t_mlp) | (ae_scores_norm >= t_ae_norm)).astype(int)
    return preds


def pick_index_by_mode(
    mode: str,
    test_labels: np.ndarray,
    fusion_preds: np.ndarray,
):
    n = len(test_labels)
    rng = np.random.default_rng()

    if mode == "Random sample":
        return int(rng.integers(0, n))

    if mode == "Random Benign":
        indices = np.where(test_labels == 0)[0]
    elif mode == "Random Attack":
        indices = np.where(test_labels == 1)[0]
    elif mode == "Random Misclassified by Fusion":
        indices = np.where(test_labels != fusion_preds)[0]
    else:
        return 0

    if len(indices) == 0:
        # Fallback if no such samples
        return int(rng.integers(0, n))

    return int(rng.choice(indices))


# ====== CURVES & PLOTS HELPERS ======
def load_mlp_probs_and_labels():
    mlp_val_probs = load_npy(RESULTS_DIR / "mlp_val_probs.npy")
    mlp_test_probs = load_npy(RESULTS_DIR / "mlp_test_probs.npy")
    val_labels = load_npy(RESULTS_DIR / "val_labels.npy")
    test_labels = load_npy(RESULTS_DIR / "test_labels.npy")
    return mlp_val_probs, mlp_test_probs, val_labels, test_labels


def plot_metric_bars(df_metrics: pd.DataFrame):
    if df_metrics.empty:
        return None

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    models = df_metrics.index.tolist()
    f1_values = df_metrics["F1 (macro)"].values

    ax.bar(models, f1_values)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("F1 (macro)")
    ax.set_title("F1 (macro) Comparison")

    for i, v in enumerate(f1_values):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", va="bottom", rotation=0)

    fig.tight_layout()
    return fig


def plot_roc_curve(probs: np.ndarray, labels: np.ndarray, title: str):
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_pr_curve(probs: np.ndarray, labels: np.ndarray, title: str):
    precision, recall, _ = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    ax.plot(recall, precision, label=f"AP = {ap:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


# ====== STREAMLIT APP ENTRY ======
def main():
    st.set_page_config(
        page_title="FDL IDS Dashboard",
        layout="wide",
    )

    st.title("FDL – Hybrid Deep Learning IDS (Binary Classification)")

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ("Overview", "Confusion Matrices", "Curves & Plots", "Simulation"),
    )

    if page == "Overview":
        show_overview_page()
    elif page == "Confusion Matrices":
        show_confusion_page()
    elif page == "Curves & Plots":
        show_curves_page()
    elif page == "Simulation":
        show_simulation_page()


# ====== PAGE: OVERVIEW ======
def show_overview_page():
    st.header("Model Comparison – Test Metrics")

    metrics = load_all_metrics()
    df = metrics_to_table(metrics)

    if df.empty:
        st.error("No metrics found in results/. Did you run all training scripts?")
        return

    # Top card: show best model by F1 (macro)
    best_model_name = df["F1 (macro)"].idxmax()
    best = df.loc[best_model_name]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.subheader(f"Best model: {best_model_name}")
        st.metric("Accuracy", f"{best['Accuracy']:.4f}")
        st.metric("F1 (macro)", f"{best['F1 (macro)']:.4f}")

    st.markdown("### Detailed metrics table")
    st.dataframe(df.style.format("{:.4f}"))

    st.markdown("### F1 (macro) comparison")
    fig = plot_metric_bars(df)
    if fig is not None:
        st.pyplot(fig)

    st.markdown("---")
    st.markdown(
        """
        **Quick interpretation:**
        - **RF**: Classical baseline using Random Forest.
        - **MLP**: Supervised deep neural network on tabular flow features.
        - **AE_v2**: AutoEncoder used mainly as anomaly score (not great alone as classifier).
        - **Fusion**: Final hybrid decision – attack if MLP is confident **or** AE thinks the flow is highly anomalous.
        """
    )


# ====== PAGE: CONFUSION MATRICES ======
def show_confusion_page():
    st.header("Confusion Matrices (Test Set)")

    model_choice = st.selectbox(
        "Select model:",
        ("RF", "MLP", "AE_v2", "Fusion"),
    )

    cm_map = {
        "RF": RESULTS_DIR / "rf_test_confusion_matrix.npy",
        "MLP": RESULTS_DIR / "mlp_test_confusion_matrix.npy",
        "AE_v2": RESULTS_DIR / "ae_v2_confusion_matrix.npy",
        "Fusion": RESULTS_DIR / "fusion_confusion_matrix.npy",
    }

    cm_path = cm_map[model_choice]
    if not cm_path.exists():
        st.error(f"Confusion matrix not found: {cm_path}")
        return

    cm = load_npy(cm_path)
    fig = plot_confusion_matrix(
        cm,
        class_names=("Benign", "Attack"),
        title=f"{model_choice} – Test Confusion Matrix",
    )
    st.pyplot(fig)

    tn, fp, fn, tp = cm.ravel()
    st.markdown(
        f"""
        **Counts:**
        - True Negatives (Benign → Benign): **{tn}**
        - False Positives (Benign → Attack): **{fp}**
        - False Negatives (Attack → Benign): **{fn}**
        - True Positives (Attack → Attack): **{tp}**
        """
    )

    st.markdown(
        """
        **Reading the matrix:**
        - Top-left should be **large** → most benign traffic is correctly ignored.
        - Bottom-right should be **large** → most attacks are detected.
        - Top-right should be **small** → few false alarms.
        - Bottom-left should be **small** → few missed attacks.
        """
    )


# ====== PAGE: CURVES & PLOTS ======
def show_curves_page():
    st.header("Curves & Plots")

    try:
        mlp_val_probs, mlp_test_probs, val_labels, test_labels = load_mlp_probs_and_labels()
    except Exception as e:
        st.error(
            f"Error loading MLP probabilities: {e}\n\n"
            "Make sure train_mlp.py and dump_mlp_scores.py have been run."
        )
        return

    tab1, tab2 = st.tabs(["ROC Curve (MLP)", "Precision–Recall (MLP)"])

    with tab1:
        st.subheader("ROC Curve – Test Set (MLP)")
        fig_roc = plot_roc_curve(mlp_test_probs, test_labels, "MLP – ROC Curve (Test)")
        st.pyplot(fig_roc)
        st.markdown(
            """
            **ROC interpretation:**
            - Curves closer to the **top-left corner** are better.
            - AUC (Area Under Curve) close to 1.0 means the model is very good at ranking attacks above benign.
            """
        )

    with tab2:
        st.subheader("Precision–Recall Curve – Test Set (MLP)")
        fig_pr = plot_pr_curve(mlp_test_probs, test_labels, "MLP – PR Curve (Test)")
        st.pyplot(fig_pr)
        st.markdown(
            """
            **PR interpretation:**
            - Especially important for imbalanced data.
            - Shows trade-off between how many detected alarms are correct (precision) vs how many real attacks are caught (recall).
            """
        )


# ====== PAGE: SIMULATION ======
def show_simulation_page():
    st.header("Simulation – Single Test Flow (Fusion Decision)")

    try:
        (
            mlp_test_probs,
            ae_val_scores,
            ae_test_scores,
            ae_test_norm,
            test_labels,
            t_mlp,
            t_ae_norm,
            ae_mean,
            ae_std,
        ) = load_fusion_simulation_artifacts()
    except Exception as e:
        st.error(
            f"Error loading simulation artifacts: {e}\n\n"
            "Make sure you have run train_mlp.py, dump_mlp_scores.py, "
            "train_autoencoder_v2.py, and fuse_mlp_ae.py."
        )
        return

    fusion_preds = compute_fusion_predictions(mlp_test_probs, ae_test_norm, t_mlp, t_ae_norm)

    st.markdown(
        f"""
        ### Fusion rule

        A flow is predicted as **Attack (1)** if:
        - MLP attack probability ≥ **{t_mlp:.3f}**, **OR**
        - Normalized AE anomaly score ≥ **{t_ae_norm:.3f}**

        Otherwise it is predicted as **Benign (0)**.
        """
    )

    st.markdown("### Choose sample type")

    col_mode, col_custom = st.columns([2, 1])

    with col_mode:
        mode = st.radio(
            "Sampling mode:",
            ("Random sample", "Random Benign", "Random Attack", "Random Misclassified by Fusion"),
        )

    with col_custom:
        custom_idx = st.number_input(
            "Or specify exact test index:",
            min_value=0,
            max_value=int(len(test_labels) - 1),
            value=0,
            step=1,
        )

    # Decide which index to use
    if st.button("Pick sample"):
        idx = pick_index_by_mode(mode, test_labels, fusion_preds)
    else:
        idx = int(custom_idx)

    if not (0 <= idx < len(test_labels)):
        st.error(f"Invalid index: {idx}")
        return

    # Extract values for this sample
    true_label = int(test_labels[idx])
    p_mlp = float(mlp_test_probs[idx])
    ae_score_raw = float(ae_test_scores[idx])
    ae_score_norm = float(ae_test_norm[idx])

    pred_mlp = int(p_mlp >= t_mlp)
    pred_ae = int(ae_score_norm >= t_ae_norm)
    pred_fusion = int((p_mlp >= t_mlp) or (ae_score_norm >= t_ae_norm))

    label_str = "Attack" if true_label == 1 else "Benign"
    fusion_str = "Attack" if pred_fusion == 1 else "Benign"

    st.markdown(f"### Selected test index: `{idx}`")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Ground Truth vs Fusion")
        st.write(f"**True label:** {true_label} ({label_str})")
        if pred_fusion == true_label:
            st.success(f"Fusion prediction: {pred_fusion} ({fusion_str}) ✅ Correct")
        else:
            st.error(f"Fusion prediction: {pred_fusion} ({fusion_str}) ❌ Incorrect")

        st.write(f"**MLP decision:** {pred_mlp}  (threshold = {t_mlp:.3f})")
        st.write(f"**AE decision:** {pred_ae}  (norm threshold = {t_ae_norm:.3f})")

        if pred_fusion == 1:
            if pred_mlp == 1 and pred_ae == 1:
                st.info("Fusion flagged this as **Attack** because **both MLP and AE** agree it's suspicious.")
            elif pred_mlp == 1:
                st.info("Fusion flagged this as **Attack** mainly because the **MLP probability is high**.")
            elif pred_ae == 1:
                st.info("Fusion flagged this as **Attack** mainly because the **AE anomaly score is high**.")
        else:
            st.info("Fusion treated this flow as **Benign** (both signals below threshold).")

    with col_right:
        st.subheader("Raw scores for this flow")

        st.write(f"- **MLP attack probability:** `{p_mlp:.6f}`")
        st.write(f"- **AE raw reconstruction error:** `{ae_score_raw:.6f}`")
        st.write(f"- **AE normalized score:** `{ae_score_norm:.6f}`")
        st.write(f"- **AE normalization:** mean = `{ae_mean:.6f}`, std = `{ae_std:.6f}`")

        # Tiny visualization: where this sample sits vs AE threshold
        fig, ax = plt.subplots(figsize=(6.5, 2.5), dpi=120)
        ax.axvline(ae_score_norm, label="Sample AE norm score")
        ax.axvline(t_ae_norm, linestyle="--", label="AE threshold")
        ax.set_xlabel("AE normalized score")
        ax.set_title("AE anomaly position vs threshold")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)


if __name__ == "__main__":
    main()
