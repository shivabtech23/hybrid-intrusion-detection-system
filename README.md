# Hybrid Intrusion Detection System for Network Attack Detection

This project is a hybrid intrusion detection system for binary network attack detection. It combines classical machine learning, deep learning, and anomaly detection models, then compares their performance through an interactive Streamlit dashboard.

The repository includes precomputed outputs, evaluation artifacts, and a dashboard for presenting results without retraining models.

## Overview

The system evaluates multiple approaches for attack detection:

- Random Forest as a classical machine learning baseline
- MLP as a supervised deep learning classifier
- Autoencoder as an anomaly detection model
- Fusion logic combining MLP and Autoencoder signals

The dashboard allows you to inspect:

- model comparison metrics
- confusion matrices
- ROC and Precision-Recall curves
- single-sample simulation for fusion decisions

## Tech Stack

- Python
- Streamlit
- NumPy
- Pandas
- scikit-learn
- Matplotlib

## Project Structure

```text
src/
  baselines/        Random Forest training
  sup/              MLP training and score export
  unsup/            Autoencoder training
  fuse/             Fusion logic
  prep/             Data preparation
  dashboard/        Streamlit app

data/processed/     Processed datasets
results/            Saved metrics, probabilities, confusion matrices, model artifacts
```

## Features

- Compares classical ML, deep learning, and anomaly detection approaches
- Uses fusion-based decision logic for hybrid attack detection
- Visualizes evaluation metrics in a dashboard
- Simulates per-sample decisions for interpretability
- Works with precomputed outputs for quick demonstration

## Running the Dashboard

From the project root, run:

```bash
./.venv_fdl_test/bin/python -m streamlit run src/dashboard/app.py --browser.gatherUsageStats false
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

If port `8501` is already in use, Streamlit may automatically choose another port such as `8502`.

## What the Dashboard Shows

### Overview

- best-performing model on test metrics
- detailed comparison table
- F1 score comparison plot

### Confusion Matrices

- test-set confusion matrices for RF, MLP, Autoencoder, and Fusion

### Curves and Plots

- ROC curve for MLP
- Precision-Recall curve for MLP

### Simulation

- single-sample inspection of fusion decisions
- true label vs predicted label
- MLP probability
- Autoencoder anomaly score
- fusion threshold behavior

## Resume-Ready Summary

- Built a hybrid intrusion detection system combining Random Forest, MLP, and Autoencoder models for binary network attack detection.
- Implemented fusion-based decision logic to compare supervised and anomaly-based detection behavior.
- Developed an interactive Streamlit dashboard for metrics visualization, confusion matrix analysis, and per-sample prediction inspection.

## Notes

- This repository currently uses precomputed artifacts stored in `results/`.
- The dashboard path handling was updated to run from the local project directory instead of a hardcoded Windows path.
- The included `.venv311` directory is a Windows virtual environment and should not be committed to GitHub.
