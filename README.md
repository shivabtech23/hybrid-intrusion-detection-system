# Hybrid Intrusion Detection System for Network Attack Detection

This project implements a **hybrid intrusion detection system (IDS)** for detecting network-based attacks such as DDoS. The system combines **supervised learning and anomaly detection techniques** to identify both known attack patterns and previously unseen threats.

It operates on **flow-based network features** derived from traffic data and provides an interactive dashboard for evaluation and analysis.

---

## Overview

Traditional intrusion detection systems rely on either:

* signature-based detection (ineffective against new attacks), or
* anomaly detection (high false positives)

This project addresses these limitations using a **hybrid approach**:

* Supervised models detect known attack patterns
* Anomaly detection identifies unusual or unknown behaviors
* A fusion layer combines both signals for robust decision-making

---

## Models Used

* **Random Forest**
  Classical baseline model trained on structured traffic features

* **MLP (Multi-Layer Perceptron)**
  Deep learning model capturing nonlinear relationships in traffic patterns

* **Autoencoder**
  Unsupervised model that detects anomalies based on reconstruction error

* **Fusion Layer**
  Combines supervised prediction and anomaly score to produce final classification

---

## Dataset

* **CICIDS2017**

The system uses **flow-based features** instead of raw packets.

### Feature Engineering

Raw network traffic is transformed into statistical features such as:

* flow duration
* total forward/backward packets
* packet rate
* average packet size
* flow bytes per second
* TCP flag counts (SYN, ACK)
* protocol type
* destination port

These features capture behavioral patterns indicative of attacks like DDoS.

---

## Hybrid Detection Logic

The final decision is based on combining model outputs:

* MLP → probability of attack
* Autoencoder → anomaly score

Decision strategy:

* High anomaly + attack prediction → **Attack**
* High anomaly only → **Suspicious**
* Low anomaly + benign prediction → **Normal**

This reduces false negatives while maintaining generalization to unknown threats.

---

## Tech Stack

* Python
* Streamlit
* NumPy
* Pandas
* scikit-learn
* Matplotlib

---

## Project Structure

```text
src/
  baselines/        Random Forest implementation
  sup/              MLP model training and inference
  unsup/            Autoencoder anomaly detection
  fuse/             Fusion decision logic
  prep/             Data preprocessing and feature engineering
  dashboard/        Streamlit application

data/processed/     Cleaned and processed datasets
results/            Metrics, predictions, and model artifacts
```

---

## System Architecture

```text
[ Network Traffic Data ]
            ↓
[ Feature Engineering Layer ]
            ↓
[ Model Inference Layer ]
   ↙              ↓               ↘
Random Forest     MLP       Autoencoder
            ↓
[ Fusion Decision Engine ]
            ↓
[ Detection Output (Attack / Suspicious / Normal) ]
            ↓
[ Dashboard Visualization ]
```

---

## Dashboard

The Streamlit dashboard provides an interactive interface for analysis.

### Model Comparison

* Performance metrics across all models
* F1-score comparison

### Confusion Matrices

* For Random Forest, MLP, Autoencoder, and Fusion

### Curves and Evaluation

* ROC curve (MLP)
* Precision-Recall curve

### Simulation

* Single-sample prediction analysis
* Displays:

  * true label
  * predicted label
  * MLP probability
  * anomaly score
  * fusion decision behavior

---

## Evaluation Metrics

The system is evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* False Positive Rate

The hybrid approach improves detection reliability while controlling false positives.

---

## Running the Project

```bash
./.venv_fdl_test/bin/python -m streamlit run src/dashboard/app.py --browser.gatherUsageStats false
```

Then open:

```text
http://localhost:8501
```

---

## Challenges & Design Decisions

**1. Raw packet data is not directly usable for ML**
→ Converted traffic into structured flow-level features

**2. Class imbalance in intrusion datasets**
→ Applied sampling strategies during preprocessing

**3. High false positives in anomaly detection**
→ Reduced using hybrid fusion logic

**4. Generalization to unknown attacks**
→ Addressed using Autoencoder-based anomaly detection

---

## Notes

* The project uses precomputed outputs stored in `results/` for faster demonstration
* Designed as a **prototype IDS**, not a production-scale system
* Can be extended into a real-time monitoring service with streaming data pipelines

---

## Future Improvements

* Real-time packet capture and streaming inference
* Integration with network monitoring tools
* Deployment as an API service
* Scaling with distributed data processing

---

## Summary

This project demonstrates a practical implementation of a **hybrid intrusion detection system** that combines multiple learning paradigms to improve robustness and adaptability in network security.

