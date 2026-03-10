FDL - Hybrid Deep Learning IDS
---------------------------------------------

This folder contains a ready-to-run dashboard for the
"Hybrid Deep Learning Intrusion Detection System" project.

No training is required. All model outputs are already included.

=============================================
How to Run
=============================================

1. Install Python 3.10 or 3.11 on this laptop.
2. Unzip this FDL folder anywhere (for example: C:\FDL).
3. Open the FDL folder.
4. Double-click "run_dashboard.bat".
5. The script will:
   - Create a virtual environment (.venv_fdl)
   - Install the required Python packages
   - Launch the Streamlit dashboard

6. After installation, a browser window should open at:
   http://localhost:8501

If it doesn’t open automatically, open a browser manually
and go to: http://localhost:8501

=============================================
Troubleshooting
=============================================

If you see errors about running scripts in PowerShell:

- Open PowerShell as Administrator.
- Run this command:

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

Then close PowerShell and double-click "run_dashboard.bat" again.

If packages fail to install, check that:
- Python is correctly installed and added to PATH.
- Internet connection is working (for pip installs).

=============================================
What This Dashboard Shows
=============================================

- Random Forest baseline metrics (classical ML model)
- MLP deep learning classifier performance
- AutoEncoder anomaly detector behavior
- Fusion model (MLP + AE) performance
- Confusion matrices for all models
- ROC and Precision–Recall curves for the MLP
- A simulation page that inspects a single test flow and shows:
  - True label (Benign / Attack)
  - MLP attack probability
  - AutoEncoder anomaly score
  - Final fusion decision (Attack / Benign)
  - Whether the prediction is correct or not

This dashboard is for demonstration / viva purposes and uses
precomputed model outputs stored in the "results" folder.
No retraining or dataset files are required on this machine.
