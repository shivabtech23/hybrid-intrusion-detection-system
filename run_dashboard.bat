@echo off
echo ===========================================
echo Setting up virtual environment...
echo ===========================================
python -m venv .venv_fdl

echo Activating environment...
call .venv_fdl\Scripts\activate

echo Installing dependencies...
pip install -r requirements.txt

echo Launching dashboard...
streamlit run src/dashboard/app.py

pause
