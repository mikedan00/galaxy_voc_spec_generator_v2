@echo off
IF NOT EXIST .venv (
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
IF NOT EXIST .env (
  copy .env.example .env
)
streamlit run app.py
