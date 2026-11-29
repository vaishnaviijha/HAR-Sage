@echo off
cd /d %~dp0
py -3.12 -m venv .venv
if errorlevel 1 py -3 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist .env copy .env.example .env
echo.
echo Setup complete. Next run train.bat, then run.bat.
pause
