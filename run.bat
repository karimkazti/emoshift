@echo off
cd /d "%~dp0"
if not exist ".venv" (
    echo Creating virtual environment...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
    call .venv\Scripts\activate.bat
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)
echo Launching EmoShift WebUI on http://127.0.0.1:7860 ...
python app.py
pause
