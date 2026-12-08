@echo off
setlocal
cd /d "%~dp0"

echo [Mind Heist] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.10+ was not found on PATH. Please install Python from https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [Mind Heist] Creating virtual environment in .venv...
    python -m venv .venv
)

echo [Mind Heist] Installing dependencies from requirements.txt...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo.
echo [Mind Heist] Setup complete! Run run_game.bat to play.
pause
