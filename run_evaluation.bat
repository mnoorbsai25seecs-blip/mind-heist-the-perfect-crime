@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m evaluation.evaluator
) else (
    python -m evaluation.evaluator
)
pause
