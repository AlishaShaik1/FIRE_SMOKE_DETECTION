@echo off
echo Starting FastAPI Backend for Fire and Smoke Detection...
cd /d "%~dp0"
if exist backend\.venv\Scripts\python.exe (
    .\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576 --reload
) else (
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576 --reload
)
pause
