@echo off
echo Starting Fire and Smoke Detection Full-Stack App...
cd /d "%~dp0"
start "Fire Detection Backend (FastAPI)" cmd /k "run_backend.bat"
start "Fire Detection Frontend (React/Vite)" cmd /k "run_frontend.bat"
echo Both Backend (port 8000) and Frontend (port 5173) are starting!
