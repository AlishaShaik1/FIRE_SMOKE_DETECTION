@echo off
echo Starting Fire and Smoke Detection Full-Stack App...
cd /d "%~dp0"
start "Fire Detection Backend (FastAPI)" "%~dp0run_backend.bat"
start "Fire Detection Frontend (React/Vite)" "%~dp0run_frontend.bat"
echo Both Backend (port 8000) and Frontend (port 5173) are starting!
