@echo off
echo Starting React Vite Frontend...
cd /d "%~dp0frontend"
call npm.cmd run dev
pause
