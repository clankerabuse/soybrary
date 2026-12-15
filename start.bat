@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" server.py --open-browser
if errorlevel 1 (
    echo Startup failed. For first-time setup, run setup.bat.
    exit /b 1
)
