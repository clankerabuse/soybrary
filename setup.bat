@echo off
setlocal
cd /d "%~dp0"
set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto install
set "BOOTSTRAP=py -3"
where py >nul 2>&1 || set "BOOTSTRAP=python"
%BOOTSTRAP% -c "import sys; sys.exit(sys.version_info < (3,10))" || goto python_error
%BOOTSTRAP% -m venv .venv || exit /b 1
:install
"%VENV_PY%" -m pip install -r requirements.txt || exit /b 1
"%VENV_PY%" -m playwright install chromium || exit /b 1
echo Setup complete. Run start.bat to open the gallery.
exit /b 0
:python_error
echo Install Python 3.10 or newer and run setup.bat again.
exit /b 1
