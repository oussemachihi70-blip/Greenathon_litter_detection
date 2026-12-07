@echo off
setlocal
cd /d "%~dp0"
echo === ESP32 AI Litter Detection - installation ===

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python was not found. Install Python 3.10 or newer, 64-bit, from https://www.python.org
    echo and tick "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)
%PY% -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) and sys.maxsize > 2**32 else 1)"
if errorlevel 1 (
    echo Python 3.10 or newer, 64-bit, is required. Found:
    %PY% -c "import sys, platform; print(sys.version, platform.architecture()[0])"
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :fail
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -m pip install -r pc_app\requirements.txt
if errorlevel 1 goto :fail

echo.
echo Installation complete. Start the application with RUN_WINDOWS.bat
pause
exit /b 0

:fail
echo.
echo Installation FAILED. Check your internet connection and the messages above.
pause
exit /b 1
