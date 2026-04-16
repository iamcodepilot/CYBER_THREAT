@echo off
title CyberThreat v3 - Intrusion Detection System
color 0A

echo =======================================================
echo      CyberThreat v3 - Network Intrusion Detection      
echo =======================================================
echo.

REM Change to script directory
cd /d "%~dp0"

REM Remove existing venv if corrupted (safety)
if exist venv rmdir /s /q venv

REM Create fresh virtual environment
echo [1/5] Creating virtual environment...
python -m venv venv
if %errorlevel% neq 0 (
    echo ERROR: Failed to create venv. Check Python installation.
    pause
    exit /b %errorlevel%
)

REM Activate virtual environment
echo [2/5] Activating environment...
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo ERROR: Failed to activate venv.
    pause
    exit /b %errorlevel%
)

REM Upgrade pip and install dependencies (with torch CPU for Windows)
echo [3/5] Installing dependencies...
pip install --upgrade pip
pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -q -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR: Dependency installation failed.
    echo Run manually: pip install -r requirements.txt
    pause
    exit /b %errorlevel%
)

REM Verify model file exists
if not exist "models\cnn_lstm_attention_complete.pth" (
    echo WARNING: Model file missing! Running in simulation mode.
    echo          Model path: models\cnn_lstm_attention_complete.pth
)

REM Start Flask application
echo.
echo [4/5] Starting Flask server...
echo.
echo Server will start on http://localhost:5000
echo Press Ctrl+C to stop.
echo.
python app.py

REM If we get here, app exited
if %errorlevel% neq 0 (
    echo.
    echo ERROR: Flask app failed to start (code %errorlevel%).
) else (
    echo.
    echo Server stopped successfully.
)

REM Auto-open browser
REM start http://localhost:5000

echo.
pause
