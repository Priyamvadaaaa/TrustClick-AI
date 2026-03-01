@echo off
REM ============================================================
REM HGNN-TAF Phase 2 Installation Script for Windows
REM ============================================================
REM This script sets up the complete Phase 2 environment
REM including Python virtual environment and all dependencies
REM ============================================================

echo.
echo ============================================================
echo    HGNN-TAF Phase 2 - Click Fraud Detection System
echo    Windows Installation Script
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not in PATH!
    echo.
    echo Please install Python 3.8+ from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo [OK] Python found:
python --version
echo.

REM Check Python version (need 3.8+)
for /f "tokens=2 delims= " %%a in ('python --version') do set PYTHON_VERSION=%%a
echo Python version: %PYTHON_VERSION%
echo.

REM Create virtual environment
echo [STEP 1/5] Creating virtual environment...
if exist .venv (
    echo    Virtual environment already exists. Skipping creation.
) else (
    python -m venv .venv
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Failed to create virtual environment!
        pause
        exit /b 1
    )
    echo    Virtual environment created successfully.
)
echo.

REM Activate virtual environment
echo [STEP 2/5] Activating virtual environment...
call .venv\Scripts\activate.bat
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to activate virtual environment!
    pause
    exit /b 1
)
echo    Virtual environment activated.
echo.

REM Upgrade pip
echo [STEP 3/5] Upgrading pip...
python -m pip install --upgrade pip --quiet
echo    pip upgraded.
echo.

REM Install PyTorch (CPU version for compatibility)
echo [STEP 4/5] Installing PyTorch (this may take a few minutes)...
echo    Installing CPU version. For GPU support, see README.md
pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] Failed to install PyTorch from PyTorch repo. Trying default...
    pip install torch --quiet
)
echo    PyTorch installed.
echo.

REM Install other dependencies
echo [STEP 5/5] Installing remaining dependencies...
pip install pandas numpy scikit-learn scipy pytest python-dateutil --quiet
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to install dependencies!
    pause
    exit /b 1
)
echo    All dependencies installed.
echo.

REM Verify installation
echo ============================================================
echo    Verifying Installation...
echo ============================================================
echo.

python -c "import torch; print(f'[OK] PyTorch {torch.__version__}')"
python -c "import pandas; print(f'[OK] Pandas {pandas.__version__}')"
python -c "import numpy; print(f'[OK] NumPy {numpy.__version__}')"
python -c "import scipy; print(f'[OK] SciPy {scipy.__version__}')"
python -c "import sklearn; print(f'[OK] Scikit-learn {sklearn.__version__}')"

echo.
echo ============================================================
echo    Testing HGNN-TAF Model...
echo ============================================================
echo.

python -c "from src.hgnn_model import HGNNTAFModel; print('[OK] HGNN-TAF Model loaded successfully!')"
if %ERRORLEVEL% NEQ 0 (
    echo [WARNING] Model import test failed. Check if you're in the correct directory.
)

echo.
echo ============================================================
echo    Installation Complete!
echo ============================================================
echo.
echo To run the demo:
echo    1. Open Command Prompt in this folder
echo    2. Run: .venv\Scripts\activate
echo    3. Run: python -m src.hgnn_model
echo.
echo To run tests:
echo    pytest tests\ -v
echo.
echo ============================================================
echo.

pause
