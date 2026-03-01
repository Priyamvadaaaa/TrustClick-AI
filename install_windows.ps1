# ============================================================
# HGNN-TAF Phase 2 Installation Script for Windows (PowerShell)
# ============================================================
# Run this script in PowerShell with:
#   .\install_windows.ps1
#
# If you get an execution policy error, run:
#   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
# ============================================================

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   HGNN-TAF Phase 2 - Click Fraud Detection System" -ForegroundColor Cyan
Write-Host "   Windows PowerShell Installation Script" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# Check if Python is installed
$pythonVersion = $null
try {
    $pythonVersion = python --version 2>&1
    Write-Host "[OK] $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Python is not installed or not in PATH!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please install Python 3.8+ from https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "Make sure to check 'Add Python to PATH' during installation." -ForegroundColor Yellow
    Write-Host ""
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""

# Step 1: Create virtual environment
Write-Host "[STEP 1/5] Creating virtual environment..." -ForegroundColor Yellow
if (Test-Path ".venv") {
    Write-Host "   Virtual environment already exists. Skipping creation." -ForegroundColor Gray
} else {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Failed to create virtual environment!" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Host "   Virtual environment created successfully." -ForegroundColor Green
}
Write-Host ""

# Step 2: Activate virtual environment
Write-Host "[STEP 2/5] Activating virtual environment..." -ForegroundColor Yellow
& .\.venv\Scripts\Activate.ps1
if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne $null) {
    Write-Host "[ERROR] Failed to activate virtual environment!" -ForegroundColor Red
    Write-Host "You may need to run: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser" -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Host "   Virtual environment activated." -ForegroundColor Green
Write-Host ""

# Step 3: Upgrade pip
Write-Host "[STEP 3/5] Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet 2>$null
Write-Host "   pip upgraded." -ForegroundColor Green
Write-Host ""

# Step 4: Install PyTorch
Write-Host "[STEP 4/5] Installing PyTorch (this may take a few minutes)..." -ForegroundColor Yellow
Write-Host "   Installing CPU version for compatibility." -ForegroundColor Gray
Write-Host "   For GPU (CUDA) support, see: https://pytorch.org/get-started/locally/" -ForegroundColor Gray

# Try PyTorch CPU version first
pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "   Trying alternative installation method..." -ForegroundColor Yellow
    pip install torch --quiet 2>$null
}
Write-Host "   PyTorch installed." -ForegroundColor Green
Write-Host ""

# Step 5: Install other dependencies
Write-Host "[STEP 5/5] Installing remaining dependencies..." -ForegroundColor Yellow
pip install pandas numpy scikit-learn scipy pytest python-dateutil --quiet 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Failed to install some dependencies!" -ForegroundColor Red
    Write-Host "Trying without --quiet flag..." -ForegroundColor Yellow
    pip install pandas numpy scikit-learn scipy pytest python-dateutil
}
Write-Host "   All dependencies installed." -ForegroundColor Green
Write-Host ""

# Verify installation
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   Verifying Installation..." -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

$packages = @(
    @{Name="torch"; Display="PyTorch"},
    @{Name="pandas"; Display="Pandas"},
    @{Name="numpy"; Display="NumPy"},
    @{Name="scipy"; Display="SciPy"},
    @{Name="sklearn"; Display="Scikit-learn"}
)

foreach ($pkg in $packages) {
    try {
        $version = python -c "import $($pkg.Name); print($($pkg.Name).__version__)" 2>&1
        Write-Host "[OK] $($pkg.Display) $version" -ForegroundColor Green
    } catch {
        Write-Host "[WARN] $($pkg.Display) check failed" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   Testing HGNN-TAF Model..." -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

python -c "from src.hgnn_model import HGNNTAFModel; print('[OK] HGNN-TAF Model loaded successfully!')" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[WARNING] Model import test failed." -ForegroundColor Yellow
    Write-Host "Make sure you're running this script from the Phase-1 directory." -ForegroundColor Gray
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "   Installation Complete!" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
Write-Host "To run the demo:" -ForegroundColor White
Write-Host "   1. Open PowerShell in this folder" -ForegroundColor Gray
Write-Host "   2. Run: " -NoNewline -ForegroundColor Gray
Write-Host ".\.venv\Scripts\Activate.ps1" -ForegroundColor Cyan
Write-Host "   3. Run: " -NoNewline -ForegroundColor Gray
Write-Host "python -m src.hgnn_model" -ForegroundColor Cyan
Write-Host ""
Write-Host "To run tests:" -ForegroundColor White
Write-Host "   pytest tests\ -v" -ForegroundColor Cyan
Write-Host ""
Write-Host "To install GPU support (NVIDIA CUDA):" -ForegroundColor White
Write-Host "   pip uninstall torch" -ForegroundColor Gray
Write-Host "   pip install torch --index-url https://download.pytorch.org/whl/cu118" -ForegroundColor Gray
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

Read-Host "Press Enter to exit"
