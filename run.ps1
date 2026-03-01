# =============================================================================
# HGNN-TAF Click Fraud Detection System - Run Script (PowerShell)
# =============================================================================

param(
    [Parameter(Position=0)]
    [ValidateSet("all", "webapp", "api", "demo", "test", "status", "help")]
    [string]$Action = "all"
)

# Configuration
$VENV_DIR = ".venv"
$PID_DIR = ".pids"
$WEBAPP_PORT = 8501
$API_PORT = 8000

# Colors
$Colors = @{
    Info = "Cyan"
    Success = "Green"
    Warning = "Yellow"
    Error = "Red"
}

function Write-ColorOutput {
    param([string]$Message, [string]$Type = "Info")
    $color = $Colors[$Type]
    Write-Host "[$Type] " -ForegroundColor $color -NoNewline
    Write-Host $Message
}

function Show-Banner {
    Write-Host ""
    Write-Host "==========================================" -ForegroundColor Cyan
    Write-Host "  HGNN-TAF Click Fraud Detection System" -ForegroundColor Cyan
    Write-Host "==========================================" -ForegroundColor Cyan
    Write-Host ""
}

function Test-PortInUse {
    param([int]$Port)
    $connection = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue
    return $null -ne $connection
}

function Initialize-VirtualEnv {
    if (-not (Test-Path "$VENV_DIR\Scripts\Activate.ps1")) {
        Write-ColorOutput "Virtual environment not found. Creating..." "Warning"
        python -m venv $VENV_DIR
        & "$VENV_DIR\Scripts\Activate.ps1"
        Write-ColorOutput "Installing dependencies..." "Info"
        pip install -r requirements.txt
        Write-ColorOutput "Virtual environment created and dependencies installed" "Success"
    } else {
        & "$VENV_DIR\Scripts\Activate.ps1"
        Write-ColorOutput "Activated virtual environment" "Info"
    }
}

function Start-WebApp {
    if (Test-PortInUse $WEBAPP_PORT) {
        Write-ColorOutput "Port $WEBAPP_PORT already in use. WebApp may already be running." "Warning"
        return
    }
    
    Write-ColorOutput "Starting Streamlit Web Dashboard on port $WEBAPP_PORT..." "Info"
    
    if (-not (Test-Path $PID_DIR)) {
        New-Item -ItemType Directory -Path $PID_DIR -Force | Out-Null
    }
    
    $job = Start-Job -ScriptBlock {
        param($port)
        Set-Location $using:PWD
        & "$using:VENV_DIR\Scripts\Activate.ps1"
        streamlit run webapp.py --server.port=$port --server.headless=true
    } -ArgumentList $WEBAPP_PORT
    
    $job.Id | Out-File "$PID_DIR\webapp.jobid"
    Start-Sleep -Seconds 3
    
    if (Test-PortInUse $WEBAPP_PORT) {
        Write-ColorOutput "Web Dashboard started: http://localhost:$WEBAPP_PORT" "Success"
    } else {
        Write-ColorOutput "Failed to start Web Dashboard" "Error"
    }
}

function Start-ApiServer {
    if (Test-PortInUse $API_PORT) {
        Write-ColorOutput "Port $API_PORT already in use. API may already be running." "Warning"
        return
    }
    
    Write-ColorOutput "Starting FastAPI Server on port $API_PORT..." "Info"
    
    if (-not (Test-Path $PID_DIR)) {
        New-Item -ItemType Directory -Path $PID_DIR -Force | Out-Null
    }
    
    $job = Start-Job -ScriptBlock {
        param($port)
        Set-Location $using:PWD
        & "$using:VENV_DIR\Scripts\Activate.ps1"
        python -m uvicorn src.api_server:app --host 0.0.0.0 --port $port
    } -ArgumentList $API_PORT
    
    $job.Id | Out-File "$PID_DIR\api.jobid"
    Start-Sleep -Seconds 3
    
    if (Test-PortInUse $API_PORT) {
        Write-ColorOutput "API Server started: http://localhost:$API_PORT" "Success"
        Write-ColorOutput "API Docs: http://localhost:$API_PORT/docs" "Info"
    } else {
        Write-ColorOutput "Failed to start API Server" "Error"
    }
}

function Show-Status {
    Write-Host ""
    Write-Host "Service Status" -ForegroundColor Cyan
    Write-Host "==============" -ForegroundColor Cyan
    Write-Host ""
    
    if (Test-PortInUse $WEBAPP_PORT) {
        Write-ColorOutput "Web Dashboard: Running - http://localhost:$WEBAPP_PORT" "Success"
    } else {
        Write-ColorOutput "Web Dashboard: Not running" "Warning"
    }
    
    if (Test-PortInUse $API_PORT) {
        Write-ColorOutput "API Server: Running - http://localhost:$API_PORT" "Success"
    } else {
        Write-ColorOutput "API Server: Not running" "Warning"
    }
    Write-Host ""
}

function Start-Demo {
    Write-ColorOutput "Running Phase 3 XAI Demo..." "Info"
    python -c "from src.xai_explainer import demo_phase3; demo_phase3()"
}

function Start-Tests {
    Write-ColorOutput "Running all tests..." "Info"
    python -m pytest tests/ -v
}

function Show-Help {
    Write-Host ""
    Write-Host "HGNN-TAF Click Fraud Detection System - Run Script" -ForegroundColor Cyan
    Write-Host "==================================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Usage: .\run.ps1 [Action]"
    Write-Host ""
    Write-Host "Actions:"
    Write-Host "  all        Start both webapp and API server (default)" -ForegroundColor Yellow
    Write-Host "  webapp     Start only the Streamlit web dashboard" -ForegroundColor Yellow
    Write-Host "  api        Start only the FastAPI server" -ForegroundColor Yellow
    Write-Host "  demo       Run the Phase 3 demo script" -ForegroundColor Yellow
    Write-Host "  test       Run all tests" -ForegroundColor Yellow
    Write-Host "  status     Check status of running services" -ForegroundColor Yellow
    Write-Host "  help       Show this help message" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Examples:"
    Write-Host "  .\run.ps1              # Start all services"
    Write-Host "  .\run.ps1 webapp       # Start only web dashboard"
    Write-Host "  .\run.ps1 api          # Start only API server"
    Write-Host ""
}

# Main execution
Show-Banner
Initialize-VirtualEnv

switch ($Action) {
    "all" {
        Start-WebApp
        Start-ApiServer
        Write-Host ""
        Write-Host "==================================================" -ForegroundColor Green
        Write-Host "  All services started successfully!" -ForegroundColor Green
        Write-Host "==================================================" -ForegroundColor Green
        Write-Host ""
        Write-Host "  Web Dashboard: " -NoNewline; Write-Host "http://localhost:$WEBAPP_PORT" -ForegroundColor Yellow
        Write-Host "  API Server:    " -NoNewline; Write-Host "http://localhost:$API_PORT" -ForegroundColor Yellow
        Write-Host "  API Docs:      " -NoNewline; Write-Host "http://localhost:$API_PORT/docs" -ForegroundColor Yellow
        Write-Host ""
        Write-Host "  To stop all services, run: " -NoNewline; Write-Host ".\kill.ps1" -ForegroundColor Yellow
        Write-Host "==================================================" -ForegroundColor Green
    }
    "webapp" {
        Start-WebApp
    }
    "api" {
        Start-ApiServer
    }
    "demo" {
        Start-Demo
    }
    "test" {
        Start-Tests
    }
    "status" {
        Show-Status
    }
    "help" {
        Show-Help
    }
}
