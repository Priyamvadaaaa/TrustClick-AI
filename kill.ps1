# =============================================================================
# HGNN-TAF Click Fraud Detection System - Kill Script (PowerShell)
# =============================================================================

param(
    [Parameter(Position=0)]
    [ValidateSet("all", "webapp", "api", "force", "help")]
    [string]$Action = "all"
)

# Configuration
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
    Write-Host "  HGNN-TAF - Stopping Services" -ForegroundColor Cyan
    Write-Host "==========================================" -ForegroundColor Cyan
    Write-Host ""
}

function Stop-ProcessByPort {
    param([int]$Port, [string]$ServiceName)
    
    Write-ColorOutput "Stopping $ServiceName on port $Port..." "Info"
    
    $connections = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue
    if ($connections) {
        foreach ($conn in $connections) {
            $process = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
            if ($process) {
                Write-ColorOutput "Killing process: $($process.ProcessName) (PID: $($process.Id))" "Info"
                Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
            }
        }
        Write-ColorOutput "$ServiceName stopped" "Success"
    } else {
        Write-ColorOutput "$ServiceName is not running on port $Port" "Warning"
    }
}

function Stop-BackgroundJobs {
    # Stop jobs started by run.ps1
    if (Test-Path "$PID_DIR\webapp.jobid") {
        $jobId = Get-Content "$PID_DIR\webapp.jobid"
        $job = Get-Job -Id $jobId -ErrorAction SilentlyContinue
        if ($job) {
            Stop-Job -Id $jobId -ErrorAction SilentlyContinue
            Remove-Job -Id $jobId -Force -ErrorAction SilentlyContinue
        }
        Remove-Item "$PID_DIR\webapp.jobid" -Force -ErrorAction SilentlyContinue
    }
    
    if (Test-Path "$PID_DIR\api.jobid") {
        $jobId = Get-Content "$PID_DIR\api.jobid"
        $job = Get-Job -Id $jobId -ErrorAction SilentlyContinue
        if ($job) {
            Stop-Job -Id $jobId -ErrorAction SilentlyContinue
            Remove-Job -Id $jobId -Force -ErrorAction SilentlyContinue
        }
        Remove-Item "$PID_DIR\api.jobid" -Force -ErrorAction SilentlyContinue
    }
}

function Stop-WebApp {
    Stop-ProcessByPort -Port $WEBAPP_PORT -ServiceName "Web Dashboard"
    
    # Also try to stop streamlit processes
    $streamlitProcesses = Get-Process -Name "streamlit" -ErrorAction SilentlyContinue
    foreach ($proc in $streamlitProcesses) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
}

function Stop-ApiServer {
    Stop-ProcessByPort -Port $API_PORT -ServiceName "API Server"
}

function Stop-AllForce {
    Write-ColorOutput "Force killing all related processes..." "Warning"
    
    # Kill by port
    Stop-ProcessByPort -Port $WEBAPP_PORT -ServiceName "Web Dashboard"
    Stop-ProcessByPort -Port $API_PORT -ServiceName "API Server"
    
    # Kill background jobs
    Stop-BackgroundJobs
    
    # Kill streamlit processes
    Get-Process -Name "*streamlit*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    
    # Kill uvicorn processes
    Get-Process -Name "*uvicorn*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    
    Write-ColorOutput "Force kill completed" "Success"
}

function Show-Help {
    Write-Host ""
    Write-Host "HGNN-TAF Click Fraud Detection System - Kill Script" -ForegroundColor Cyan
    Write-Host "==================================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Usage: .\kill.ps1 [Action]"
    Write-Host ""
    Write-Host "Actions:"
    Write-Host "  all        Stop all services (default)" -ForegroundColor Yellow
    Write-Host "  webapp     Stop only the web dashboard" -ForegroundColor Yellow
    Write-Host "  api        Stop only the API server" -ForegroundColor Yellow
    Write-Host "  force      Force kill all related processes" -ForegroundColor Yellow
    Write-Host "  help       Show this help message" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Examples:"
    Write-Host "  .\kill.ps1              # Stop all services"
    Write-Host "  .\kill.ps1 webapp       # Stop only web dashboard"
    Write-Host "  .\kill.ps1 api          # Stop only API server"
    Write-Host "  .\kill.ps1 force        # Force kill everything"
    Write-Host ""
}

# Main execution
Show-Banner

switch ($Action) {
    "all" {
        Write-ColorOutput "Stopping all services..." "Info"
        Write-Host ""
        Stop-BackgroundJobs
        Stop-WebApp
        Stop-ApiServer
        Write-Host ""
        Write-Host "==================================================" -ForegroundColor Green
        Write-Host "  All services stopped successfully!" -ForegroundColor Green
        Write-Host "==================================================" -ForegroundColor Green
    }
    "webapp" {
        Stop-BackgroundJobs
        Stop-WebApp
    }
    "api" {
        Stop-BackgroundJobs
        Stop-ApiServer
    }
    "force" {
        Stop-AllForce
    }
    "help" {
        Show-Help
    }
}
