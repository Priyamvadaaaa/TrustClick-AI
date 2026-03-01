@echo off
REM =============================================================================
REM HGNN-TAF Click Fraud Detection System - Run Script (Windows)
REM =============================================================================

setlocal EnableDelayedExpansion

echo.
echo ==========================================
echo   HGNN-TAF Click Fraud Detection System
echo ==========================================
echo.

REM Get script directory
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

REM Configuration
set "VENV_DIR=.venv"
set "PID_DIR=.pids"
set "WEBAPP_PORT=8501"
set "API_PORT=8000"

REM Create PID directory
if not exist "%PID_DIR%" mkdir "%PID_DIR%"

REM Check for virtual environment
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [INFO] Virtual environment not found. Creating...
    python -m venv %VENV_DIR%
    call %VENV_DIR%\Scripts\activate.bat
    echo [INFO] Installing dependencies...
    pip install -r requirements.txt
    echo [SUCCESS] Virtual environment created and dependencies installed
) else (
    call %VENV_DIR%\Scripts\activate.bat
    echo [INFO] Activated virtual environment
)

REM Parse command line arguments
if "%1"=="" goto :start_all
if "%1"=="all" goto :start_all
if "%1"=="webapp" goto :start_webapp
if "%1"=="api" goto :start_api
if "%1"=="demo" goto :run_demo
if "%1"=="test" goto :run_tests
if "%1"=="status" goto :check_status
if "%1"=="help" goto :show_help
if "%1"=="--help" goto :show_help
if "%1"=="-h" goto :show_help

echo [ERROR] Unknown option: %1
goto :show_help

:start_webapp
echo [INFO] Starting Streamlit Web Dashboard on port %WEBAPP_PORT%...
start "HGNN-TAF WebApp" /B cmd /c "streamlit run webapp.py --server.port=%WEBAPP_PORT% --server.headless=true > %PID_DIR%\webapp.log 2>&1"
timeout /t 3 /nobreak > nul
echo [SUCCESS] Web Dashboard started: http://localhost:%WEBAPP_PORT%
if "%1"=="webapp" goto :end
goto :eof

:start_api
echo [INFO] Starting FastAPI Server on port %API_PORT%...
start "HGNN-TAF API" /B cmd /c "python -m uvicorn src.api_server:app --host 0.0.0.0 --port %API_PORT% > %PID_DIR%\api.log 2>&1"
timeout /t 3 /nobreak > nul
echo [SUCCESS] API Server started: http://localhost:%API_PORT%
echo [INFO] API Docs: http://localhost:%API_PORT%/docs
if "%1"=="api" goto :end
goto :eof

:start_all
call :start_webapp
call :start_api
echo.
echo ==================================================
echo   All services started successfully!
echo ==================================================
echo.
echo   Web Dashboard: http://localhost:%WEBAPP_PORT%
echo   API Server:    http://localhost:%API_PORT%
echo   API Docs:      http://localhost:%API_PORT%/docs
echo.
echo   To stop all services, run: kill.bat
echo ==================================================
goto :end

:run_demo
echo [INFO] Running Phase 3 XAI Demo...
python -c "from src.xai_explainer import demo_phase3; demo_phase3()"
goto :end

:run_tests
echo [INFO] Running all tests...
python -m pytest tests/ -v
goto :end

:check_status
echo.
echo Service Status
echo ==============
echo.
netstat -an | findstr ":%WEBAPP_PORT%" > nul
if %errorlevel%==0 (
    echo [RUNNING] Web Dashboard - http://localhost:%WEBAPP_PORT%
) else (
    echo [STOPPED] Web Dashboard
)
netstat -an | findstr ":%API_PORT%" > nul
if %errorlevel%==0 (
    echo [RUNNING] API Server - http://localhost:%API_PORT%
) else (
    echo [STOPPED] API Server
)
echo.
goto :end

:show_help
echo.
echo HGNN-TAF Click Fraud Detection System - Run Script
echo ==================================================
echo.
echo Usage: run.bat [OPTION]
echo.
echo Options:
echo   webapp     Start only the Streamlit web dashboard (port %WEBAPP_PORT%)
echo   api        Start only the FastAPI server (port %API_PORT%)
echo   all        Start both webapp and API server (default)
echo   demo       Run the Phase 3 demo script
echo   test       Run all tests
echo   status     Check status of running services
echo   help       Show this help message
echo.
echo Examples:
echo   run.bat              Start all services
echo   run.bat webapp       Start only web dashboard
echo   run.bat api          Start only API server
echo   run.bat test         Run tests
echo.
goto :end

:end
endlocal
