@echo off
REM =============================================================================
REM HGNN-TAF Click Fraud Detection System - Kill Script (Windows)
REM =============================================================================

setlocal EnableDelayedExpansion

echo.
echo ==========================================
echo   HGNN-TAF - Stopping Services
echo ==========================================
echo.

REM Configuration
set "WEBAPP_PORT=8501"
set "API_PORT=8000"

REM Parse command line arguments
if "%1"=="" goto :kill_all
if "%1"=="all" goto :kill_all
if "%1"=="webapp" goto :kill_webapp_only
if "%1"=="api" goto :kill_api_only
if "%1"=="force" goto :force_kill
if "%1"=="help" goto :show_help
if "%1"=="--help" goto :show_help
if "%1"=="-h" goto :show_help

echo [ERROR] Unknown option: %1
goto :show_help

:kill_webapp
echo [INFO] Stopping Web Dashboard (Streamlit)...
REM Kill streamlit processes
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%WEBAPP_PORT%" ^| findstr "LISTENING"') do (
    echo [INFO] Killing process with PID: %%a
    taskkill /F /PID %%a > nul 2>&1
)
REM Also try to kill by process name
taskkill /F /IM "streamlit.exe" > nul 2>&1
echo [SUCCESS] Web Dashboard stopped
goto :eof

:kill_api
echo [INFO] Stopping API Server (FastAPI/Uvicorn)...
REM Kill uvicorn processes
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%API_PORT%" ^| findstr "LISTENING"') do (
    echo [INFO] Killing process with PID: %%a
    taskkill /F /PID %%a > nul 2>&1
)
echo [SUCCESS] API Server stopped
goto :eof

:kill_webapp_only
call :kill_webapp
goto :end

:kill_api_only
call :kill_api
goto :end

:kill_all
echo [INFO] Stopping all services...
echo.
call :kill_webapp
call :kill_api
echo.
echo ==================================================
echo   All services stopped successfully!
echo ==================================================
goto :end

:force_kill
echo [WARNING] Force killing all Python processes related to HGNN-TAF...
echo.

REM Kill all streamlit processes
taskkill /F /IM "streamlit.exe" > nul 2>&1

REM Kill processes by port
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%WEBAPP_PORT%" ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a > nul 2>&1
)
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%API_PORT%" ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a > nul 2>&1
)

REM Kill uvicorn if running
for /f "tokens=2" %%a in ('tasklist ^| findstr /i "uvicorn"') do (
    taskkill /F /PID %%a > nul 2>&1
)

echo.
echo [SUCCESS] Force kill completed
goto :end

:show_help
echo.
echo HGNN-TAF Click Fraud Detection System - Kill Script
echo ==================================================
echo.
echo Usage: kill.bat [OPTION]
echo.
echo Options:
echo   all        Stop all services (default)
echo   webapp     Stop only the web dashboard
echo   api        Stop only the API server
echo   force      Force kill all related processes
echo   help       Show this help message
echo.
echo Examples:
echo   kill.bat              Stop all services
echo   kill.bat webapp       Stop only web dashboard
echo   kill.bat api          Stop only API server
echo   kill.bat force        Force kill everything
echo.
goto :end

:end
endlocal
