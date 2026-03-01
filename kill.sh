#!/bin/bash
# =============================================================================
# HGNN-TAF Click Fraud Detection System - Kill Script
# =============================================================================

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Project directory
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# PID file location
PID_FILE="$PROJECT_DIR/.running_pids"

echo -e "${BLUE}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║     HGNN-TAF Click Fraud Detection System - Shutdown        ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""

# Function to kill process by PID
kill_process() {
    local name=$1
    local pid=$2
    
    if ps -p $pid > /dev/null 2>&1; then
        echo -e "${YELLOW}Stopping $name (PID: $pid)...${NC}"
        kill $pid 2>/dev/null
        sleep 1
        
        # Force kill if still running
        if ps -p $pid > /dev/null 2>&1; then
            echo -e "${YELLOW}Force stopping $name...${NC}"
            kill -9 $pid 2>/dev/null
        fi
        echo -e "${GREEN}✓ $name stopped${NC}"
    else
        echo -e "${YELLOW}$name (PID: $pid) is not running${NC}"
    fi
}

# Function to kill processes from PID file
kill_from_pid_file() {
    if [ -f "$PID_FILE" ]; then
        while IFS=: read -r name pid; do
            if [ -n "$pid" ]; then
                kill_process "$name" "$pid"
            fi
        done < "$PID_FILE"
        rm "$PID_FILE"
    fi
}

# Function to kill by process name pattern
kill_by_pattern() {
    local pattern=$1
    local name=$2
    
    pids=$(pgrep -f "$pattern" 2>/dev/null)
    if [ -n "$pids" ]; then
        for pid in $pids; do
            kill_process "$name" "$pid"
        done
    fi
}

# Function to show usage
usage() {
    echo "Usage: $0 [OPTION]"
    echo ""
    echo "Options:"
    echo "  all       Stop all services (default)"
    echo "  webapp    Stop only the web dashboard"
    echo "  api       Stop only the API server"
    echo "  force     Force kill all related processes"
    echo "  help      Show this help message"
    echo ""
}

# Main execution
main() {
    case "${1:-all}" in
        all)
            echo -e "${YELLOW}Stopping all services...${NC}"
            echo ""
            
            # First try from PID file
            kill_from_pid_file
            
            # Then kill any remaining processes by pattern
            kill_by_pattern "streamlit run webapp.py" "Web Dashboard"
            kill_by_pattern "uvicorn src.api_server:app" "API Server"
            
            echo ""
            echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
            echo -e "${GREEN}All services stopped successfully!${NC}"
            echo -e "${GREEN}═══════════════════════════════════════════════════════════════${NC}"
            ;;
        webapp)
            echo -e "${YELLOW}Stopping Web Dashboard...${NC}"
            kill_by_pattern "streamlit run webapp.py" "Web Dashboard"
            ;;
        api)
            echo -e "${YELLOW}Stopping API Server...${NC}"
            kill_by_pattern "uvicorn src.api_server:app" "API Server"
            ;;
        force)
            echo -e "${RED}Force killing all related processes...${NC}"
            echo ""
            
            # Kill streamlit processes
            pkill -9 -f "streamlit" 2>/dev/null && echo -e "${GREEN}✓ Killed Streamlit processes${NC}" || echo -e "${YELLOW}No Streamlit processes found${NC}"
            
            # Kill uvicorn processes
            pkill -9 -f "uvicorn" 2>/dev/null && echo -e "${GREEN}✓ Killed Uvicorn processes${NC}" || echo -e "${YELLOW}No Uvicorn processes found${NC}"
            
            # Clean up PID file
            [ -f "$PID_FILE" ] && rm "$PID_FILE"
            
            echo ""
            echo -e "${GREEN}Force kill complete!${NC}"
            ;;
        help|--help|-h)
            usage
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            usage
            exit 1
            ;;
    esac
}

main "$@"
