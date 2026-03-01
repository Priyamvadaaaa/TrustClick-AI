#!/bin/bash
# =============================================================================
# HGNN-TAF Click Fraud Detection System - Run Script
# =============================================================================

set -e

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
echo -e "${BLUE}║     HGNN-TAF Click Fraud Detection System - Launcher        ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""

# Function to check if virtual environment exists
check_venv() {
    if [ ! -d ".venv" ]; then
        echo -e "${YELLOW}Virtual environment not found. Creating...${NC}"
        python3 -m venv .venv
        source .venv/bin/activate
        pip install -r requirements.txt
    else
        source .venv/bin/activate
    fi
}

# Function to start the web dashboard
start_webapp() {
    echo -e "${GREEN}Starting Web Dashboard (Streamlit)...${NC}"
    streamlit run webapp.py --server.port 8501 --server.headless true &
    WEBAPP_PID=$!
    echo "webapp:$WEBAPP_PID" >> "$PID_FILE"
    echo -e "${GREEN}✓ Web Dashboard started on http://localhost:8501${NC}"
}

# Function to start the API server
start_api() {
    echo -e "${GREEN}Starting API Server (FastAPI)...${NC}"
    python -m uvicorn src.api_server:app --host 0.0.0.0 --port 8000 &
    API_PID=$!
    echo "api:$API_PID" >> "$PID_FILE"
    echo -e "${GREEN}✓ API Server started on http://localhost:8000${NC}"
}

# Function to show usage
usage() {
    echo "Usage: $0 [OPTION]"
    echo ""
    echo "Options:"
    echo "  all       Start both web dashboard and API server (default)"
    echo "  webapp    Start only the web dashboard"
    echo "  api       Start only the API server"
    echo "  demo      Run the demo script"
    echo "  test      Run all tests"
    echo "  help      Show this help message"
    echo ""
}

# Clean up old PID file
cleanup_pid_file() {
    if [ -f "$PID_FILE" ]; then
        rm "$PID_FILE"
    fi
    touch "$PID_FILE"
}

# Main execution
main() {
    check_venv
    cleanup_pid_file
    
    case "${1:-all}" in
        all)
            start_webapp
            sleep 2
            start_api
            echo ""
            echo -e "${BLUE}═══════════════════════════════════════════════════════════════${NC}"
            echo -e "${GREEN}All services started successfully!${NC}"
            echo ""
            echo -e "  📊 Web Dashboard: ${YELLOW}http://localhost:8501${NC}"
            echo -e "  🔌 API Server:    ${YELLOW}http://localhost:8000${NC}"
            echo -e "  📚 API Docs:      ${YELLOW}http://localhost:8000/docs${NC}"
            echo ""
            echo -e "${BLUE}To stop all services, run: ${YELLOW}./kill.sh${NC}"
            echo -e "${BLUE}═══════════════════════════════════════════════════════════════${NC}"
            ;;
        webapp)
            start_webapp
            echo ""
            echo -e "${GREEN}Web Dashboard started: ${YELLOW}http://localhost:8501${NC}"
            ;;
        api)
            start_api
            echo ""
            echo -e "${GREEN}API Server started: ${YELLOW}http://localhost:8000${NC}"
            echo -e "${GREEN}API Docs: ${YELLOW}http://localhost:8000/docs${NC}"
            ;;
        demo)
            echo -e "${GREEN}Running Phase 3 Demo...${NC}"
            python -c "from src.xai_explainer import demo_phase3; demo_phase3()"
            ;;
        test)
            echo -e "${GREEN}Running all tests...${NC}"
            pytest tests/ -v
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
