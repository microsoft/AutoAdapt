#!/bin/bash

# Start AutoAdapt React UI (Backend + Frontend)

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo "======================================"
echo "  Starting AutoAdapt React UI"
echo "======================================"
echo ""

# Start Backend
echo -e "${BLUE}Starting Backend...${NC}"
cd "$SCRIPT_DIR/backend"

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate autoadapt

if [ $? -ne 0 ]; then
    echo -e "${RED}✗ Failed to activate conda environment 'autoadapt'${NC}"
    echo "Make sure the conda environment exists: conda env list"
    exit 1
fi

python main.py &
BACKEND_PID=$!
echo -e "${GREEN}Backend running on http://localhost:5001 (PID: $BACKEND_PID)${NC}"

# Wait for backend to start
sleep 2

# Start Frontend
echo -e "${BLUE}Starting Frontend...${NC}"
cd "$SCRIPT_DIR/frontend"

if [ ! -d "node_modules" ]; then
    echo -e "${YELLOW}node_modules missing - installing dependencies...${NC}"
    npm install

    if [ $? -ne 0 ]; then
        echo -e "${RED}✗ Failed to install frontend dependencies${NC}"
        kill $BACKEND_PID 2>/dev/null
        exit 1
    fi
fi

npm run dev &
FRONTEND_PID=$!
echo -e "${GREEN}Frontend running on http://localhost:8080 (PID: $FRONTEND_PID)${NC}"

echo ""
echo -e "${YELLOW}======================================"
echo "  AutoAdapt UI is running!"
echo "======================================"
echo -e "Backend:  http://localhost:5001"
echo -e "Frontend: http://localhost:8080"
echo ""
echo "Press Ctrl+C to stop both servers"
echo -e "======================================${NC}"

# Trap Ctrl+C to kill both processes
trap "echo ''; echo 'Stopping servers...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit" INT

# Wait for processes
wait
