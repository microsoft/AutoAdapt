#!/bin/bash

# AutoAdapt React UI - Quick Start Script

echo "======================================"
echo "  AutoAdapt React UI - Setup"
echo "======================================"
echo ""

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Setup Backend
echo -e "${BLUE}[1/3] Setting up Backend...${NC}"
cd "$SCRIPT_DIR/backend"

echo "Activating conda environment 'autoadapt'..."
eval "$(conda shell.bash hook)"
conda activate autoadapt

if [ $? -ne 0 ]; then
    echo -e "${RED}✗ Failed to activate conda environment 'autoadapt'${NC}"
    echo "Make sure the conda environment exists: conda env list"
    exit 1
fi

echo "Installing backend dependencies..."
pip install -q -r requirements.txt

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Backend setup complete${NC}"
else
    echo -e "${RED}✗ Backend setup failed${NC}"
    exit 1
fi

echo ""

# Setup Frontend
echo -e "${BLUE}[2/3] Setting up Frontend...${NC}"
cd "$SCRIPT_DIR/frontend"

echo "Installing frontend dependencies (npm install)..."
npm install

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Frontend setup complete${NC}"
else
    echo -e "${RED}✗ Frontend setup failed${NC}"
    exit 1
fi

echo ""

# Create start script
echo -e "${BLUE}[3/3] Creating start script...${NC}"
cat > "$SCRIPT_DIR/start.sh" << 'EOF'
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
echo -e "${GREEN}Backend running on http://localhost:5000 (PID: $BACKEND_PID)${NC}"

# Wait for backend to start
sleep 2

# Start Frontend
echo -e "${BLUE}Starting Frontend...${NC}"
cd "$SCRIPT_DIR/frontend"
npm run dev &
FRONTEND_PID=$!
echo -e "${GREEN}Frontend running on http://localhost:5173 (PID: $FRONTEND_PID)${NC}"

echo ""
echo -e "${YELLOW}======================================"
echo "  AutoAdapt UI is running!"
echo "======================================"
echo -e "Backend:  http://localhost:5000"
echo -e "Frontend: http://localhost:5173"
echo ""
echo "Press Ctrl+C to stop both servers"
echo -e "======================================${NC}"

# Trap Ctrl+C to kill both processes
trap "echo ''; echo 'Stopping servers...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit" INT

# Wait for processes
wait
EOF

chmod +x "$SCRIPT_DIR/start.sh"
echo -e "${GREEN}✓ Start script created${NC}"

echo ""
echo -e "${GREEN}======================================"
echo "  Setup Complete!"
echo "======================================${NC}"
echo ""
echo "To start the application, run:"
echo -e "${BLUE}  ./start.sh${NC}"
echo ""
echo "Or start manually:"
echo -e "${BLUE}  Backend:  cd backend && conda activate autoadapt && python main.py${NC}"
echo -e "${BLUE}  Frontend: cd frontend && npm run dev${NC}"
echo ""
