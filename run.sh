#!/bin/bash

# A script to set up the environment and run the GenAI Content Summarization Platform.

# Exit immediately if a command exits with a non-zero status.
set -e

# --- Configuration ---
VENV_DIR="venv"
REQUIREMENTS_FILE="requirements.txt"
ENV_FILE=".env"
ENV_EXAMPLE_FILE=".env.example"
BACKEND_HOST="0.0.0.0"
BACKEND_PORT="8000"
FRONTEND_PORT="8501"

# --- Helper Functions for logging ---
info() {
    echo "[INFO] $1"
}

warn() {
    echo "[WARN] $1"
}

error() {
    echo "[ERROR] $1"
    exit 1
}

# --- Cleanup function to be called on exit ---
cleanup() {
    info "Shutting down backend server..."
    if [ -n "$BACKEND_PID" ]; then
        kill "$BACKEND_PID"
        info "Backend server stopped."
    fi
    # Deactivate virtual environment if it was sourced
    if command -v deactivate &> /dev/null; then
        deactivate
    fi
    exit 0
}

# Trap script exit (e.g., Ctrl+C) to call the cleanup function
trap cleanup SIGINT SIGTERM

# --- Main Script ---

# 1. Check for Python command
if ! command -v python3 &> /dev/null; then
    if ! command -v python &> /dev/null; then
        error "Python is not installed. Please install Python 3.8 or higher."
    else
        PYTHON_CMD="python"
    fi
else
    PYTHON_CMD="python3"
fi
info "Using Python command: $PYTHON_CMD"

# 2. Set up virtual environment
if [ ! -d "$VENV_DIR" ]; then
    info "Creating virtual environment in '$VENV_DIR'..."
    "$PYTHON_CMD" -m venv "$VENV_DIR"
else
    info "Virtual environment '$VENV_DIR' already exists."
fi

# 3. Activate virtual environment
info "Activating virtual environment..."
source "$VENV_DIR/bin/activate"

# 4. Install/update dependencies
info "Installing/updating dependencies from '$REQUIREMENTS_FILE'..."
pip install -r "$REQUIREMENTS_FILE"

# 5. Check for environment file
if [ ! -f "$ENV_FILE" ]; then
    warn "Environment file '$ENV_FILE' not found."
    if [ -f "$ENV_EXAMPLE_FILE" ]; then
        info "Creating '$ENV_FILE' from '$ENV_EXAMPLE_FILE'."
        cp "$ENV_EXAMPLE_FILE" "$ENV_FILE"
        warn "IMPORTANT: Please open '$ENV_FILE' in your editor and add your API keys (e.g., OPENAI_API_KEY)."
        read -p "Press [Enter] to continue after you have edited the .env file..."
    else
        error "'$ENV_EXAMPLE_FILE' not found. Cannot create '$ENV_FILE'. Please create it manually."
    fi
fi

# 6. Start backend server in the background
info "Starting backend server on http://${BACKEND_HOST}:${BACKEND_PORT}..."
uvicorn backend.main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT" &
BACKEND_PID=$!
info "Backend server started with PID: $BACKEND_PID"

# Give the backend a moment to initialize
sleep 5

# 7. Start frontend server in the foreground
info "Starting Streamlit frontend server..."
info "Access the application at http://localhost:$FRONTEND_PORT"
streamlit run frontend/app.py --server.port=$FRONTEND_PORT --server.address=0.0.0.0

# The script will wait here until the user stops the frontend.
# The 'trap' command at the top will then call the 'cleanup' function.

# Give the backend a moment to initialize
sleep 5

# 7. Start frontend server in the foreground
info "Starting Streamlit frontend server..."
info "Access the application at http://localhost:$FRONTEND_PORT"
streamlit run frontend/app.py --server.port=$FRONTEND_PORT --server.address=0.0.0.0

# The script will wait here until the user stops the frontend.
# The 'trap' command at the top will then call the 'cleanup' function.
