@echo off
cd /d "%~dp0"

start "gRPC CAD Core (:50051)" cmd /k ".\venv\Scripts\python.exe -m grpc_service.server"
start "FastAPI Gateway (:8000)" cmd /k ".\venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000"
start "React Frontend (:5173)" cmd /k "cd frontend && npm.cmd run dev"

echo Started gRPC (:50051), FastAPI (:8000), and Vite (:5173).
echo Open http://localhost:5173 in your browser.
