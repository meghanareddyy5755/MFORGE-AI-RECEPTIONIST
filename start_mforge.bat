@echo off
setlocal
cd /d "%~dp0"

echo Starting M-Forge AI Receptionist V5...

netstat -ano | findstr /R ":20128 .*LISTENING" >nul 2>&1
if errorlevel 1 (
    echo [1/3] Launching M-Forge OmniRoute on port 20128...
    start "M-Forge OmniRoute" cmd /k "omniroute"
) else (
    echo [1/3] OmniRoute already listening on port 20128.
)

netstat -ano | findstr /R ":8000 .*LISTENING" >nul 2>&1
if errorlevel 1 (
    echo [2/3] Launching M-Forge FastAPI Backend on port 8000...
    start "M-Forge Backend" cmd /k ".\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000"
) else (
    echo [2/3] Backend already listening on port 8000.
)

netstat -ano | findstr /R ":8501 .*LISTENING" >nul 2>&1
if errorlevel 1 (
    echo [3/3] Launching M-Forge Streamlit Frontend on port 8501...
    start "M-Forge Frontend" cmd /k ".\.venv\Scripts\python.exe -m streamlit run frontend/app.py"
) else (
    echo [3/3] Frontend already listening on port 8501.
)

timeout /t 4 /nobreak >nul
start "" "http://localhost:8501"
endlocal
