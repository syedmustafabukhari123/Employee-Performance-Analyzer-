@echo off
setlocal
cd /d "%~dp0backend"

if not exist "models\metadata.json" (
    echo Training PCA and K-Means models...
    python -m app.ml.train
    if errorlevel 1 (
        echo Training failed. Check that Python dependencies are installed.
        pause
        exit /b 1
    )
)

echo Starting API on http://127.0.0.1:8003
start "Employee Analysis API" /b python -m uvicorn app.main:app --host 127.0.0.1 --port 8003 --reload

cd /d "%~dp0frontend"
echo Starting dashboard on http://127.0.0.1:8004
start "Employee Analysis Dashboard" /b python -m http.server 8004
start "" http://127.0.0.1:8004
pause
