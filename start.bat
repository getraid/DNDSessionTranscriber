@echo off
REM ─── D&D Session Transcriber – Quick Start (Windows) ───
echo ========================================
echo  D^&D Session Transcriber - Starting...
echo ========================================

REM Check ffmpeg
where ffmpeg >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo ERROR: ffmpeg not found on PATH!
    echo Please install ffmpeg: https://ffmpeg.org/download.html
    pause
    exit /b 1
)

REM Check Python
python --version >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo ERROR: Python not found!
    pause
    exit /b 1
)

REM Setup backend venv if needed
if not exist "backend\venv" (
    echo Creating Python virtual environment...
    cd backend
    python -m venv venv
    call venv\Scripts\activate.bat

    echo Installing PyTorch with CUDA 12.8...
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128

    echo Installing remaining dependencies...
    pip install -r requirements.txt

    echo Installing audio backend...
    pip install soundfile
    cd ..
) else (
    call backend\venv\Scripts\activate.bat
)

REM Build frontend if needed
if not exist "frontend\dist" (
    echo Building frontend...
    cd frontend
    call npm install
    call npm run build
    cd ..
)

REM Start backend
echo Starting server at http://localhost:8000 ...
cd backend
python main.py
