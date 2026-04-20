@echo off
:: ============================================================
:: Speech Understanding PA2 - Windows Setup Script
:: Double-click this file OR run from Command Prompt
:: ============================================================

title PA2 Windows Setup
color 0A

echo.
echo ============================================================
echo   Speech Understanding PA2 - Windows Environment Setup
echo ============================================================
echo.

:: ── STEP 1: Check if Python is installed ────────────────────
echo [STEP 1/7] Checking Python...
python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo.
    echo   ERROR: Python not found!
    echo.
    echo   Please install Python 3.10 from:
    echo   https://www.python.org/downloads/
    echo.
    echo   IMPORTANT: During install, CHECK the box that says
    echo   "Add Python to PATH"
    echo.
    pause
    start https://www.python.org/downloads/
    exit /b 1
)
python --version
echo   Python found - OK
echo.

:: ── STEP 2: Check pip ───────────────────────────────────────
echo [STEP 2/7] Checking pip...
pip --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo   Installing pip...
    python -m ensurepip --upgrade
)
echo   pip found - OK
echo.

:: ── STEP 3: Upgrade pip ─────────────────────────────────────
echo [STEP 3/7] Upgrading pip...
python -m pip install --upgrade pip
echo.

:: ── STEP 4: Create virtual environment ──────────────────────
echo [STEP 4/7] Creating virtual environment (pa2_env)...
IF EXIST pa2_env (
    echo   pa2_env already exists - skipping
) ELSE (
    python -m venv pa2_env
    echo   Virtual environment created - OK
)
echo.

:: ── STEP 5: Activate venv ───────────────────────────────────
echo [STEP 5/7] Activating virtual environment...
call pa2_env\Scripts\activate.bat
echo   Activated - OK
echo.

:: ── STEP 6: Install Python packages ─────────────────────────
echo [STEP 6/7] Installing Python packages (this takes 5-10 minutes)...
echo.

echo   Installing PyTorch (CPU version)...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

echo.
echo   Installing core packages...
pip install transformers>=4.40.0
pip install accelerate
pip install numpy scipy
pip install jiwer
pip install soundfile
pip install scikit-learn
pip install librosa
pip install reportlab
pip install yt-dlp
pip install sounddevice

echo.
echo   Installing optional packages (some may fail - that is OK)...
pip install deepfilternet
pip install speechbrain
pip install crepe
pip install epitran

echo.
echo   All packages installed - OK
echo.

:: ── STEP 7: Check ffmpeg ─────────────────────────────────────
echo [STEP 7/7] Checking ffmpeg...
ffmpeg -version >nul 2>&1
IF ERRORLEVEL 1 (
    echo.
    echo   ffmpeg NOT found. Installing via winget...
    winget install ffmpeg >nul 2>&1
    IF ERRORLEVEL 1 (
        echo.
        echo   ============================================================
        echo   ACTION REQUIRED: Install ffmpeg manually
        echo   ============================================================
        echo.
        echo   1. Go to: https://www.gyan.dev/ffmpeg/builds/
        echo   2. Download: ffmpeg-release-essentials.zip
        echo   3. Extract it to: C:\ffmpeg
        echo   4. Add C:\ffmpeg\bin to your System PATH:
        echo      - Search "environment variables" in Windows search
        echo      - Click "Environment Variables"
        echo      - Under System Variables, find "Path", click Edit
        echo      - Click New, type: C:\ffmpeg\bin
        echo      - Click OK on all windows
        echo   5. Restart this script
        echo.
        pause
        start https://www.gyan.dev/ffmpeg/builds/
        exit /b 1
    )
) ELSE (
    echo   ffmpeg found - OK
)
echo.

:: ── DONE ─────────────────────────────────────────────────────
echo ============================================================
echo   Setup Complete!
echo ============================================================
echo.
echo   Next step: Run the assignment using:
echo.
echo     pa2_env\Scripts\activate
echo     python RUN_ME.py
echo.
echo   Or just double-click:  RUN_PA2.bat
echo.

:: Create the run batch file
echo @echo off > RUN_PA2.bat
echo title PA2 Pipeline Runner >> RUN_PA2.bat
echo color 0B >> RUN_PA2.bat
echo call pa2_env\Scripts\activate.bat >> RUN_PA2.bat
echo echo. >> RUN_PA2.bat
echo echo Virtual environment activated. >> RUN_PA2.bat
echo echo. >> RUN_PA2.bat
echo python RUN_ME.py %* >> RUN_PA2.bat
echo pause >> RUN_PA2.bat

echo   (RUN_PA2.bat created for easy access)
echo.
pause
