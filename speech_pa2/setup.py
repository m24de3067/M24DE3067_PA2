"""
setup.py  ─  Universal Cross-Platform Setup Script
===================================================
Works on: Windows, macOS, Linux (Ubuntu/Debian/Fedora/Arch/etc.)

Usage:
    python setup.py

What it does:
    1. Detects your OS and architecture
    2. Checks / installs system dependencies (ffmpeg, etc.)
    3. Creates a virtual environment  (pa2_env/)
    4. Installs all Python packages with correct versions per OS
    5. Runs a quick sanity check on all imports
    6. Creates OS-appropriate run scripts
"""

import os
import sys
import json
import shutil
import platform
import subprocess
import textwrap
from pathlib import Path

# ── OS detection ──────────────────────────────────────────────────────────────
OS      = platform.system()          # "Windows" | "Darwin" | "Linux"
ARCH    = platform.machine()         # "x86_64" | "arm64" | "AMD64"
IS_WIN  = OS == "Windows"
IS_MAC  = OS == "Darwin"
IS_LIN  = OS == "Linux"
IS_M1   = IS_MAC and ARCH == "arm64"
PY      = sys.executable

# ── colours ───────────────────────────────────────────────────────────────────
try:
    if IS_WIN:
        import ctypes
        ctypes.windll.kernel32.SetConsoleMode(
            ctypes.windll.kernel32.GetStdHandle(-11), 7)
    G="\033[92m"; Y="\033[93m"; R="\033[91m"
    B="\033[94m"; W="\033[97m"; BO="\033[1m"; RE="\033[0m"
except Exception:
    G=Y=R=B=W=BO=RE=""

def hdr(msg):  print(f"\n{BO}{B}{'='*62}\n  {msg}\n{'='*62}{RE}")
def ok(msg):   print(f"  {G}[OK]  {msg}{RE}")
def warn(msg): print(f"  {Y}[!!]  {msg}{RE}")
def err(msg):  print(f"  {R}[XX]  {msg}{RE}")
def info(msg): print(f"  {W}[>>]  {msg}{RE}")

def run(cmd, check=False, capture=True, shell=None):
    """Run a shell command. Returns (returncode, stdout)."""
    if shell is None:
        shell = IS_WIN
    r = subprocess.run(
        cmd, shell=shell,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    out = r.stdout.decode(errors="ignore").strip() if capture and r.stdout else ""
    return r.returncode, out

def pip(pkgs: str, quiet=True):
    """Install pip packages inside the current interpreter."""
    q = ["-q"] if quiet else []
    return subprocess.call([PY, "-m", "pip", "install"] + pkgs.split() + q)

def cmd_exists(cmd: str) -> bool:
    return shutil.which(cmd) is not None

# ═══════════════════════════════════════════════════════════════════════════════
# 1. SYSTEM INFO
# ═══════════════════════════════════════════════════════════════════════════════

def show_system_info():
    hdr("System Information")
    info(f"OS           : {OS} {platform.release()}")
    info(f"Architecture : {ARCH}  {'(Apple Silicon)' if IS_M1 else ''}")
    info(f"Python       : {platform.python_version()}  ({PY})")
    info(f"Working dir  : {os.getcwd()}")

    # Python version gate
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 9):
        err(f"Python 3.9+ required — you have {major}.{minor}")
        if IS_WIN:
            err("Download from: https://www.python.org/downloads/")
        elif IS_MAC:
            err("Run: brew install python@3.10")
        else:
            err("Run: sudo apt install python3.10  (or equivalent)")
        sys.exit(1)
    ok(f"Python {major}.{minor} — OK")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. FFMPEG
# ═══════════════════════════════════════════════════════════════════════════════

def install_ffmpeg():
    hdr("ffmpeg Installation")

    if cmd_exists("ffmpeg"):
        rc, ver = run("ffmpeg -version")
        first_line = ver.split("\n")[0] if ver else "unknown"
        ok(f"ffmpeg already installed — {first_line}")
        return

    info("ffmpeg not found. Installing...")

    if IS_WIN:
        # Try winget first
        rc, _ = run("winget install --id Gyan.FFmpeg -e --silent", capture=False)
        if rc != 0 or not cmd_exists("ffmpeg"):
            err("Automatic ffmpeg install failed on Windows.")
            print(f"""
  {Y}Manual install:
  ─────────────────────────────────────────────────────────
  1. Download: https://www.gyan.dev/ffmpeg/builds/
     File: ffmpeg-release-essentials.zip
  2. Extract → rename folder to 'ffmpeg' → move to C:\\ffmpeg
  3. Add C:\\ffmpeg\\bin to System PATH:
       Windows key → "environment variables"
       → System Variables → Path → Edit → New → C:\\ffmpeg\\bin
  4. Open a NEW terminal and re-run this script.{RE}
""")
            input("  Press Enter after installing ffmpeg...")
            if not cmd_exists("ffmpeg"):
                err("ffmpeg still not found. Exiting.")
                sys.exit(1)

    elif IS_MAC:
        if cmd_exists("brew"):
            info("Installing ffmpeg via Homebrew...")
            subprocess.call(["brew", "install", "ffmpeg"])
        else:
            err("Homebrew not found. Install it first:")
            err('  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"')
            err("Then re-run: python setup.py")
            sys.exit(1)

    elif IS_LIN:
        # Detect package manager
        for mgr, cmd in [
            ("apt-get", "sudo apt-get install -y ffmpeg"),
            ("dnf",     "sudo dnf install -y ffmpeg"),
            ("pacman",  "sudo pacman -S --noconfirm ffmpeg"),
            ("zypper",  "sudo zypper install -y ffmpeg"),
            ("yum",     "sudo yum install -y ffmpeg"),
        ]:
            if cmd_exists(mgr):
                info(f"Installing ffmpeg via {mgr}...")
                rc, _ = run(cmd, capture=False)
                if rc == 0:
                    break
                else:
                    warn(f"{mgr} install failed, trying next...")

    if cmd_exists("ffmpeg"):
        ok("ffmpeg installed successfully")
    else:
        warn("Could not install ffmpeg automatically.")
        warn("Please install it manually and re-run setup.py")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. YT-DLP
# ═══════════════════════════════════════════════════════════════════════════════

def install_ytdlp():
    hdr("yt-dlp Installation")
    if cmd_exists("yt-dlp"):
        ok("yt-dlp already installed")
        # Update it to latest to avoid YouTube breakage
        info("Updating yt-dlp to latest...")
        pip("yt-dlp -U")
    else:
        info("Installing yt-dlp...")
        pip("yt-dlp")
    ok("yt-dlp ready")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. VIRTUAL ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════════

def setup_venv():
    hdr("Python Virtual Environment")

    venv_dir = Path("pa2_env")
    if venv_dir.exists():
        ok("pa2_env/ already exists")
    else:
        info("Creating virtual environment pa2_env/ ...")
        rc = subprocess.call([PY, "-m", "venv", "pa2_env"])
        if rc != 0:
            err("Failed to create venv. Trying: pip install virtualenv")
            pip("virtualenv")
            subprocess.call([PY, "-m", "virtualenv", "pa2_env"])
        ok("pa2_env/ created")

    # Print activation instructions
    if IS_WIN:
        activate = r"pa2_env\Scripts\activate"
    else:
        activate = "source pa2_env/bin/activate"

    print(f"\n  {Y}NOTE: The virtual environment is created but NOT activated")
    print(f"  in this script (Python cannot activate its own shell).")
    print(f"  The run scripts (RUN_PA2.bat / RUN_PA2.sh) handle this.")
    print(f"  To activate manually:  {activate}{RE}\n")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PYTHON PACKAGES
# ═══════════════════════════════════════════════════════════════════════════════

def get_pytorch_cmd() -> str:
    """Return the correct pip install string for PyTorch based on OS/arch/GPU."""
    if IS_MAC:
        if IS_M1:
            # MPS backend (Apple Silicon) — standard pip works
            return "torch torchaudio"
        else:
            return "torch torchaudio"

    if IS_WIN or IS_LIN:
        # Check for NVIDIA GPU
        has_gpu = cmd_exists("nvidia-smi") and run("nvidia-smi")[0] == 0
        if has_gpu:
            rc, nv_out = run("nvidia-smi")
            cuda_ver = ""
            for line in nv_out.split("\n"):
                if "CUDA Version" in line:
                    import re
                    m = re.search(r"CUDA Version:\s*([\d.]+)", line)
                    if m:
                        cuda_ver = m.group(1)
                        break
            major = int(cuda_ver.split(".")[0]) if cuda_ver else 0
            if major >= 12:
                info("NVIDIA GPU with CUDA 12+ detected")
                return "torch torchaudio --index-url https://download.pytorch.org/whl/cu121"
            elif major >= 11:
                info("NVIDIA GPU with CUDA 11 detected")
                return "torch torchaudio --index-url https://download.pytorch.org/whl/cu118"
            else:
                info("NVIDIA GPU detected (CUDA version unclear) — using cu121")
                return "torch torchaudio --index-url https://download.pytorch.org/whl/cu121"
        else:
            info("No NVIDIA GPU found — using CPU PyTorch")
            return "torch torchaudio --index-url https://download.pytorch.org/whl/cpu"

    return "torch torchaudio"   # fallback

def install_packages():
    hdr("Python Package Installation")

    # Upgrade pip first
    info("Upgrading pip...")
    pip("--upgrade pip")

    # PyTorch
    pt_cmd = get_pytorch_cmd()
    info(f"Installing PyTorch:  pip install {pt_cmd}")
    rc = pip(pt_cmd, quiet=False)
    if rc != 0:
        warn("PyTorch install failed with GPU index. Falling back to CPU...")
        pip("torch torchaudio --index-url https://download.pytorch.org/whl/cpu")
    ok("PyTorch installed")

    # Core required packages
    core = [
        ("transformers>=4.40.0", "transformers"),
        ("accelerate",           "accelerate"),
        ("numpy",                "numpy"),
        ("scipy",                "scipy"),
        ("jiwer",                "jiwer"),
        ("soundfile",            "soundfile"),
        ("scikit-learn",         "scikit-learn"),
        ("librosa",              "librosa"),
        ("reportlab",            "reportlab"),
        ("yt-dlp",               "yt-dlp"),
        ("sounddevice",          "sounddevice"),
    ]

    print()
    info("Installing core packages...")
    for pkg, label in core:
        rc = pip(pkg)
        if rc == 0:
            ok(f"{label}")
        else:
            err(f"FAILED: {label}  →  pip install {pkg}")
            err("Please install manually and re-run setup.py")
            sys.exit(1)

    # Optional packages
    optional = [
        ("deepfilternet", "deepfilternet (Task 1.3 denoising)"),
        ("speechbrain",   "speechbrain  (Task 3.1 ECAPA-TDNN embedding)"),
        ("crepe",         "crepe        (Task 3.2 neural F0 extraction)"),
        ("epitran",       "epitran      (Task 2.1 G2P IPA conversion)"),
    ]

    print()
    info("Installing optional packages...")
    for pkg, label in optional:
        rc = pip(pkg)
        if rc == 0:
            ok(f"{label}")
        else:
            warn(f"{label} — skipped (fallback will be used)")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. SANITY CHECK
# ═══════════════════════════════════════════════════════════════════════════════

REQUIRED_IMPORTS = [
    ("torch",          "PyTorch"),
    ("torchaudio",     "torchaudio"),
    ("transformers",   "Transformers"),
    ("numpy",          "NumPy"),
    ("scipy",          "SciPy"),
    ("jiwer",          "jiwer (WER)"),
    ("soundfile",      "soundfile"),
    ("sklearn",        "scikit-learn"),
    ("reportlab",      "reportlab"),
]

OPTIONAL_IMPORTS = [
    ("df",             "DeepFilterNet"),
    ("speechbrain",    "SpeechBrain"),
    ("crepe",          "CREPE"),
    ("epitran",        "Epitran"),
    ("librosa",        "librosa"),
    ("sounddevice",    "sounddevice"),
]

def sanity_check():
    hdr("Import Sanity Check")

    all_ok = True
    for mod, name in REQUIRED_IMPORTS:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            ok(f"{name:<20} v{ver}")
        except ImportError:
            err(f"{name:<20} MISSING  →  pip install {mod}")
            all_ok = False

    print()
    for mod, name in OPTIONAL_IMPORTS:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            ok(f"{name:<20} v{ver}  (optional)")
        except ImportError:
            warn(f"{name:<20} not installed  (optional — fallback will be used)")

    print()
    if not all_ok:
        err("Some required packages are missing.")
        err("Try running:  pip install -r requirements.txt")
        sys.exit(1)

    # Quick torch test
    try:
        import torch, torchaudio
        t = torch.zeros(3)
        ok(f"torch.zeros test passed  (CUDA available: {torch.cuda.is_available()})")
        if IS_MAC and IS_M1:
            ok(f"MPS (Apple Silicon) available: {torch.backends.mps.is_available()}")
    except Exception as e:
        err(f"PyTorch basic test failed: {e}")
        sys.exit(1)

# ═══════════════════════════════════════════════════════════════════════════════
# 7. CREATE OS-SPECIFIC RUN SCRIPTS
# ═══════════════════════════════════════════════════════════════════════════════

def create_run_scripts():
    hdr("Creating Run Scripts")

    if IS_WIN:
        # RUN_PA2.bat
        bat = textwrap.dedent(r"""
            @echo off
            title PA2 Pipeline
            color 0B
            echo.
            echo  Activating virtual environment...
            call pa2_env\Scripts\activate.bat
            echo  Running pipeline...
            echo.
            python RUN_ME.py %*
            echo.
            pause
        """).strip()
        with open("RUN_PA2.bat", "w") as f:
            f.write(bat)
        ok("RUN_PA2.bat created  →  double-click to run")

        # Quick shortcut hints
        ps1 = textwrap.dedent(r"""
            # PowerShell helper — run from the PA2 folder
            # Usage: .\run.ps1 [--skip_download] [--skip_record] [--skip_train]
            & .\pa2_env\Scripts\Activate.ps1
            python RUN_ME.py $args
        """).strip()
        with open("run.ps1", "w") as f:
            f.write(ps1)
        ok("run.ps1 created  →  for PowerShell users")

    else:
        # Unix shell script (Mac + Linux)
        sh = textwrap.dedent(f"""
            #!/bin/bash
            # Run PA2 pipeline
            # Usage: bash RUN_PA2.sh [--skip_download] [--skip_record] [--skip_train]
            SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
            cd "$SCRIPT_DIR"
            source pa2_env/bin/activate
            python RUN_ME.py "$@"
        """).strip()
        with open("RUN_PA2.sh", "w") as f:
            f.write(sh)
        os.chmod("RUN_PA2.sh", 0o755)
        ok("RUN_PA2.sh created  →  bash RUN_PA2.sh")

    ok("Run scripts ready")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary():
    hdr("Setup Complete!")

    if IS_WIN:
        run_cmd = "RUN_PA2.bat  (double-click)  OR  python RUN_ME.py"
        activate_cmd = r"pa2_env\Scripts\activate"
        zip_cmd = textwrap.dedent(r"""
            Compress-Archive -Force `
              -Path pipeline.py,part*.py,train_lid.py,requirements.txt,README.md,`
                    Implementation_Note.pdf,data,checkpoints,outputs,`
                    original_segment.wav,student_voice_ref.wav `
              -DestinationPath YourRollNo_PA2.zip
        """).strip()
    elif IS_MAC:
        run_cmd = "bash RUN_PA2.sh"
        activate_cmd = "source pa2_env/bin/activate"
        zip_cmd = textwrap.dedent("""
            zip -r YourRollNo_PA2.zip pipeline.py part*.py train_lid.py \\
              requirements.txt README.md Implementation_Note.pdf \\
              data/ checkpoints/ outputs/ \\
              original_segment.wav student_voice_ref.wav
        """).strip()
    else:
        run_cmd = "bash RUN_PA2.sh"
        activate_cmd = "source pa2_env/bin/activate"
        zip_cmd = textwrap.dedent("""
            zip -r YourRollNo_PA2.zip pipeline.py part*.py train_lid.py \\
              requirements.txt README.md Implementation_Note.pdf \\
              data/ checkpoints/ outputs/ \\
              original_segment.wav student_voice_ref.wav
        """).strip()

    print(f"""
  {G}{BO}Everything is ready!{RE}

  {W}NEXT STEP — Run the pipeline:{RE}
    {BO}{run_cmd}{RE}

  {W}Skip flags (for re-runs):{RE}
    --skip_download   already have original_segment.wav
    --skip_record     already have student_voice_ref.wav
    --skip_train      already have checkpoints/lid_model.pt

  {W}Activate venv manually (optional):{RE}
    {activate_cmd}

  {W}Create submission ZIP (after pipeline finishes):{RE}
    {zip_cmd}
""")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"""
{BO}{B}
  ╔══════════════════════════════════════════════════════════╗
  ║   Speech Understanding PA2                              ║
  ║   Universal Setup Script  (Windows / macOS / Linux)     ║
  ╚══════════════════════════════════════════════════════════╝
{RE}""")

    show_system_info()
    install_ffmpeg()
    install_ytdlp()
    setup_venv()
    install_packages()
    sanity_check()
    create_run_scripts()
    print_summary()

    if IS_WIN:
        input("  Press Enter to exit...")

if __name__ == "__main__":
    main()
