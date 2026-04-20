"""
RUN_ME.py - Complete PA2 Setup & Execution (Windows / macOS / Linux)
=====================================================================
Run:  python RUN_ME.py

Flags:
  --skip_download   skip YouTube download (use existing original_segment.wav)
  --skip_train      skip LID training    (use existing checkpoints/lid_model.pt)
  --skip_record     skip voice recording (use existing student_voice_ref.wav)
  --target_lrl      santhali (default)
  --denoise         spectral_subtraction (default) | deepfilternet
  --lid_epochs      50 (default)

Fixes vs previous version:
  - ffmpeg PATH detection uses shutil.which + Windows fallback paths
  - deepfilternet skipped gracefully when Rust not installed
  - crepe fixed for Python 3.13 (setuptools/pkg_resources issue)
  - All subprocess calls use shell=True on Windows
"""

import os
import sys
import time
import json
import shutil
import platform
import subprocess
import argparse

IS_WINDOWS = platform.system() == "Windows"
IS_MAC     = platform.system() == "Darwin"
IS_LINUX   = platform.system() == "Linux"

# ── colours ───────────────────────────────────────────────────────────────────
try:
    if IS_WINDOWS:
        import ctypes
        ctypes.windll.kernel32.SetConsoleMode(
            ctypes.windll.kernel32.GetStdHandle(-11), 7)
    G="\033[92m"; Y="\033[93m"; R="\033[91m"
    B="\033[94m"; W="\033[97m"; BO="\033[1m"; RE="\033[0m"
except Exception:
    G=Y=R=B=W=BO=RE=""

def hdr(msg):  print(f"\n{BO}{B}{'='*60}\n  {msg}\n{'='*60}{RE}")
def ok(msg):   print(f"  {G}[OK]  {msg}{RE}")
def warn(msg): print(f"  {Y}[!!]  {msg}{RE}")
def err(msg):  print(f"  {R}[XX]  {msg}{RE}")
def info(msg): print(f"  {W}[>>]  {msg}{RE}")


# ── tool discovery (fixes the ffmpeg-in-subprocess PATH issue) ────────────────

def find_tool(name: str):
    """Find a CLI tool using shutil.which + Windows-specific fallback paths."""
    path = shutil.which(name)
    if path:
        return path
    if IS_WINDOWS:
        exe = name + ".exe"
        # Common manual install locations
        candidates = [
            rf"C:\ffmpeg\bin\{exe}",
            rf"C:\Program Files\ffmpeg\bin\{exe}",
            rf"C:\Program Files (x86)\ffmpeg\bin\{exe}",
            rf"C:\tools\ffmpeg\bin\{exe}",
        ]
        # WinGet install location
        local_app = os.environ.get("LOCALAPPDATA", "")
        winget_pkg = os.path.join(local_app, "Microsoft", "WinGet", "Packages")
        if os.path.isdir(winget_pkg):
            for folder in os.listdir(winget_pkg):
                if "ffmpeg" in folder.lower() or "gyan" in folder.lower():
                    for sub in ["", "ffmpeg-7.1-essentials_build",
                                "ffmpeg-7.0-essentials_build",
                                "ffmpeg-6.1-essentials_build"]:
                        p = os.path.join(winget_pkg, folder, sub, "bin", exe)
                        candidates.append(p)
        for c in candidates:
            if os.path.isfile(c):
                return c
    return None


def run_subprocess(args: list, capture=True, check=False):
    """Cross-platform subprocess runner. Uses full paths + shell=True on Windows."""
    if IS_WINDOWS:
        # Resolve tool names to full paths so the venv subprocess can find them
        resolved = []
        for a in args:
            if a in ("ffmpeg", "yt-dlp", "ffprobe") and os.path.sep not in str(a):
                full = find_tool(a)
                resolved.append(full if full else a)
            else:
                resolved.append(a)
        cmd = subprocess.list2cmdline(resolved)
        r = subprocess.run(cmd, shell=True,
                           stdout=subprocess.PIPE if capture else None,
                           stderr=subprocess.PIPE if capture else None)
    else:
        r = subprocess.run(args,
                           stdout=subprocess.PIPE if capture else None,
                           stderr=subprocess.PIPE if capture else None)
    out = r.stdout.decode(errors="ignore").strip() if capture and r.stdout else ""
    return r.returncode, out


def pip_install(packages: str, quiet=True) -> bool:
    """Install pip packages into the current Python environment."""
    args = [sys.executable, "-m", "pip", "install"] + packages.split()
    if quiet:
        args.append("-q")
    rc = subprocess.call(args)
    return rc == 0


def try_import(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--skip_download", action="store_true")
    p.add_argument("--skip_train",    action="store_true")
    p.add_argument("--skip_record",   action="store_true")
    p.add_argument("--target_lrl",    default="santhali")
    p.add_argument("--denoise",       default="spectral_subtraction",
                   choices=["deepfilternet", "spectral_subtraction"])
    p.add_argument("--lid_epochs",    type=int, default=50)
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 0 — DEPENDENCIES
# ═══════════════════════════════════════════════════════════════════════════════

# Packages where the import name differs from pip name
IMPORT_TO_PIP = {
    "sklearn":     "scikit-learn",
    "sounddevice": "sounddevice",
    "speechbrain": "speechbrain",
    "df":          "deepfilternet",
    "crepe":       "crepe",
    "epitran":     "epitran",
    "librosa":     "librosa",
    "reportlab":   "reportlab",
}

def _pip_name(import_name: str) -> str:
    return IMPORT_TO_PIP.get(import_name, import_name)


def install_deepfilternet() -> bool:
    """
    deepfilternet requires Rust + Cargo to build.
    We try to install Rust first, then the package.
    If Rust is missing and can't be installed, we skip gracefully.
    """
    # Check if Rust/Cargo is available
    rc, _ = run_subprocess(["cargo", "--version"])
    if rc != 0:
        # Try installing Rust via rustup (non-interactive)
        info("deepfilternet needs Rust. Trying to install Rust toolchain...")
        if IS_WINDOWS:
            # Download and run rustup-init.exe silently
            rustup_url = "https://win.rustup.rs/x86_64"
            rustup_exe = os.path.join(os.environ.get("TEMP", "."), "rustup-init.exe")
            dl_rc = subprocess.call(
                f'powershell -Command "Invoke-WebRequest -Uri {rustup_url} '
                f'-OutFile {rustup_exe}"',
                shell=True
            )
            if dl_rc == 0 and os.path.exists(rustup_exe):
                subprocess.call(f'"{rustup_exe}" -y --no-modify-path', shell=True)
                # Reload PATH to include cargo
                cargo_bin = os.path.join(os.environ.get("USERPROFILE", ""), ".cargo", "bin")
                if os.path.isdir(cargo_bin):
                    os.environ["PATH"] = cargo_bin + os.pathsep + os.environ.get("PATH", "")
        else:
            subprocess.call(
                'curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y',
                shell=True
            )
            cargo_bin = os.path.expanduser("~/.cargo/bin")
            if os.path.isdir(cargo_bin):
                os.environ["PATH"] = cargo_bin + os.pathsep + os.environ.get("PATH", "")

    # Now try installing deepfilternet
    rc2, _ = run_subprocess(["cargo", "--version"])
    if rc2 != 0:
        warn("Rust/Cargo not available — deepfilternet skipped (spectral_subtraction will be used instead)")
        return False

    # deepfilternet 0.5.6 requires packaging<24.0 but modern pip ships 24+.
    # Strategy 1: pin packaging down temporarily, install, then restore
    info("Pinning packaging==23.2 to satisfy deepfilternet constraint...")
    subprocess.call([sys.executable, "-m", "pip", "install",
                     "packaging==23.2", "-q"])
    rc1 = subprocess.call([sys.executable, "-m", "pip", "install",
                           "deepfilternet", "-q"])
    # Restore packaging to latest so nothing else breaks
    subprocess.call([sys.executable, "-m", "pip", "install",
                     "packaging", "--upgrade", "-q"])
    if rc1 == 0:
        return True

    # Strategy 2: install with --no-deps (bypass all version checks entirely)
    info("Trying deepfilternet --no-deps ...")
    rc2 = subprocess.call([sys.executable, "-m", "pip", "install",
                           "deepfilternet", "--no-deps", "-q"])
    if rc2 == 0:
        # Install runtime deps separately (no packaging pin applied here)
        for dep in ["einops", "julius", "librosa", "loguru",
                    "numpy", "torch", "torchaudio"]:
            subprocess.call([sys.executable, "-m", "pip", "install", dep, "-q"])
        return True

    # Strategy 3: give up gracefully — spectral_subtraction will be used
    return False


def install_crepe_py313() -> bool:
    """
    crepe fails on Python 3.12+ because its setup.py uses pkg_resources which
    was removed from stdlib. The catch: pip builds in an ISOLATED environment,
    so even if we install setuptools into our venv, the isolated build env
    does not see it.

    Fix: --no-build-isolation tells pip to reuse our venv site-packages
    (which includes setuptools) instead of a fresh isolated env.
    """
    major, minor = sys.version_info[:2]
    if (major, minor) >= (3, 12):
        info("Python 3.12/3.13 fix: installing build deps then crepe --no-build-isolation...")
        # Step 1: ensure setuptools (pkg_resources) is in our venv
        subprocess.call([sys.executable, "-m", "pip", "install",
                         "setuptools", "wheel", "-q"])
        # Step 2: install crepe runtime deps first
        subprocess.call([sys.executable, "-m", "pip", "install",
                         "numpy", "resampy", "h5py", "-q"])
        # Step 3: install crepe bypassing isolated build so our setuptools is used
        rc = subprocess.call([sys.executable, "-m", "pip", "install",
                              "crepe", "--no-build-isolation", "-q"])
        return rc == 0
    return pip_install("crepe")


def phase0():
    hdr("PHASE 0 — Installing Dependencies")

    # Python version
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 9):
        err(f"Python 3.9+ required. You have {major}.{minor}")
        sys.exit(1)
    ok(f"Python {major}.{minor}")

    # ffmpeg — use find_tool not just shutil.which
    ffmpeg_path = find_tool("ffmpeg")
    if ffmpeg_path:
        ok(f"ffmpeg found: {ffmpeg_path}")
    else:
        err("ffmpeg NOT found in PATH or common locations.")
        if IS_WINDOWS:
            print(f"""
  {Y}Install ffmpeg on Windows:
  ────────────────────────────────────────────────────────
  OPTION 1 (easiest) — winget:
    Open Command Prompt as Administrator and run:
      winget install --id Gyan.FFmpeg -e

  OPTION 2 — manual:
    1. Download: https://www.gyan.dev/ffmpeg/builds/
       File: ffmpeg-release-essentials.zip
    2. Extract -> rename folder to 'ffmpeg' -> move to C:\\ffmpeg
    3. Add C:\\ffmpeg\\bin to System PATH:
         Windows key -> "environment variables"
         -> System Variables -> Path -> Edit -> New
         -> Type: C:\\ffmpeg\\bin -> OK -> OK -> OK
    4. Close this window, open a NEW Command Prompt, re-run.

  After installing, close this window and re-run RUN_ME.py{RE}
""")
        elif IS_MAC:
            print(f"  {Y}Run:  brew install ffmpeg{RE}")
        else:
            print(f"  {Y}Run:  sudo apt install ffmpeg   (or dnf/pacman equivalent){RE}")
        input("  Press Enter after installing ffmpeg...")
        ffmpeg_path = find_tool("ffmpeg")
        if not ffmpeg_path:
            err("ffmpeg still not found. Please install it and re-run.")
            sys.exit(1)
        ok(f"ffmpeg found after install: {ffmpeg_path}")

    # yt-dlp
    rc, _ = run_subprocess(["yt-dlp", "--version"])
    if rc != 0:
        info("Installing yt-dlp...")
        pip_install("yt-dlp")
    ok("yt-dlp ready")

    # ── Required packages ──────────────────────────────────────────────────────
    # Fix torchaudio torchcodec issue: force soundfile backend
    info("Ensuring torchaudio soundfile backend is available...")
    subprocess.call([sys.executable, "-m", "pip", "install", "soundfile", "pysoundfile", "-q"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    required = [
        ("torch",        "torch torchaudio --index-url https://download.pytorch.org/whl/cpu"),
        ("transformers", "transformers>=4.40.0"),
        ("numpy",        "numpy"),
        ("scipy",        "scipy"),
        ("jiwer",        "jiwer"),
        ("soundfile",    "soundfile"),
        ("sklearn",      "scikit-learn"),
        ("accelerate",   "accelerate"),
        ("librosa",      "librosa"),
        ("reportlab",    "reportlab"),
        ("sounddevice",  "sounddevice"),
    ]

    print()
    for imp, pkg in required:
        if try_import(imp):
            ok(f"{imp} already installed")
        else:
            info(f"Installing {pkg} ...")
            if not pip_install(pkg):
                err(f"FAILED to install {pkg}")
                err(f"  Run manually:  pip install {pkg}")
                sys.exit(1)
            ok(f"{imp} installed")

    # ── Optional packages (handled individually) ───────────────────────────────
    print()
    info("Installing optional packages...")

    # 1. deepfilternet  (needs Rust)
    if try_import("df"):
        ok("deepfilternet already installed")
    else:
        if install_deepfilternet():
            ok("deepfilternet installed")
        else:
            warn("deepfilternet skipped — spectral_subtraction will be used (Task 1.3)")

    # 2. speechbrain
    if try_import("speechbrain"):
        ok("speechbrain already installed")
    else:
        info("Installing speechbrain (optional)...")
        if pip_install("speechbrain"):
            ok("speechbrain installed")
        else:
            warn("speechbrain skipped — built-in x-vector will be used (Task 3.1)")

    # 3. crepe  (Python 3.13 fix)
    if try_import("crepe"):
        ok("crepe already installed")
    else:
        info("Installing crepe (optional, Python 3.13 fix applied)...")
        if install_crepe_py313():
            ok("crepe installed")
        else:
            warn("crepe skipped — autocorrelation F0 fallback will be used (Task 3.2)")

    # 4. epitran
    if try_import("epitran"):
        ok("epitran already installed")
    else:
        info("Installing epitran (optional)...")
        if pip_install("epitran"):
            ok("epitran installed")
        else:
            warn("epitran skipped — rule-based G2P fallback will be used (Task 2.1)")

    ok("All dependencies ready")


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — DOWNLOAD DATASET
# ═══════════════════════════════════════════════════════════════════════════════

def _do_download():
    """Run download_dataset.py and verify output."""
    info("Running download_dataset.py ...")
    rc = subprocess.call([sys.executable, "download_dataset.py"])
    if rc != 0 or not os.path.exists("original_segment.wav"):
        err("Download failed. Possible fixes:")
        err("  1. Check internet connection")
        err("  2. Run:  pip install -U yt-dlp")
        err("  3. Verify ffmpeg is in PATH (found: " + str(find_tool("ffmpeg")) + ")")
        print(f"""
  {Y}Manual alternative:
  ───────────────────────────────────────────────────────────
  If automatic download keeps failing, download manually:

  1. Open: https://youtu.be/ZPUtA3W-7_I
  2. Use any YouTube downloader (e.g. https://yt-dn.com)
     OR install yt-dlp and run:
       yt-dlp -x --audio-format wav -o full_lecture.wav https://youtu.be/ZPUtA3W-7_I
  3. Then cut 10 minutes from 2h20m using ffmpeg:
       ffmpeg -i full_lecture.wav -ss 8400 -t 600 -ac 1 -ar 16000 original_segment.wav
  4. Place original_segment.wav in this folder and re-run:
       python RUN_ME.py --skip_download --skip_record --skip_train{RE}
""")
        sys.exit(1)
    size_mb = os.path.getsize("original_segment.wav") / 1e6
    ok(f"original_segment.wav ready — {size_mb:.1f} MB, 10 min, 16kHz mono")


def phase1(skip: bool):
    hdr("PHASE 1 — Download Lecture Segment from YouTube")
    info("URL    : https://youtu.be/ZPUtA3W-7_I")
    info("Window : 2h20m to 2h54m  (professor's instruction)")
    info("Extract: 10 minutes starting at 2h20m00s")

    # Check if file already exists with valid size
    if os.path.exists("original_segment.wav"):
        size_mb = os.path.getsize("original_segment.wav") / 1e6
        if size_mb > 1.0:
            ok(f"original_segment.wav already exists ({size_mb:.1f} MB) — skipping download")
            return

    if skip:
        # --skip_download was passed but file is missing — ask user what to do
        warn("--skip_download was set but original_segment.wav is NOT found!")
        print(f"""
  {Y}You used --skip_download but the file does not exist yet.
  What would you like to do?

    [1]  Download it now automatically  (needs internet)
    [2]  Exit and place the file manually, then re-run{RE}
""")
        choice = input("  Enter 1 or 2: ").strip()
        if choice == "2":
            print(f"""
  {Y}To create original_segment.wav manually:
    ffmpeg -i full_lecture.wav -ss 8400 -t 600 -ac 1 -ar 16000 original_segment.wav
  Place it in: {os.path.abspath(".")}
  Then re-run: python RUN_ME.py --skip_download --skip_record --skip_train{RE}
""")
            sys.exit(0)
        # Fall through to download

    _do_download()


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — VOICE REFERENCE
# ═══════════════════════════════════════════════════════════════════════════════

def record_microphone(output_path: str, duration: int = 60, sr: int = 16000):
    import sounddevice as sd
    import soundfile as sf
    import numpy as np

    print(f"\n  {Y}Recording starts in 3 seconds...{RE}")
    print(f"  {Y}Speak clearly for {duration} seconds (read any text).{RE}\n")
    for i in range(3, 0, -1):
        print(f"    {i}...", end="\r", flush=True)
        time.sleep(1)
    print(f"  {G}  >>> RECORDING NOW — speak! <<<{RE}              ")

    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    audio_np = audio.flatten()
    peak = float(abs(audio_np).max())
    if peak > 0:
        audio_np = audio_np / peak * 0.95
    sf.write(output_path, audio_np, sr)
    print(f"  {G}  Done! Saved to {output_path}{RE}")


def phase2(skip: bool):
    hdr("PHASE 2 — Record Your 60-Second Voice Reference (Task 3.1)")

    if skip:
        if os.path.exists("student_voice_ref.wav"):
            ok("--skip_record set. student_voice_ref.wav found")
            return
        # File missing even though skip was requested — don't crash, guide user
        warn("--skip_record was set but student_voice_ref.wav is NOT found!")
        print(f"""
  {Y}You passed --skip_record but the file does not exist yet.
  You MUST record exactly 60 seconds of your own voice (Task 3.1).

  Choose:
    [1]  Record RIGHT NOW using PC microphone  (automatic)
    [2]  I will record manually and place the file here{RE}
""")
        choice = input("  Enter 1 or 2: ").strip()
        if choice == "1":
            try:
                record_microphone("student_voice_ref.wav", duration=60)
                size_mb = os.path.getsize("student_voice_ref.wav") / 1e6
                ok(f"student_voice_ref.wav ready — {size_mb:.1f} MB")
                return
            except Exception as e:
                warn(f"Microphone recording failed: {e}")
        # Fall through to manual instructions below

    if os.path.exists("student_voice_ref.wav"):
        size_mb = os.path.getsize("student_voice_ref.wav") / 1e6
        if size_mb > 0.5:
            ok(f"student_voice_ref.wav already exists ({size_mb:.1f} MB)")
            ans = input("  Re-record? [y/N]: ").strip().lower()
            if ans != "y":
                return

    print(f"""
  {W}You need 60 seconds of your own voice for Task 3.1 (voice cloning).

  Choose:
    [1]  Record RIGHT NOW using your PC microphone
    [2]  I will record manually and copy the file here{RE}
""")
    choice = input("  Enter 1 or 2: ").strip()

    if choice == "1":
        try:
            record_microphone("student_voice_ref.wav", duration=60)
        except Exception as e:
            warn(f"Microphone recording failed: {e}")
            choice = "2"

    if choice == "2":
        print(f"""
  {Y}Manual recording steps (Windows):
  ──────────────────────────────────────────────────────
  METHOD A — Windows Voice Recorder (built-in):
    1. Press Windows key -> search "Voice Recorder" -> open
    2. Click the microphone icon -> record 60 seconds
    3. Stop -> click "..." -> "Open file location"
    4. Copy the file here and convert:
         ffmpeg -i recording.m4a student_voice_ref.wav

  METHOD B — Phone:
    1. Record on any voice recorder app (60+ seconds)
    2. Transfer to PC via USB / WhatsApp Web / email
    3. Convert if needed:
         ffmpeg -i yourfile.mp3 student_voice_ref.wav

  This folder: {os.path.abspath('.')}
  {RE}""")
        input("  Press Enter after placing student_voice_ref.wav here...")

    if not os.path.exists("student_voice_ref.wav"):
        err("student_voice_ref.wav not found. Please create it and re-run.")
        sys.exit(1)

    size_mb = os.path.getsize("student_voice_ref.wav") / 1e6
    if size_mb < 0.3:
        err(f"File too small ({size_mb:.2f} MB). Needs at least 60 seconds.")
        sys.exit(1)
    ok(f"student_voice_ref.wav ready — {size_mb:.1f} MB")


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — LID TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def phase3(skip: bool, epochs: int):
    hdr("PHASE 3 — LID Model Training (Task 1.1)")

    os.makedirs("checkpoints", exist_ok=True)
    ckpt = "checkpoints/lid_model.pt"

    if skip:
        ok("--skip_train set") if os.path.exists(ckpt) else warn("No checkpoint — pipeline uses random init LID")
        return

    hindi_dir   = os.path.join("data", "lid_dataset", "hindi")
    english_dir = os.path.join("data", "lid_dataset", "english")
    has_data = (
        os.path.isdir(hindi_dir)   and len(os.listdir(hindi_dir))   > 0 and
        os.path.isdir(english_dir) and len(os.listdir(english_dir)) > 0
    )

    if not has_data:
        warn("No LID training data found at data/lid_dataset/")
        print(f"""
  {Y}LID training needs labelled Hindi + English audio files.

  Options:
    [1]  AUTO-GENERATE from original_segment.wav  (recommended, no download, ~10 min)
         Uses Whisper to detect language per 5-sec chunk automatically.

    [2]  DOWNLOAD free datasets from OpenSLR
         Hindi   : openslr.org/103  (~30 MB)
         English : LibriSpeech      (~350 MB)
         Better accuracy but needs more time.

    [3]  SKIP for now  (pipeline runs but LID F1 will be low){RE}
""")
        ans = input("  Enter 1, 2, or 3: ").strip()

        if ans in ("1", "2"):
            import os as _os
            env = _os.environ.copy()
            env["LID_DATA_METHOD"] = ans
            rc_prep = subprocess.call([sys.executable, "prepare_lid_data.py"], env=env)
            if rc_prep != 0:
                warn("Data preparation had errors.")

            # Re-check
            hi_count = len([f for f in os.listdir(hindi_dir)   if f.endswith(".wav")]) if os.path.isdir(hindi_dir)   else 0
            en_count = len([f for f in os.listdir(english_dir) if f.endswith(".wav")]) if os.path.isdir(english_dir) else 0

            if hi_count < 5 or en_count < 5:
                warn(f"Not enough data (hi={hi_count}, en={en_count}). Skipping LID training.")
                return
            ok(f"Data ready: {hi_count} Hindi + {en_count} English WAVs")
        else:
            warn("LID training skipped. Pipeline uses random-init LID model.")
            return


    info(f"Training LID for {epochs} epochs...")
    rc = subprocess.call([
        sys.executable, "train_lid.py",
        "--data_dir", os.path.join("data", "lid_dataset"),
        "--output", ckpt,
        "--epochs", str(epochs),
        "--lr", "1e-3",
    ])
    ok(f"LID model saved -> {ckpt}") if (rc == 0 and os.path.exists(ckpt)) else warn("Training had errors.")


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — FULL PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def phase4(args):
    hdr("PHASE 4 — Running Full Pipeline (Parts I -> IV)")
    os.makedirs("outputs", exist_ok=True)

    print("  Tasks being executed:")
    for t in [
        "1.3  Denoise audio  (spectral subtraction / DeepFilterNet)",
        "1.1  Frame-level LID  (Hindi vs English, 10ms frames)",
        "1.2  Whisper-v3 + N-gram logit bias constrained decoding",
        "2.1  Transcript -> IPA unified string  (Hinglish G2P)",
        "2.2  IPA/Text -> Santhali  (500-word corpus + IndicTrans2)",
        "3.1  Extract x-vector speaker embedding from your voice",
        "3.2  Extract F0+Energy, apply DTW prosody warping",
        "3.3  Synthesise 10-min Santhali lecture  (MMS-TTS / YourTTS)",
        "4.1  Train anti-spoofing CM (LFCC+BiLSTM), compute EER",
        "4.2  FGSM adversarial attack, find min epsilon at SNR>=40dB",
    ]:
        print(f"       [ ] {t}")

    cmd = [
        sys.executable, "pipeline.py",
        "--audio",          "original_segment.wav",
        "--ref_voice",      "student_voice_ref.wav",
        "--target_lrl",     args.target_lrl,
        "--output_dir",     "outputs",
        "--syllabus",       os.path.join("data", "syllabus.txt"),
        "--lrl_corpus",     os.path.join("data", "lrl_corpus.txt"),
        "--denoise_method", args.denoise,
        "--ngram_order",    "3",
        "--cm_feature",     "lfcc",
        "--adv_snr_db",     "40.0",
    ]
    print()
    info(f"Running pipeline...")
    rc = subprocess.call(cmd)
    if rc != 0:
        err("Pipeline had errors. Read the output above for details.")
        sys.exit(1)
    ok("Pipeline complete!")


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 5 — METRICS REPORT
# ═══════════════════════════════════════════════════════════════════════════════

CRITERIA = {
    "wer_en":                  ("<",  0.15,  "WER English          < 15%"),
    "wer_hi":                  ("<",  0.25,  "WER Hindi            < 25%"),
    "lid_f1":                  (">=", 0.85,  "LID F1               >= 0.85"),
    "lid_switch_precision_ms": ("<",  200.0, "Switch precision     < 200ms"),
    "eer":                     ("<",  0.10,  "Anti-Spoof EER       < 10%"),
    "adv_snr_db":              (">=", 40.0,  "Adversarial SNR      >= 40dB"),
}

def phase5():
    hdr("PHASE 5 — Metrics & Submission Checklist")

    mpath = os.path.join("outputs", "metrics.json")
    if os.path.exists(mpath):
        with open(mpath) as f:
            m = json.load(f)

        print(f"\n  {'Criterion':<35} {'Value':>8}   Status")
        print(f"  {'-'*35} {'-'*8}   {'-'*6}")
        all_pass = True
        for key, (op, thresh, label) in CRITERIA.items():
            val = m.get(key)
            if val is None:
                print(f"  {Y}{label:<35} {'N/A':>8}   SKIP{RE}")
                continue
            passed = (val < thresh) if op == "<" else (val >= thresh)
            all_pass = all_pass and passed
            col = G if passed else R
            print(f"  {col}{label:<35} {val:>8.4f}   {'PASS' if passed else 'FAIL'}{RE}")

        print()
        if all_pass:
            print(f"  {G}{BO}ALL CRITERIA PASSED — Ready to submit!{RE}")
        else:
            print(f"  {R}Some criteria not met (see FAIL rows above).{RE}")
    else:
        warn("outputs/metrics.json not found — pipeline may not have completed.")

    hdr("Output Files Check")
    files = [
        ("original_segment.wav",                          "Source lecture"),
        ("student_voice_ref.wav",                         "Your 60s voice"),
        (os.path.join("outputs","output_LRL_cloned.wav"), "Cloned LRL lecture"),
        (os.path.join("outputs","transcript.txt"),        "Transcript"),
        (os.path.join("outputs","transcript_ipa.txt"),    "IPA string"),
        (os.path.join("outputs","lrl_text.txt"),          "Santhali text"),
        (os.path.join("outputs","metrics.json"),          "Metrics"),
        (os.path.join("checkpoints","lid_model.pt"),      "LID weights"),
        ("Implementation_Note.pdf",                       "Implementation note"),
    ]
    for path, desc in files:
        if os.path.exists(path):
            size = os.path.getsize(path) / 1e6
            ok(f"{desc:<32} {path}  ({size:.1f} MB)")
        else:
            warn(f"{desc:<32} MISSING -> {path}")

    hdr("Create Submission ZIP")
    if IS_WINDOWS:
        print(f"""
  {W}Run in PowerShell (Shift+Right-click -> Open PowerShell here):

  Compress-Archive -Force `
    -Path pipeline.py,part1_stt.py,part2_phonetic.py,part3_tts.py,`
          part4_adversarial.py,train_lid.py,requirements.txt,`
          README.md,Implementation_Note.pdf,`
          data,checkpoints,outputs,`
          original_segment.wav,student_voice_ref.wav `
    -DestinationPath YourRollNo_PA2.zip{RE}
""")
    else:
        print(f"""
  {W}Run in terminal:

  zip -r YourRollNo_PA2.zip pipeline.py part*.py train_lid.py \\
    requirements.txt README.md Implementation_Note.pdf \\
    data/ checkpoints/ outputs/ \\
    original_segment.wav student_voice_ref.wav{RE}
""")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"""
{BO}{B}
  ╔══════════════════════════════════════════════════════╗
  ║   Speech Understanding PA2  (Windows / Mac / Linux) ║
  ║   Complete Setup & Run Script  v2  (bug-fixed)      ║
  ╚══════════════════════════════════════════════════════╝
{RE}
  OS     : {platform.system()} {platform.release()}
  Python : {sys.version.split()[0]}
  Folder : {os.path.abspath(".")}

  Bugs fixed vs v1:
    * ffmpeg PATH detection uses shutil.which + fallback paths
    * deepfilternet: tries Rust install, skips gracefully if unavailable
    * crepe: setuptools pre-installed for Python 3.12/3.13
    * subprocess calls use full tool paths on Windows
""")
    args = parse_args()

    print(f"  Settings:")
    print(f"    --target_lrl    {args.target_lrl}")
    print(f"    --denoise       {args.denoise}")
    print(f"    --lid_epochs    {args.lid_epochs}")
    print(f"    --skip_download {args.skip_download}")
    print(f"    --skip_train    {args.skip_train}")
    print(f"    --skip_record   {args.skip_record}")

    input(f"\n  {W}Press Enter to start...{RE}")

    phase0()
    phase1(args.skip_download)
    phase2(args.skip_record)
    phase3(args.skip_train, args.lid_epochs)
    phase4(args)
    phase5()

    print(f"\n  {G}{BO}All done! Check the checklist above and submit.{RE}\n")
    if IS_WINDOWS:
        input("  Press Enter to exit...")

if __name__ == "__main__":
    main()
