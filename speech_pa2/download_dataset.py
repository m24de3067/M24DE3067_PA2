"""
download_dataset.py
===================
Downloads the assigned YouTube lecture video and extracts the required
10-minute segment from the timestamp range 2h20m - 2h54m.

Usage:
    python download_dataset.py

Outputs:
    original_segment.wav   <- 10-min mono 16kHz WAV ready for the pipeline
    full_lecture.wav       <- full audio (kept as backup)

Fixes applied:
  - Finds ffmpeg via shutil.which + Windows fallback paths (fixes PATH issue)
  - Uses shell=True on Windows for subprocess calls
  - Works with Python 3.13 (no pkg_resources needed)
"""

import os
import subprocess
import sys
import random
import shutil
import platform

YOUTUBE_URL   = "https://youtu.be/ZPUtA3W-7_I"
IS_WINDOWS    = platform.system() == "Windows"

RANGE_START_S = 2 * 3600 + 20 * 60   # 8400 s  (2h20m)
RANGE_END_S   = 2 * 3600 + 54 * 60   # 10440 s (2h54m)
SEGMENT_DUR_S = 600                    # 10 minutes
RANDOM_START  = False
FIXED_OFFSET  = 0

TARGET_SR      = 16_000
OUTPUT_SEGMENT = "original_segment.wav"
OUTPUT_FULL    = "full_lecture.wav"
TEMP_VIDEO     = "_temp_lecture.%(ext)s"


# ── tool discovery ────────────────────────────────────────────────────────────

def find_tool(name: str):
    """Return full path of a CLI tool, searching PATH and Windows fallbacks."""
    # Primary: check current process PATH
    path = shutil.which(name)
    if path:
        return path

    if IS_WINDOWS:
        exe = name + ".exe"
        winget_base = os.path.join(
            os.environ.get("LOCALAPPDATA", "C:\\Users\\Public"),
            "Microsoft", "WinGet", "Packages"
        )
        candidates = [
            rf"C:\ffmpeg\bin\{exe}",
            rf"C:\Program Files\ffmpeg\bin\{exe}",
            rf"C:\Program Files (x86)\ffmpeg\bin\{exe}",
            rf"C:\tools\ffmpeg\bin\{exe}",
        ]
        # Also scan winget packages folder for ffmpeg
        if os.path.isdir(winget_base):
            for folder in os.listdir(winget_base):
                if "ffmpeg" in folder.lower() or "gyan" in folder.lower():
                    bin_path = os.path.join(winget_base, folder, "bin", exe)
                    if not os.path.isfile(bin_path):
                        # try one level deeper
                        try:
                            for sub in os.listdir(os.path.join(winget_base, folder)):
                                bin_path2 = os.path.join(winget_base, folder, sub, "bin", exe)
                                if os.path.isfile(bin_path2):
                                    candidates.append(bin_path2)
                        except Exception:
                            pass
                    candidates.append(bin_path)

        for c in candidates:
            if os.path.isfile(c):
                return c
    return None


def run_tool(args: list, **kwargs):
    """Run a subprocess. On Windows uses shell=True AND injects known tool paths."""
    if IS_WINDOWS:
        # Replace bare tool names with full paths if found
        resolved = []
        for a in args:
            if a in ("ffmpeg", "yt-dlp") and not os.path.sep in a:
                full = find_tool(a)
                resolved.append(full if full else a)
            else:
                resolved.append(a)
        # Join as a shell string on Windows so PATH extensions (.exe/.cmd) resolve
        cmd_str = subprocess.list2cmdline(resolved)
        return subprocess.run(cmd_str, shell=True, **kwargs)
    else:
        return subprocess.run(args, **kwargs)


def check_dependency(cmd: str) -> bool:
    return find_tool(cmd) is not None


# ── download helpers ──────────────────────────────────────────────────────────

def download_audio(url: str, output_template: str) -> str:
    """Download best audio stream using yt-dlp."""
    print(f"[1/3] Downloading audio from: {url}")
    result = run_tool([
        "yt-dlp",
        "--no-playlist",
        "--format", "bestaudio/best",
        "--extract-audio",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "--output", output_template,
        "--no-warnings",
        url,
    ])
    if result.returncode != 0:
        raise RuntimeError("yt-dlp download failed. Check URL and network connection.")

    base = output_template.replace(".%(ext)s", "")
    for ext in ("wav", "webm", "m4a", "opus", "mp3"):
        candidate = f"{base}.{ext}"
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("Downloaded file not found after yt-dlp run.")


def convert_to_mono_wav(input_path: str, output_path: str, sample_rate: int = 16_000):
    """Convert any audio file to mono WAV at target sample rate using ffmpeg."""
    print(f"[2/3] Converting to mono {sample_rate} Hz WAV ...")
    result = run_tool([
        "ffmpeg", "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", str(sample_rate),
        "-sample_fmt", "s16",
        output_path,
    ], capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg conversion failed:\n{result.stderr.decode(errors='ignore')}"
        )


def extract_segment(input_path, output_path, start_s, duration_s, sample_rate=16_000):
    """Cut a [start_s, start_s + duration_s] segment from input_path."""
    h, rem = divmod(start_s, 3600)
    m, s   = divmod(rem, 60)
    print(f"[3/3] Extracting {duration_s//60}-min segment "
          f"starting at {h:02d}h{m:02d}m{s:02d}s -> {output_path}")
    result = run_tool([
        "ffmpeg", "-y",
        "-i", input_path,
        "-ss", str(start_s),
        "-t",  str(duration_s),
        "-ac", "1",
        "-ar", str(sample_rate),
        "-sample_fmt", "s16",
        output_path,
    ], capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg segment extraction failed:\n{result.stderr.decode(errors='ignore')}"
        )
    size_mb = os.path.getsize(output_path) / 1e6
    print(f"    Saved {output_path}  ({size_mb:.1f} MB)")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    missing = []
    for tool in ("yt-dlp", "ffmpeg"):
        if not check_dependency(tool):
            missing.append(tool)

    if missing:
        print("ERROR: Missing required tools:")
        for m in missing:
            print(f"  * {m}")
        if IS_WINDOWS:
            print("\n  Fix on Windows:")
            print("    ffmpeg  -> Run SETUP_WINDOWS.bat  OR  python setup.py")
            print("    yt-dlp  -> pip install yt-dlp")
        sys.exit(1)

    # Show which ffmpeg/yt-dlp will be used
    print(f"  ffmpeg  : {find_tool('ffmpeg')}")
    print(f"  yt-dlp  : {find_tool('yt-dlp')}")

    seg_start = RANGE_START_S + (random.randint(0, RANGE_END_S - RANGE_START_S - SEGMENT_DUR_S)
                                  if RANDOM_START else FIXED_OFFSET)

    print(f"\nPA2 Dataset preparation")
    print(f"  Video   : {YOUTUBE_URL}")
    print(f"  Segment : {SEGMENT_DUR_S//60} min from {seg_start}s\n")

    downloaded = download_audio(YOUTUBE_URL, TEMP_VIDEO)
    convert_to_mono_wav(downloaded, OUTPUT_FULL, sample_rate=TARGET_SR)
    extract_segment(OUTPUT_FULL, OUTPUT_SEGMENT, seg_start, SEGMENT_DUR_S, TARGET_SR)

    if os.path.exists(downloaded) and downloaded != OUTPUT_FULL:
        os.remove(downloaded)

    print(f"\nDataset ready!")
    print(f"  original_segment.wav  <- pass as --audio to pipeline.py")
    print(f"  full_lecture.wav      <- full backup")


if __name__ == "__main__":
    main()
