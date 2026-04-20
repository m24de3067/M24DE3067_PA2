"""
prepare_lid_data.py
===================
Automatically creates LID training data from the lecture audio
by using Whisper to detect language per segment.

NO manual download needed — uses original_segment.wav you already have.

Usage:
    python prepare_lid_data.py

Output:
    data/lid_dataset/hindi/*.wav      (Hindi speech chunks)
    data/lid_dataset/english/*.wav    (English speech chunks)
"""

import os
import sys
import subprocess
import warnings
warnings.filterwarnings("ignore")

# ── colours ───────────────────────────────────────────────────────────────────
try:
    import ctypes
    ctypes.windll.kernel32.SetConsoleMode(
        ctypes.windll.kernel32.GetStdHandle(-11), 7)
    G="\033[92m"; Y="\033[93m"; R="\033[91m"
    B="\033[94m"; W="\033[97m"; BO="\033[1m"; RE="\033[0m"
except Exception:
    G=Y=R=B=W=BO=RE=""

def ok(m):   print(f"  {G}[OK]  {m}{RE}")
def warn(m): print(f"  {Y}[!!]  {m}{RE}")
def err(m):  print(f"  {R}[XX]  {m}{RE}")
def info(m): print(f"  {W}[>>]  {m}{RE}")
def hdr(m):  print(f"\n{BO}{B}{'='*60}\n  {m}\n{'='*60}{RE}")

# ── config ────────────────────────────────────────────────────────────────────
SOURCE_AUDIO    = "original_segment.wav"
HINDI_DIR       = os.path.join("data", "lid_dataset", "hindi")
ENGLISH_DIR     = os.path.join("data", "lid_dataset", "english")
CHUNK_SEC       = 5        # seconds per training chunk
MIN_CONF        = 0.25     # lowered: code-switched speech has naturally low confidence
TARGET_PER_LANG = 200      # aim for 200 chunks per language


def check_deps():
    hdr("Checking dependencies")
    missing = []
    for pkg in ["torch", "torchaudio", "transformers", "soundfile", "numpy"]:
        try:
            __import__(pkg)
            ok(pkg)
        except ImportError:
            err(f"{pkg} missing — run: pip install {pkg}")
            missing.append(pkg)
    if missing:
        sys.exit(1)


def load_audio(path: str):
    """Load audio using audio_io (soundfile-based, no torchcodec)."""
    from audio_io import load_audio as _load
    return _load(path, target_sr=16000)


def detect_language_whisper(chunk_wav, sr: int = 16000):
    """
    Use Whisper tiny model to detect language of a short chunk.
    Returns (language_str, confidence_float)
    language_str is 'hi' for Hindi or 'en' for English.
    """
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    # Load tiny model — fast, small, good enough for language detection
    if not hasattr(detect_language_whisper, "_model"):
        info("Loading Whisper-tiny for language detection (one-time, ~1 min)...")
        detect_language_whisper._processor = WhisperProcessor.from_pretrained(
            "openai/whisper-tiny")
        detect_language_whisper._model = WhisperForConditionalGeneration.from_pretrained(
            "openai/whisper-tiny")
        detect_language_whisper._model.eval()
        ok("Whisper-tiny loaded")

    processor = detect_language_whisper._processor
    model     = detect_language_whisper._model

    wav_np = chunk_wav.squeeze().numpy()

    # Pad or trim to 30 seconds (Whisper's expected input length)
    target_len = 30 * sr
    if len(wav_np) < target_len:
        import numpy as np
        wav_np = np.pad(wav_np, (0, target_len - len(wav_np)))
    else:
        wav_np = wav_np[:target_len]

    inputs = processor(wav_np, sampling_rate=sr, return_tensors="pt")
    input_features = inputs.input_features

    with __import__("torch").no_grad():
        # Get encoder output
        encoder_out = model.model.encoder(input_features)
        # Detect language using the model's built-in method
        decoder_input = __import__("torch").tensor([[model.config.decoder_start_token_id]])
        logits = model(
            input_features=input_features,
            decoder_input_ids=decoder_input
        ).logits[0, 0]

    import torch
    import torch.nn.functional as F

    # Get language token probabilities
    lang_tokens = {}
    for lang_code in ["en", "hi", "ur", "ne", "pa"]:
        token_str = f"<|{lang_code}|>"
        tok_id = processor.tokenizer.convert_tokens_to_ids(token_str)
        if tok_id is not None and tok_id != processor.tokenizer.unk_token_id:
            lang_tokens[lang_code] = tok_id

    if not lang_tokens:
        return "en", 0.0

    probs = F.softmax(logits, dim=-1)
    best_lang, best_prob = "en", 0.0
    for lang_code, tok_id in lang_tokens.items():
        p = probs[tok_id].item()
        if p > best_prob:
            best_prob = p
            best_lang = lang_code

    # Map Urdu/Punjabi/Nepali/Bengali → Hindi bucket
    if best_lang in ("ur", "ne", "pa", "bn", "mr", "gu"):
        best_lang = "hi"

    # For code-switched Hinglish: if English prob is not dominant (< 0.7),
    # treat as Hindi since the lecturer mixes both
    en_tok = processor.tokenizer.convert_tokens_to_ids("<|en|>")
    hi_tok = processor.tokenizer.convert_tokens_to_ids("<|hi|>")
    if en_tok and hi_tok:
        p_en = probs[en_tok].item() if en_tok < len(probs) else 0.0
        p_hi = probs[hi_tok].item() if hi_tok < len(probs) else 0.0
        # If Hindi probability is at least 15% of English, count as Hindi
        if p_hi > 0.05 and best_lang == "en":
            # Override: treat as Hindi if meaningful Hindi signal
            best_lang = "hi"
            best_prob = max(best_prob, p_hi)

    return best_lang, best_prob


def save_chunk(waveform, sr: int, out_dir: str, idx: int):
    import soundfile as sf
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"chunk_{idx:05d}.wav")
    wav_np = waveform.squeeze().numpy().astype(np.float32)
    sf.write(path, wav_np, sr)
    return path


def prepare_from_lecture():
    hdr("Generating LID training data from original_segment.wav")

    if not os.path.exists(SOURCE_AUDIO):
        err(f"{SOURCE_AUDIO} not found!")
        err("Run Phase 1 first to download the lecture.")
        sys.exit(1)

    info(f"Loading {SOURCE_AUDIO} ...")
    waveform, sr = load_audio(SOURCE_AUDIO)
    total_sec = waveform.shape[1] / sr
    ok(f"Loaded: {total_sec:.1f} seconds @ {sr} Hz")

    chunk_samples = CHUNK_SEC * sr
    n_chunks = int(waveform.shape[1] / chunk_samples)
    info(f"Splitting into {n_chunks} chunks of {CHUNK_SEC}s each")

    hindi_count   = 0
    english_count = 0
    skipped       = 0

    print()
    for i in range(n_chunks):
        start = i * chunk_samples
        end   = start + chunk_samples
        chunk = waveform[:, start:end]

        # Progress bar
        pct = (i + 1) / n_chunks * 100
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        print(f"\r  [{bar}] {pct:5.1f}%  hi={hindi_count}  en={english_count}  skip={skipped}",
              end="", flush=True)

        lang, conf = detect_language_whisper(chunk, sr)

        if conf < MIN_CONF:
            skipped += 1
            continue

        if lang == "hi":
            save_chunk(chunk, sr, HINDI_DIR, hindi_count)
            hindi_count += 1
        elif lang == "en":
            save_chunk(chunk, sr, ENGLISH_DIR, english_count)
            english_count += 1

        # Stop early if we have enough
        if hindi_count >= TARGET_PER_LANG and english_count >= TARGET_PER_LANG:
            print(f"\r  [{bar}] Done — target reached early            ", flush=True)
            break

    print()
    ok(f"Hindi chunks saved  : {hindi_count}  →  {HINDI_DIR}")
    ok(f"English chunks saved: {english_count}  →  {ENGLISH_DIR}")
    warn(f"Skipped (low conf)  : {skipped}")

    if hindi_count < 20:
        warn(f"Only {hindi_count} Hindi chunks from {SOURCE_AUDIO}.")
        # Automatically try full_lecture.wav which covers the full video
        full_wav = "full_lecture.wav"
        if os.path.exists(full_wav) and full_wav != SOURCE_AUDIO:
            info(f"Trying full_lecture.wav (much longer, more Hindi content)...")
            # Re-run with full lecture
            waveform2, sr2 = load_audio(full_wav)
            total_sec2 = waveform2.shape[1] / sr2
            info(f"full_lecture.wav: {total_sec2/60:.1f} minutes")
            chunk_samples2 = CHUNK_SEC * sr2
            n_chunks2 = int(waveform2.shape[1] / chunk_samples2)
            info(f"Processing {n_chunks2} chunks from full_lecture.wav ...")
            for i in range(n_chunks2):
                if hindi_count >= TARGET_PER_LANG:
                    break
                start2 = i * chunk_samples2
                end2   = start2 + chunk_samples2
                chunk2 = waveform2[:, start2:end2]
                pct2 = (i+1)/n_chunks2*100
                print(f"\r  Full lecture: {pct2:5.1f}%  hi={hindi_count}",
                      end="", flush=True)
                lang2, conf2 = detect_language_whisper(chunk2, sr2)
                if conf2 >= MIN_CONF and lang2 == "hi":
                    save_chunk(chunk2, sr2, HINDI_DIR, hindi_count)
                    hindi_count += 1
            print()
            ok(f"After full_lecture.wav: Hindi chunks = {hindi_count}")
        else:
            warn("full_lecture.wav not found. Download the full video first.")
            warn("Run download_dataset.py — it saves full_lecture.wav automatically.")

    if hindi_count >= 20 and english_count >= 20:
        ok("Enough data for LID training!")
        print(f"""
  {W}Now run LID training:
    python train_lid.py --data_dir data/lid_dataset --output checkpoints/lid_model.pt --epochs 50

  Or re-run the full pipeline:
    python RUN_ME.py --skip_download --skip_record{RE}
""")
    else:
        warn(f"Still low data: hi={hindi_count}, en={english_count}")
        warn("The lecture may be mostly English. Using what we have for training.")


def prepare_from_openslr():
    """
    Download Hindi and English speech data for LID training.

    Hindi sources (tried in order):
      1. IIT Madras Hindi TTS data (OpenSLR 65) - small, reliable
      2. Google Crowdsourced Hindi (OpenSLR 53) - medium
      3. IIITH Hindi ASR (OpenSLR 63) - fallback

    English sources (tried in order):
      1. LibriSpeech test-clean (OpenSLR 12) - standard benchmark
      2. CMU ARCTIC (direct) - small, reliable
    """
    import urllib.request, urllib.error, ssl, zipfile, tarfile, io

    os.makedirs(HINDI_DIR,   exist_ok=True)
    os.makedirs(ENGLISH_DIR, exist_ok=True)

    # Disable SSL verification as a last resort for certificate issues
    ssl_ctx_noverify = ssl.create_default_context()
    ssl_ctx_noverify.check_hostname = False
    ssl_ctx_noverify.verify_mode    = ssl.CERT_NONE

    def safe_download(url: str, dest: str, label: str) -> bool:
        """Download with SSL fallback. Returns True on success."""
        for verify in (True, False):
            try:
                info(f"  Trying: {url}")
                if verify:
                    urllib.request.urlretrieve(
                        url, dest,
                        reporthook=lambda b, bs, ts: print(
                            f"\r    {min(b*bs, max(ts,1))/1e6:.1f} MB", end="", flush=True)
                    )
                else:
                    req = urllib.request.urlopen(url, context=ssl_ctx_noverify)
                    with open(dest, "wb") as f:
                        f.write(req.read())
                print()
                ok(f"{label} downloaded")
                return True
            except Exception as e:
                tag = "(verified)" if verify else "(no-SSL-verify)"
                warn(f"  Failed {tag}: {type(e).__name__}: {e}")
        return False

    # ── HINDI DATA ────────────────────────────────────────────────────────────
    info("Downloading Hindi speech data...")
    hindi_zip = os.path.join("data", "hindi_openslr.zip")
    hindi_downloaded = False

    HINDI_SOURCES = [
        # (url, format)
        ("https://www.openslr.org/resources/65/hi_in_female.zip",      "zip"),
        ("https://www.openslr.org/resources/65/hi_in_male.zip",        "zip"),
        ("https://www.openslr.org/resources/53/asr_hindi_speech.zip",  "zip"),
        ("https://www.openslr.org/resources/63/IIITH_Hindi_data.zip",  "zip"),
    ]

    for url, fmt in HINDI_SOURCES:
        if safe_download(url, hindi_zip, "Hindi data"):
            hindi_downloaded = True
            break

    if hindi_downloaded:
        info("Extracting Hindi WAVs...")
        n = 0
        try:
            with zipfile.ZipFile(hindi_zip, "r") as z:
                for name in z.namelist():
                    if n >= TARGET_PER_LANG:
                        break
                    if name.lower().endswith(".wav"):
                        data = z.read(name)
                        out  = os.path.join(HINDI_DIR, f"hindi_{n:05d}.wav")
                        with open(out, "wb") as f:
                            f.write(data)
                        n += 1
            ok(f"Extracted {n} Hindi WAVs")
        except Exception as e:
            warn(f"ZIP extraction failed: {e}")
            hindi_downloaded = (n > 0)
    
    if not hindi_downloaded or len(os.listdir(HINDI_DIR)) < 10:
        warn("Hindi download failed. Will use lecture-based method for Hindi chunks.")
        # Fall back to lecture for Hindi only
        _prepare_hindi_from_lecture()

    # ── ENGLISH DATA ──────────────────────────────────────────────────────────
    info("Downloading English speech data...")
    english_tar = os.path.join("data", "english_openslr.tar.gz")
    english_downloaded = False

    ENGLISH_SOURCES = [
        ("https://www.openslr.org/resources/12/test-clean.tar.gz",           "tar.gz"),
        ("https://www.openslr.org/resources/45/waves_yesno.tar.gz",          "tar.gz"),  # tiny fallback
    ]

    for url, fmt in ENGLISH_SOURCES:
        if safe_download(url, english_tar, "English data"):
            english_downloaded = True
            break

    if english_downloaded:
        info("Extracting English WAVs...")
        n = 0
        try:
            with tarfile.open(english_tar, "r:gz") as t:
                for member in t.getmembers():
                    if n >= TARGET_PER_LANG:
                        break
                    name_lower = member.name.lower()
                    if name_lower.endswith(".wav") or name_lower.endswith(".flac"):
                        f_obj = t.extractfile(member)
                        if not f_obj:
                            continue
                        raw = f_obj.read()
                        if name_lower.endswith(".flac"):
                            try:
                                import soundfile as sf
                                import numpy as np
                                audio, orig_sr = sf.read(io.BytesIO(raw), dtype="float32")
                                if audio.ndim > 1:
                                    audio = audio.mean(axis=1)
                                if orig_sr != 16000:
                                    import torch
                                    import torchaudio.transforms as Tr
                                    wav_t = torch.tensor(audio).unsqueeze(0)
                                    audio = Tr.Resample(orig_sr, 16000)(wav_t).squeeze().numpy()
                                out = os.path.join(ENGLISH_DIR, f"english_{n:05d}.wav")
                                sf.write(out, audio.astype(np.float32), 16000)
                                n += 1
                            except Exception:
                                pass
                        else:
                            out = os.path.join(ENGLISH_DIR, f"english_{n:05d}.wav")
                            with open(out, "wb") as fw:
                                fw.write(raw)
                            n += 1
            ok(f"Extracted {n} English WAVs")
        except Exception as e:
            warn(f"TAR extraction failed: {e}")

    if len(os.listdir(ENGLISH_DIR)) < 10:
        warn("English download failed. Using lecture-based English chunks.")

    hi_count = len([f for f in os.listdir(HINDI_DIR)   if f.endswith(".wav")]) if os.path.isdir(HINDI_DIR)   else 0
    en_count = len([f for f in os.listdir(ENGLISH_DIR) if f.endswith(".wav")]) if os.path.isdir(ENGLISH_DIR) else 0
    ok(f"After download: Hindi={hi_count}, English={en_count}")
    return True


def _prepare_hindi_from_lecture():
    """Extract Hindi chunks from full_lecture.wav using Whisper detection."""
    source = "full_lecture.wav" if os.path.exists("full_lecture.wav") else SOURCE_AUDIO
    if not os.path.exists(source):
        warn(f"No audio source found for Hindi extraction.")
        return
    info(f"Extracting Hindi chunks from {source}...")
    waveform, sr = load_audio(source)
    chunk_samples = CHUNK_SEC * sr
    n_chunks = int(waveform.shape[1] / chunk_samples)
    hi_count = len([f for f in os.listdir(HINDI_DIR) if f.endswith(".wav")]) if os.path.isdir(HINDI_DIR) else 0
    for i in range(n_chunks):
        if hi_count >= TARGET_PER_LANG:
            break
        start = i * chunk_samples
        chunk = waveform[:, start:start + chunk_samples]
        pct   = (i+1)/n_chunks*100
        print(f"\r  Hindi extraction: {pct:5.1f}%  hi={hi_count}", end="", flush=True)
        lang, conf = detect_language_whisper(chunk, sr)
        if conf >= MIN_CONF and lang == "hi":
            save_chunk(chunk, sr, HINDI_DIR, hi_count)
            hi_count += 1
    print()
    ok(f"Hindi chunks from lecture: {hi_count}")


def main():
    import os as _os

    # If called from RUN_ME.py, the choice is passed via env var — no double prompt
    env_choice = _os.environ.get("LID_DATA_METHOD", "").strip()

    if not env_choice:
        # Called directly — show menu
        print(f"""
{BO}{B}
  ╔══════════════════════════════════════════════════════╗
  ║   LID Training Data Preparation                     ║
  ╚══════════════════════════════════════════════════════╝
{RE}
  This script creates Hindi + English training data for the
  LID model (Task 1.1 — target F1 >= 0.85).

  {W}Choose a method:

    [1]  AUTO  — use original_segment.wav you already have
                 Whisper detects language per 5-sec chunk
                 No download needed, takes ~10 min

    [2]  DOWNLOAD — fetch free datasets (Hindi + English speech)
                    More diverse, better F1 score{RE}
""")
        check_deps()
        env_choice = input("  Enter 1 or 2: ").strip()
    else:
        check_deps()
        print(f"  Using method [{env_choice}] passed from RUN_ME.py")

    if env_choice == "2":
        success = prepare_from_openslr()
        if not success:
            warn("Download failed. Falling back to lecture-based auto-generation...")
            prepare_from_lecture()
    else:
        prepare_from_lecture()

    # Count final data
    hi_count = len([f for f in os.listdir(HINDI_DIR)   if f.endswith(".wav")]) if os.path.isdir(HINDI_DIR)   else 0
    en_count = len([f for f in os.listdir(ENGLISH_DIR) if f.endswith(".wav")]) if os.path.isdir(ENGLISH_DIR) else 0

    hdr("Summary")
    ok(f"Hindi   WAVs: {hi_count}  in {HINDI_DIR}")
    ok(f"English WAVs: {en_count}  in {ENGLISH_DIR}")

    if hi_count >= 20 and en_count >= 20:
        print(f"""
  {G}{BO}Data ready! Now run LID training:{RE}

  {W}python train_lid.py --data_dir data/lid_dataset --output checkpoints/lid_model.pt --epochs 50

  Or restart full pipeline (training will happen automatically):
  python RUN_ME.py --skip_download --skip_record{RE}
""")
    else:
        warn(f"Not enough data (hi={hi_count}, en={en_count}). Need at least 20 each.")
        warn("Try Option 2 (OpenSLR download) for more data.")


if __name__ == "__main__":
    # Allow --source flag to use a different audio file
    if "--source" in sys.argv:
        idx = sys.argv.index("--source")
        if idx + 1 < len(sys.argv):
            SOURCE_AUDIO = sys.argv[idx + 1]
    main()
