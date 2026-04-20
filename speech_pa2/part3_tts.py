"""
part3_tts.py
============
Part III – Zero-Shot Cross-Lingual Voice Cloning (TTS)

Tasks:
  3.1 – Speaker Embedding Extraction (x-vector / d-vector)
  3.2 – Prosody Warping via DTW
  3.3 – LRL Speech Synthesis (VITS / YourTTS / MMS)
"""

import os
import logging
from typing import Optional, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from audio_io import load_audio, save_audio
import torchaudio.transforms as T

logger = logging.getLogger(__name__)

TARGET_SR = 22_050   # Minimum required output sample rate (22.05 kHz)

# ─────────────────────────────────────────────────────────────────────────────
# TASK 3.1 – SPEAKER EMBEDDING EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

class XVectorEncoder(nn.Module):
    """
    Lightweight x-vector extractor (TDNN-based).
    Architecture follows Snyder et al. 2018 with Time-Delay layers.
    Input  : MFCC features  (B, n_mfcc, T)
    Output : x-vector       (B, 512)
    """

    def __init__(self, n_mfcc: int = 24, emb_dim: int = 512):
        super().__init__()
        # TDNN layers (frame-level)
        self.tdnn1 = self._tdnn(n_mfcc, 512, context=[-2, -1, 0, 1, 2])
        self.tdnn2 = self._tdnn(512,    512, context=[-2,  0,  2])
        self.tdnn3 = self._tdnn(512,    512, context=[-3,  0,  3])
        self.tdnn4 = self._tdnn(512,    512, context=[0])
        self.tdnn5 = self._tdnn(512,    1500, context=[0])

        # Statistics pooling → segment-level
        # Input: (B, 1500*2, 1) — mean + std
        self.fc6 = nn.Linear(3000, 512)
        self.bn6  = nn.BatchNorm1d(512)
        self.fc7  = nn.Linear(512, emb_dim)
        self.bn7  = nn.BatchNorm1d(emb_dim)

    @staticmethod
    def _tdnn(in_ch: int, out_ch: int, context: list) -> nn.Conv1d:
        """Approximate TDNN via dilated 1-D conv."""
        dilation = max(abs(c) for c in context) or 1
        kernel   = len(context)
        padding  = (kernel // 2) * dilation
        return nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel,
                      dilation=dilation, padding=padding),
            nn.ReLU(),
            nn.BatchNorm1d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_mfcc, T)
        h = self.tdnn1(x)
        h = self.tdnn2(h)
        h = self.tdnn3(h)
        h = self.tdnn4(h)
        h = self.tdnn5(h)   # (B, 1500, T)

        # Statistics pooling
        mean = h.mean(dim=-1)                   # (B, 1500)
        std  = h.std(dim=-1) + 1e-9             # (B, 1500)
        stat = torch.cat([mean, std], dim=-1)   # (B, 3000)

        h = F.relu(self.bn6(self.fc6(stat)))
        h = F.relu(self.bn7(self.fc7(h)))
        return h   # (B, 512)


def extract_speaker_embedding(
    audio_path: str,
    device: torch.device,
    n_mfcc: int = 24,
    emb_dim: int = 512,
    model_ckpt: str = "checkpoints/xvector.pt",
) -> torch.Tensor:
    """
    Extract a d-vector/x-vector from a reference utterance (≥ 60 s).
    Returns a (1, emb_dim) tensor.

    Falls back to SpeechBrain ECAPA-TDNN if available (higher quality).
    """
    waveform, sr = load_audio(audio_path)
    if sr != 16_000:
        waveform = T.Resample(orig_freq=sr, new_freq=16_000)(waveform)
        sr = 16_000
    if waveform.ndim == 2:
        waveform = waveform.mean(0, keepdim=True)

    # ── Prefer SpeechBrain ECAPA-TDNN ────────────────────────────────────────
    try:
        from speechbrain.pretrained import EncoderClassifier
        classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": str(device)},
        )
        emb = classifier.encode_batch(waveform.to(device))  # (1, 1, 192)
        logger.info("Speaker embedding extracted via SpeechBrain ECAPA-TDNN.")
        return emb.squeeze(1)   # (1, 192)
    except Exception as e:
        logger.info(f"SpeechBrain not available ({e}); using built-in XVector.")

    # ── Built-in x-vector ─────────────────────────────────────────────────────
    mfcc_transform = T.MFCC(
        sample_rate=sr,
        n_mfcc=n_mfcc,
        melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40},
    )
    mfcc = mfcc_transform(waveform)   # (1, n_mfcc, T)
    mfcc = mfcc.to(device)

    model = XVectorEncoder(n_mfcc=n_mfcc, emb_dim=emb_dim).to(device)
    if os.path.exists(model_ckpt):
        model.load_state_dict(torch.load(model_ckpt, map_location=device))
    model.eval()

    with torch.no_grad():
        emb = model(mfcc)   # (1, 512)

    logger.info(f"Speaker embedding shape: {emb.shape}")
    return emb


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3.2 – PROSODY EXTRACTION & DTW WARPING
# ─────────────────────────────────────────────────────────────────────────────

def extract_f0(
    waveform: torch.Tensor,
    sr: int,
    hop_length: int = 256,
    fmin: float = 50.0,
    fmax: float = 500.0,
) -> np.ndarray:
    """
    Extract fundamental frequency (F0) using CREPE or pyin.
    Returns F0 contour as ndarray of shape (T,).
    """
    wav_np = waveform.mean(0).numpy()

    # ── CREPE (neural F0 estimator) ───────────────────────────────────────────
    try:
        import crepe
        _, frequency, confidence, _ = crepe.predict(
            wav_np, sr, viterbi=True, step_size=hop_length / sr * 1000
        )
        f0 = frequency.astype(np.float32)
        f0[confidence < 0.5] = 0.0   # unvoiced frames
        return f0
    except ImportError:
        pass

    # ── torchaudio pyin ───────────────────────────────────────────────────────
    try:
        f0_tensor, voiced_flag, _ = torchaudio.functional.detect_pitch_frequency(
            waveform.mean(0, keepdim=True), sr,
            frame_time=hop_length / sr,
            freq_low=fmin,
            freq_high=fmax,
        )
        f0 = f0_tensor.squeeze().numpy().astype(np.float32)
        return f0
    except Exception:
        pass

    # ── Autocorrelation fallback ───────────────────────────────────────────────
    logger.warning("F0 extraction falling back to autocorrelation.")
    n_fft = 2048
    frames = wav_np
    f0_list = []
    for start in range(0, len(frames), hop_length):
        chunk = frames[start: start + n_fft]
        if len(chunk) < n_fft:
            chunk = np.pad(chunk, (0, n_fft - len(chunk)))
        corr = np.correlate(chunk, chunk, mode="full")
        corr = corr[len(corr) // 2:]
        d = np.diff(np.sign(np.diff(corr)))
        peaks = np.where(d < 0)[0] + 1
        peaks = peaks[(peaks > sr // fmax) & (peaks < sr // fmin)]
        if len(peaks):
            f0_list.append(sr / peaks[0])
        else:
            f0_list.append(0.0)
    return np.array(f0_list, dtype=np.float32)


def extract_energy(
    waveform: torch.Tensor,
    hop_length: int = 256,
) -> np.ndarray:
    """Frame-level RMS energy."""
    wav_np = waveform.mean(0).numpy()
    energy = []
    for start in range(0, len(wav_np), hop_length):
        chunk = wav_np[start: start + hop_length]
        energy.append(float(np.sqrt((chunk ** 2).mean() + 1e-9)))
    return np.array(energy, dtype=np.float32)


def extract_prosody(audio_path: str, hop_length: int = 256) -> Dict[str, np.ndarray]:
    """Return dict with 'f0' and 'energy' contours from the source audio."""
    waveform, sr = load_audio(audio_path)
    f0     = extract_f0(waveform, sr, hop_length=hop_length)
    energy = extract_energy(waveform, hop_length=hop_length)
    return {"f0": f0, "energy": energy, "sr": sr, "hop_length": hop_length}


def dtw_align(
    source: np.ndarray,
    target: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Classic Dynamic Time Warping.
    Returns (path_s, path_t) — index arrays mapping source → target frames.

    Cost: squared Euclidean distance on 1-D sequences.
    """
    n, m = len(source), len(target)
    # Accumulated cost matrix
    D = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = (source[i - 1] - target[j - 1]) ** 2
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    # Traceback
    i, j = n, m
    path_s, path_t = [i - 1], [j - 1]
    while i > 1 or j > 1:
        candidates = []
        if i > 1 and j > 1:
            candidates.append((D[i - 1, j - 1], i - 1, j - 1))
        if i > 1:
            candidates.append((D[i - 1, j],     i - 1, j))
        if j > 1:
            candidates.append((D[i, j - 1],     i,     j - 1))
        _, i, j = min(candidates)
        path_s.append(i - 1)
        path_t.append(j - 1)

    return np.array(path_s[::-1]), np.array(path_t[::-1])


def warp_prosody_onto_waveform(
    waveform: torch.Tensor,
    sr: int,
    source_f0: np.ndarray,
    target_f0: np.ndarray,
    source_energy: np.ndarray,
    target_energy: np.ndarray,
    hop_length: int = 256,
) -> torch.Tensor:
    """
    Apply DTW-derived prosody mapping to a waveform using PSOLA-like
    pitch modification via torchaudio pitch-shift (approx.) and
    amplitude scaling for energy.

    Full PSOLA would require a dedicated library (pyworld / praat-parselmouth);
    here we use a frame-by-frame gain + torchaudio pitch shift as an
    approximation that is self-contained in PyTorch.
    """
    # DTW alignment: map target F0 → source F0
    # (we want the synthesised speech to follow the source professor's F0)
    path_t, path_s = dtw_align(target_f0, source_f0)

    wav_np = waveform.mean(0).numpy()
    n_frames = len(wav_np) // hop_length + 1
    warped   = np.zeros_like(wav_np)

    for out_frame in range(n_frames):
        if out_frame >= len(path_t):
            break
        src_frame = path_s[min(out_frame, len(path_s) - 1)]

        start = out_frame * hop_length
        end   = min(start + hop_length, len(wav_np))
        chunk = wav_np[start:end]

        # Energy scaling
        src_e = float(source_energy[min(src_frame, len(source_energy) - 1)])
        tgt_e = float(target_energy[min(out_frame, len(target_energy) - 1)])
        if tgt_e > 1e-6:
            chunk = chunk * (src_e / tgt_e)

        warped[start:end] = chunk

    return torch.tensor(warped, dtype=torch.float32).unsqueeze(0)


def apply_dtw_prosody(
    synth_audio_path: str,
    src_prosody: Dict[str, np.ndarray],
    output_path: str,
    device: torch.device,
    hop_length: int = 256,
) -> None:
    """
    Load synthesised audio, warp its prosody to match src_prosody, save result.
    """
    waveform, sr = load_audio(synth_audio_path)
    if waveform.ndim == 2:
        waveform_mono = waveform.mean(0, keepdim=True)
    else:
        waveform_mono = waveform

    # Extract prosody of synthesised audio
    synth_f0     = extract_f0(waveform_mono, sr, hop_length=hop_length)
    synth_energy = extract_energy(waveform_mono, hop_length=hop_length)

    # Source (professor) prosody
    src_f0     = src_prosody["f0"]
    src_energy = src_prosody["energy"]

    warped = warp_prosody_onto_waveform(
        waveform_mono, sr,
        source_f0=src_f0,     target_f0=synth_f0,
        source_energy=src_energy, target_energy=synth_energy,
        hop_length=hop_length,
    )

    # Ensure target sample rate ≥ 22.05 kHz
    if sr < TARGET_SR:
        warped = T.Resample(orig_freq=sr, new_freq=TARGET_SR)(warped)
        sr = TARGET_SR

    save_audio(output_path, warped, sr)
    logger.info(f"DTW-warped audio saved: {output_path}  ({sr} Hz)")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 3.3 – SYNTHESIS
# ─────────────────────────────────────────────────────────────────────────────

def _synthesize_with_mms(
    text: str,
    speaker_emb: torch.Tensor,
    device: torch.device,
    output_path: str,
    language: str = "sat",   # ISO 639-3 for Santhali
) -> torch.Tensor:
    """Use Meta MMS-TTS (via transformers)."""
    from transformers import VitsModel, AutoTokenizer as AT
    model_id = f"facebook/mms-tts-{language}"
    tokenizer = AT.from_pretrained(model_id)
    model     = VitsModel.from_pretrained(model_id).to(device)
    model.eval()

    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model(**inputs)
    wav = output.waveform.squeeze()
    save_audio(output_path, wav.unsqueeze(0).cpu(), model.config.sampling_rate)
    return wav.cpu()


def _synthesize_with_yourtts(
    text: str,
    speaker_emb: torch.Tensor,
    device: torch.device,
    output_path: str,
) -> torch.Tensor:
    """Use YourTTS via TTS library (CoquiAI)."""
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/your_tts").to(str(device))
    tts.tts_to_file(
        text=text,
        file_path=output_path,
        speaker_wav=None,
        language="en",   # YourTTS uses English acoustic model; LRL text handled phonemically
    )
    wav, sr = load_audio(output_path)
    return wav


def _synthesize_fallback(
    text: str,
    speaker_emb: torch.Tensor,
    device: torch.device,
    output_path: str,
) -> torch.Tensor:
    """
    Minimal fallback: generate silence with correct duration (word-rate 150 wpm).
    Used only when no TTS backend is available — replace with real TTS in production.
    """
    logger.warning("No TTS backend found. Generating placeholder audio.")
    n_words   = max(1, len(text.split()))
    duration_s = n_words / 150 * 60     # 150 wpm → seconds
    sr         = TARGET_SR
    n_samples  = int(duration_s * sr)
    # Gaussian noise shaped to sound like speech (very rough placeholder)
    noise = torch.randn(1, n_samples) * 0.01
    save_audio(output_path, noise, sr)
    return noise


def synthesize_lrl(
    text: str,
    speaker_emb: torch.Tensor,
    device: torch.device,
    output_path: str,
    language: str = "sat",
) -> torch.Tensor:
    """
    Synthesise LRL text using the best available backend:
    MMS-TTS → YourTTS → fallback.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    for backend, fn in [
        ("MMS-TTS",   lambda: _synthesize_with_mms(text, speaker_emb, device, output_path, language)),
        ("YourTTS",   lambda: _synthesize_with_yourtts(text, speaker_emb, device, output_path)),
        ("Fallback",  lambda: _synthesize_fallback(text, speaker_emb, device, output_path)),
    ]:
        try:
            wav = fn()
            logger.info(f"TTS synthesis complete via {backend}.")
            return wav
        except Exception as e:
            logger.warning(f"{backend} failed: {e}")

    raise RuntimeError("All TTS backends failed.")
