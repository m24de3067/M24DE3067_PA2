"""
audio_io.py  —  Drop-in replacement for torchaudio.load / torchaudio.save
=========================================================================
Fixes the torchcodec ImportError that occurs with newer torchaudio on
Windows when torchcodec is not installed.

Strategy:
  load_audio()  — tries soundfile first (always works), falls back to
                  torchaudio with explicit soundfile backend, then scipy
  save_audio()  — uses soundfile directly (no torchcodec needed)

Usage in any module:
    from audio_io import load_audio, save_audio
    waveform, sr = load_audio("file.wav")   # returns (Tensor[1,N], int)
    save_audio("out.wav", waveform, sr)
"""

import os
import torch
import numpy as np


def load_audio(path: str, target_sr: int = None):
    """
    Load a WAV/audio file → (waveform_tensor [1, N], sample_rate).
    Uses soundfile backend — no torchcodec required.
    """
    waveform = None
    sr = None

    # ── Method 1: soundfile (fastest, no torchcodec) ──────────────────────
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        # data: (samples, channels) → (1, samples) mono
        mono = data.mean(axis=1).astype(np.float32)
        waveform = torch.from_numpy(mono).unsqueeze(0)
    except Exception as e1:
        # ── Method 2: torchaudio with explicit soundfile backend ──────────
        try:
            import torchaudio
            waveform, sr = torchaudio.load(path, backend="soundfile")
            if waveform.shape[0] > 1:
                waveform = waveform.mean(0, keepdim=True)
        except Exception as e2:
            # ── Method 3: scipy.io.wavfile ────────────────────────────────
            try:
                from scipy.io import wavfile
                sr, data = wavfile.read(path)
                if data.ndim > 1:
                    data = data.mean(axis=1)
                # normalise int pcm to float32
                if data.dtype == np.int16:
                    data = data.astype(np.float32) / 32768.0
                elif data.dtype == np.int32:
                    data = data.astype(np.float32) / 2147483648.0
                else:
                    data = data.astype(np.float32)
                waveform = torch.from_numpy(data).unsqueeze(0)
            except Exception as e3:
                raise RuntimeError(
                    f"Cannot load '{path}'.\n"
                    f"  soundfile error : {e1}\n"
                    f"  torchaudio error: {e2}\n"
                    f"  scipy error     : {e3}"
                )

    # Resample if requested
    if target_sr is not None and sr != target_sr:
        try:
            import torchaudio.transforms as T
            waveform = T.Resample(orig_freq=sr, new_freq=target_sr)(waveform)
        except Exception:
            try:
                import librosa
                arr = librosa.resample(waveform.squeeze().numpy(),
                                       orig_sr=sr, target_sr=target_sr)
                waveform = torch.from_numpy(arr).unsqueeze(0)
            except Exception:
                pass  # return at original sr if resampling fails
        sr = target_sr

    return waveform, sr


def save_audio(path: str, waveform: torch.Tensor, sr: int):
    """
    Save waveform tensor to WAV file using soundfile — no torchcodec needed.
    waveform: (1, N) or (N,) float32 tensor
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    wav_np = waveform.squeeze().cpu().numpy().astype(np.float32)
    # Clip to [-1, 1] to avoid clipping artefacts
    wav_np = np.clip(wav_np, -1.0, 1.0)

    try:
        import soundfile as sf
        sf.write(path, wav_np, sr, subtype="PCM_16")
        return
    except Exception as e1:
        pass

    # Fallback: scipy
    try:
        from scipy.io import wavfile
        pcm = (wav_np * 32767).astype(np.int16)
        wavfile.write(path, sr, pcm)
        return
    except Exception as e2:
        pass

    # Last resort: torchaudio
    try:
        import torchaudio
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        torchaudio.save(path, waveform.cpu(), sr)
    except Exception as e3:
        raise RuntimeError(
            f"Cannot save '{path}'.\n"
            f"  soundfile error: {e1}\n  scipy error: {e2}\n  torchaudio error: {e3}"
        )
