"""
part4_adversarial.py
====================
Part IV – Adversarial Robustness & Spoofing Detection

Tasks:
  4.1 – Anti-Spoofing Countermeasure (LFCC / CQCC + classifier)
  4.2 – Adversarial Noise Injection (FGSM on LID model)
"""

import os
import math
import logging
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from audio_io import load_audio, save_audio
import torchaudio.transforms as T
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION  (LFCC & CQCC)
# ─────────────────────────────────────────────────────────────────────────────

def extract_lfcc(
    waveform: torch.Tensor,
    sr: int = 16_000,
    n_filter: int = 70,
    n_coeffs: int = 60,
    n_fft: int = 512,
    hop_length: int = 160,
) -> torch.Tensor:
    """
    Linear Frequency Cepstral Coefficients (LFCC).

    LFCC differs from MFCC in using a linear (not Mel) filterbank, which
    preserves fine spectral detail important for spoof detection.

    Steps:
      1. STFT power spectrum
      2. Linear triangular filterbank
      3. Log compression
      4. DCT → coefficients
    """
    if waveform.ndim == 2:
        waveform = waveform.mean(0)

    window    = torch.hann_window(n_fft)
    stft      = torch.stft(waveform, n_fft=n_fft, hop_length=hop_length,
                            window=window, return_complex=True)
    power_spec = stft.abs().pow(2)                    # (F, T)  F = n_fft//2+1

    # Linear triangular filterbank
    freq_bins  = power_spec.shape[0]
    filter_mat = _linear_filterbank(n_filter, freq_bins).to(waveform.device)
    filtered   = torch.matmul(filter_mat, power_spec)  # (n_filter, T)
    log_filtered = torch.log(filtered + 1e-9)

    # DCT-II
    dct_mat = _dct_matrix(n_coeffs, n_filter).to(waveform.device)
    lfcc    = torch.matmul(dct_mat, log_filtered)       # (n_coeffs, T)

    # Append delta and delta-delta
    delta  = _delta(lfcc)
    delta2 = _delta(delta)
    return torch.cat([lfcc, delta, delta2], dim=0).T    # (T, 3*n_coeffs)


def _linear_filterbank(n_filters: int, n_bins: int) -> torch.Tensor:
    """Triangular linear-frequency filterbank (n_filters × n_bins)."""
    centers  = torch.linspace(0, n_bins - 1, n_filters + 2)
    mat      = torch.zeros(n_filters, n_bins)
    for m in range(n_filters):
        lo, ctr, hi = centers[m], centers[m + 1], centers[m + 2]
        for k in range(n_bins):
            if lo <= k <= ctr:
                mat[m, k] = (k - lo) / (ctr - lo + 1e-9)
            elif ctr < k <= hi:
                mat[m, k] = (hi - k) / (hi - ctr + 1e-9)
    return mat


def _dct_matrix(n_coeffs: int, n_filters: int) -> torch.Tensor:
    """DCT-II matrix (n_coeffs × n_filters)."""
    mat = torch.zeros(n_coeffs, n_filters)
    for i in range(n_coeffs):
        for j in range(n_filters):
            mat[i, j] = math.cos(math.pi * i * (2 * j + 1) / (2 * n_filters))
    return mat


def _delta(feat: torch.Tensor, N: int = 2) -> torch.Tensor:
    """Compute delta features over time axis."""
    T_len = feat.shape[-1]
    denom = 2 * sum(n ** 2 for n in range(1, N + 1))
    padded = F.pad(feat, (N, N), mode="replicate")
    delta  = torch.zeros_like(feat)
    for n in range(1, N + 1):
        delta += n * (padded[..., N + n: N + n + T_len] - padded[..., N - n: N - n + T_len])
    return delta / denom


def extract_cqcc(
    waveform: torch.Tensor,
    sr: int = 16_000,
    fmin: float = 62.5,
    bins_per_octave: int = 24,
    n_coeffs: int = 60,
) -> torch.Tensor:
    """
    Constant-Q Cepstral Coefficients (CQCC) via CQT → log → DCT.
    Uses torchaudio's GriffinLim or Kaldi pipeline for CQT.
    Falls back to LFCC if CQT unavailable.
    """
    try:
        import librosa
        if waveform.ndim == 2:
            waveform = waveform.mean(0)
        wav_np = waveform.numpy()
        cqt    = librosa.cqt(wav_np, sr=sr, fmin=fmin,
                               bins_per_octave=bins_per_octave)
        log_cqt = np.log(np.abs(cqt) + 1e-9)  # (bins, T)
        # DCT
        from scipy.fft import dct as scipy_dct
        cqcc_np = scipy_dct(log_cqt, type=2, n=n_coeffs, axis=0)[:n_coeffs, :]
        cqcc_t  = torch.tensor(cqcc_np, dtype=torch.float32)
        delta   = _delta(cqcc_t)
        delta2  = _delta(delta)
        return torch.cat([cqcc_t, delta, delta2], dim=0).T
    except ImportError:
        logger.warning("librosa not available; using LFCC instead of CQCC.")
        return extract_lfcc(waveform, sr, n_coeffs=n_coeffs)


def extract_cm_features(
    waveform: torch.Tensor,
    sr: int,
    feature: str = "lfcc",
    n_coeffs: int = 60,
) -> torch.Tensor:
    """Dispatcher: extract LFCC or CQCC and return (T, C) tensor."""
    if feature == "cqcc":
        return extract_cqcc(waveform, sr, n_coeffs=n_coeffs)
    return extract_lfcc(waveform, sr, n_coeffs=n_coeffs)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 4.1 – ANTI-SPOOFING CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────

class LightCM(nn.Module):
    """
    Lightweight anti-spoofing countermeasure (CM) model.
    Architecture: BiLSTM → attention pooling → FC classifier.
    Input  : (B, T, C)  C = 3 × n_coeffs
    Output : (B, 2)     logits for [bona_fide, spoof]
    """

    def __init__(self, input_dim: int = 180, hidden: int = 128, n_class: int = 2):
        super().__init__()
        self.lstm  = nn.LSTM(input_dim, hidden, num_layers=2,
                             batch_first=True, bidirectional=True, dropout=0.3)
        self.attn  = nn.Linear(hidden * 2, 1)
        self.fc    = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_class),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x)                       # (B, T, 2H)
        a     = torch.softmax(self.attn(h), dim=1) # (B, T, 1)
        ctx   = (a * h).sum(dim=1)                 # (B, 2H)
        return self.fc(ctx)


def _load_audio_features(
    path: str,
    feature: str,
    sr: int = 16_000,
    n_coeffs: int = 60,
    max_frames: int = 600,
) -> torch.Tensor:
    waveform, orig_sr = load_audio(path)
    if orig_sr != sr:
        waveform = T.Resample(orig_freq=orig_sr, new_freq=sr)(waveform)
    feat = extract_cm_features(waveform, sr, feature=feature, n_coeffs=n_coeffs)
    # Pad / trim to max_frames
    T_len = feat.shape[0]
    if T_len < max_frames:
        feat = F.pad(feat.T, (0, max_frames - T_len)).T
    else:
        feat = feat[:max_frames]
    return feat   # (max_frames, C)


def train_antispoofing_cm(
    bona_fide_path: str,
    spoof_path: str,
    feature: str = "lfcc",
    device: torch.device = torch.device("cpu"),
    n_coeffs: int = 60,
    epochs: int = 30,
    lr: float = 1e-3,
    ckpt_path: str = "checkpoints/cm_model.pt",
) -> LightCM:
    """
    Train (or fine-tune) the anti-spoofing CM on the provided bona-fide and spoof
    audio. In production, use a large dataset (e.g., ASVspoof 2019).
    """
    logger.info("Extracting CM features …")
    bf_feat    = _load_audio_features(bona_fide_path, feature, n_coeffs=n_coeffs)
    spoof_feat = _load_audio_features(spoof_path,     feature, n_coeffs=n_coeffs)

    # Simple augmentation: chunk each file into overlapping segments
    def chunk(feat: torch.Tensor, size: int = 200, stride: int = 100):
        segs = []
        for s in range(0, feat.shape[0] - size + 1, stride):
            segs.append(feat[s: s + size])
        return torch.stack(segs) if segs else feat.unsqueeze(0)

    bf_chunks    = chunk(bf_feat)      # (N_bf, 200, C)
    spoof_chunks = chunk(spoof_feat)   # (N_sp, 200, C)

    X = torch.cat([bf_chunks, spoof_chunks], dim=0)
    y = torch.cat([
        torch.zeros(len(bf_chunks),    dtype=torch.long),
        torch.ones (len(spoof_chunks), dtype=torch.long),
    ])

    loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True)

    model = LightCM(input_dim=bf_feat.shape[-1]).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss   = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total_loss += loss.item()
        sched.step()
        if ep % 10 == 0:
            logger.info(f"CM epoch {ep}/{epochs}  loss={total_loss/len(loader):.4f}")

    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    logger.info(f"CM model saved to {ckpt_path}")
    return model


def _get_scores(
    model: LightCM,
    path: str,
    feature: str,
    device: torch.device,
    n_coeffs: int = 60,
    chunk_size: int = 200,
    stride: int = 50,
) -> torch.Tensor:
    """Return spoofing scores (higher = more likely spoof) for each chunk."""
    feat = _load_audio_features(path, feature, n_coeffs=n_coeffs)
    scores = []
    model.eval()
    with torch.no_grad():
        for s in range(0, feat.shape[0] - chunk_size + 1, stride):
            chunk = feat[s: s + chunk_size].unsqueeze(0).to(device)
            logit = model(chunk)
            prob  = torch.softmax(logit, dim=-1)[0, 1]  # P(spoof)
            scores.append(prob.item())
    return torch.tensor(scores)


def evaluate_eer(
    model: LightCM,
    bona_fide_path: str,
    spoof_path: str,
    device: torch.device,
    feature: str = "lfcc",
) -> float:
    """
    Compute Equal Error Rate (EER) using the Det curve.
    EER = threshold where FAR ≈ FRR.
    """
    bf_scores    = _get_scores(model, bona_fide_path, feature, device)
    spoof_scores = _get_scores(model, spoof_path,     feature, device)

    y_true  = torch.cat([torch.zeros(len(bf_scores)), torch.ones(len(spoof_scores))])
    y_score = torch.cat([bf_scores, spoof_scores])

    thresholds = torch.linspace(0.0, 1.0, 200)
    best_eer   = 1.0

    for thresh in thresholds:
        preds = (y_score >= thresh).long()
        # FAR: FP / (FP + TN) — spoof accepted as bona fide
        n_bf  = int((y_true == 0).sum())
        n_sp  = int((y_true == 1).sum())
        fp    = int(((preds == 1) & (y_true == 0)).sum())
        fn    = int(((preds == 0) & (y_true == 1)).sum())
        far   = fp / max(n_bf, 1)
        frr   = fn / max(n_sp, 1)
        eer_t = abs(far - frr)
        if eer_t < abs(best_eer - 0.5):
            best_eer = (far + frr) / 2

    logger.info(f"EER: {best_eer:.4f}")
    return float(best_eer)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 4.2 – FGSM ADVERSARIAL ATTACK ON LID
# ─────────────────────────────────────────────────────────────────────────────

def compute_snr(original: torch.Tensor, noisy: torch.Tensor) -> float:
    """Signal-to-Noise Ratio in dB."""
    signal_power = original.pow(2).mean()
    noise_power  = (noisy - original).pow(2).mean()
    if noise_power < 1e-12:
        return float("inf")
    return 10.0 * math.log10((signal_power / noise_power).item())


def fgsm_attack(
    audio_path: str,
    lid_model_path: str,
    target_snr_db: float = 40.0,
    device: torch.device = torch.device("cpu"),
    segment_duration_s: float = 5.0,
    target_class: int = 1,     # 1 = English (we want Hindi→English flip)
    epsilon_min: float = 1e-6,
    epsilon_max: float = 0.1,
    n_steps: int = 30,
) -> Dict:
    """
    Fast Gradient Sign Method (FGSM) adversarial attack on the LID model.

    Goal: find the minimum ε such that:
      • The LID model misclassifies a Hindi segment as English.
      • SNR of the perturbed signal remains > target_snr_db (40 dB default).

    The adversarial perturbation is:
        x_adv = x + ε · sign( ∇_x L(θ, x, y_target) )

    We binary-search over ε in [epsilon_min, epsilon_max].
    """
    from part1_stt import MultiHeadLIDModel, extract_log_mel

    # Load LID model
    model = MultiHeadLIDModel().to(device)
    if os.path.exists(lid_model_path):
        model.load_state_dict(torch.load(lid_model_path, map_location=device))
    model.eval()

    # Load a 5-second Hindi segment
    waveform, sr = load_audio(audio_path)
    if sr != 16_000:
        waveform = T.Resample(orig_freq=sr, new_freq=16_000)(waveform)
        sr = 16_000
    n_samples  = int(segment_duration_s * sr)
    waveform   = waveform[:, :n_samples]

    # Construct log-Mel input (requires grad)
    log_mel = extract_log_mel(waveform, sr).to(device)  # (1, T, 80)
    orig_mel = log_mel.detach().clone()

    # We perform FGSM on the mel domain (proxy for waveform perturbation)
    # For a more faithful audio-domain attack, use PGD on raw waveform.

    def get_flip_eps(epsilon: float) -> Tuple[bool, float]:
        """Return (flipped, achieved_snr_db) for given ε."""
        x_adv = orig_mel.clone().requires_grad_(True)
        # Loss: cross-entropy toward target_class for every frame
        logits_lang, _ = model(x_adv)   # (1, T, 2)
        T_len  = logits_lang.shape[1]
        labels = torch.full((1, T_len), target_class, dtype=torch.long, device=device)
        loss   = F.cross_entropy(logits_lang.view(-1, 2), labels.view(-1))
        loss.backward()

        perturbation = epsilon * x_adv.grad.sign()
        x_perturbed  = (orig_mel + perturbation).detach()

        with torch.no_grad():
            logits_adv, _ = model(x_perturbed)
        pred_adv = logits_adv.argmax(dim=-1).float().mean().item()

        # Approximate SNR on mel features (proxy)
        snr = compute_snr(orig_mel.detach(), x_perturbed)
        flipped = pred_adv >= 0.5   # majority → English

        return flipped, snr

    # Binary search for minimum ε that flips prediction under SNR constraint
    lo, hi     = epsilon_min, epsilon_max
    min_eps    = epsilon_max
    best_snr   = float("inf")
    flip_found = False

    for step in range(n_steps):
        mid = (lo + hi) / 2.0
        flipped, snr = get_flip_eps(mid)

        if flipped and snr >= target_snr_db:
            min_eps    = mid
            best_snr   = snr
            flip_found = True
            hi = mid           # try smaller ε
        else:
            lo = mid           # need larger ε (or SNR too low)

    if not flip_found:
        logger.warning(
            f"FGSM: could not flip LID within SNR ≥ {target_snr_db} dB. "
            f"Reporting best effort ε={epsilon_max:.6f}."
        )
        _, best_snr = get_flip_eps(epsilon_max)
        min_eps = epsilon_max

    logger.info(
        f"FGSM result: min_epsilon={min_eps:.6f}  snr_db={best_snr:.2f}  "
        f"flip_found={flip_found}"
    )
    return {
        "min_epsilon": min_eps,
        "snr_db":      best_snr,
        "flip_found":  flip_found,
    }
