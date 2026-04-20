"""
part1_stt.py
============
Part I – Robust Code-Switched Transcription (STT)

Tasks covered:
  1.3 – Denoising & Normalisation      (DeepFilterNet or Spectral Subtraction)
  1.1 – Multi-Head Language ID (LID)   (frame-level, Transformer-based, F1 ≥ 0.85)
  1.2 – Constrained Decoding           (Whisper-v3 + N-gram Logit Bias)
"""

import os
import re
import math
import logging
import warnings
warnings.filterwarnings("ignore", message=".*max_new_tokens.*max_length.*")
warnings.filterwarnings("ignore", message=".*SuppressTokens.*")
warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")
warnings.filterwarnings("ignore", message=".*attention_mask.*")
warnings.filterwarnings("ignore", message=".*pin_memory.*")
import pickle
from collections import defaultdict, Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from audio_io import load_audio, save_audio
import torchaudio.transforms as T
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    WhisperTokenizer,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# TASK 1.3 – DENOISING & NORMALISATION
# ─────────────────────────────────────────────────────────────────────────────

def spectral_subtraction(
    waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    noise_frames: int = 10,
    alpha: float = 2.0,
    beta: float = 0.002,
) -> torch.Tensor:
    """
    Classic spectral subtraction:
      |S(t,f)|^2 ≈ max( |Y(t,f)|^2 − α·|N(f)|^2 , β·|Y(t,f)|^2 )

    Noise PSD estimated from the first `noise_frames` frames (assumed noise-only).
    """
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)   # mono

    window = torch.hann_window(n_fft)
    stft = torch.stft(waveform, n_fft=n_fft, hop_length=hop_length,
                      window=window, return_complex=True)      # (F, T)

    magnitude  = stft.abs()                                    # (F, T)
    phase      = stft.angle()                                  # (F, T)

    # Noise PSD estimate from initial silent frames
    noise_psd  = magnitude[:, :noise_frames].pow(2).mean(dim=1, keepdim=True)  # (F,1)

    clean_psd  = torch.clamp(
        magnitude.pow(2) - alpha * noise_psd,
        min=beta * magnitude.pow(2)
    )
    clean_mag  = clean_psd.sqrt()

    # Reconstruct
    clean_stft = torch.polar(clean_mag, phase)
    clean_wav  = torch.istft(clean_stft, n_fft=n_fft, hop_length=hop_length,
                              window=window, length=waveform.shape[-1])
    return clean_wav.unsqueeze(0)


def deepfilternet_denoise(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """
    Wrapper around DeepFilterNet.
    Falls back to spectral subtraction if the package is unavailable.
    """
    try:
        # Support both deepfilternet (original) and deepfilternet2 (fork)
        try:
            from df.enhance import enhance, init_df
        except ImportError:
            from df2.enhance import enhance, init_df  # deepfilternet2 fork
        model, df_state, _ = init_df()
        # DeepFilterNet expects (B, T) float32 at 48 kHz
        if sample_rate != 48_000:
            resampler = T.Resample(orig_freq=sample_rate, new_freq=48_000)
            wav48 = resampler(waveform)
        else:
            wav48 = waveform
        enhanced48 = enhance(model, df_state, wav48)
        if sample_rate != 48_000:
            resampler_back = T.Resample(orig_freq=48_000, new_freq=sample_rate)
            enhanced = resampler_back(enhanced48)
        else:
            enhanced = enhanced48
        return enhanced
    except ImportError:
        logger.warning("DeepFilterNet not installed; falling back to spectral subtraction.")
        return spectral_subtraction(waveform, sample_rate)


def denoise_audio(
    input_path: str,
    output_path: str,
    method: str = "deepfilternet",
    target_sr: int = 16_000,
) -> None:
    """
    Load → denoise → resample to target_sr → save.
    Also normalises loudness to -23 LUFS (EBU R128 approximation via peak norm).
    """
    waveform, sr = load_audio(input_path)

    if method == "deepfilternet":
        waveform = deepfilternet_denoise(waveform, sr)
    else:
        waveform = spectral_subtraction(waveform, sr)

    # Resample
    if sr != target_sr:
        waveform = T.Resample(orig_freq=sr, new_freq=target_sr)(waveform)

    # Peak normalise
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak * 0.95

    save_audio(output_path, waveform, target_sr)
    logger.info(f"Denoised audio saved: {output_path}  (method={method})")


# ─────────────────────────────────────────────────────────────────────────────
# TASK 1.1 – MULTI-HEAD LANGUAGE IDENTIFICATION (FRAME-LEVEL)
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadLIDModel(nn.Module):
    """
    Frame-level LID using a Conformer-style Transformer encoder with
    two classification heads:
      • head_binary  – Hindi vs English (used for constrained decoding gate)
      • head_cs      – Code-Switch boundary detection (binary: switch / no-switch)

    Input  : log-Mel spectrogram   (B, T, n_mels)
    Output : (logits_lang, logits_cs)  shapes (B, T, 2)
    """

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        num_classes: int = 2,   # 0=Hindi, 1=English
    ):
        super().__init__()
        self.input_proj = nn.Linear(n_mels, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,       # Pre-LN (more stable)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Head 1: language label per frame
        self.head_lang = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes)
        )
        # Head 2: code-switch boundary (binary)
        self.head_cs = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2)
        )

    def forward(
        self,
        x: torch.Tensor,           # (B, T, n_mels)
        padding_mask: Optional[torch.Tensor] = None   # (B, T) bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(x)     # (B, T, d_model)
        h = self.encoder(h, src_key_padding_mask=padding_mask)
        return self.head_lang(h), self.head_cs(h)


def extract_log_mel(
    waveform: torch.Tensor,
    sample_rate: int = 16_000,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,        # 10 ms @ 16 kHz
    chunk_sec: int = 30,           # process this many seconds at a time
) -> torch.Tensor:
    """
    Return log-Mel spectrogram (1, T, n_mels).
    Processes audio in chunks to avoid OOM on long files.
    """
    if waveform.ndim == 2:
        waveform = waveform.mean(0)   # (N,)

    mel_transform = T.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )

    chunk_samples = chunk_sec * sample_rate
    total_samples = waveform.shape[0]
    mel_chunks = []

    for start in range(0, total_samples, chunk_samples):
        end   = min(start + chunk_samples, total_samples)
        chunk = waveform[start:end].unsqueeze(0)   # (1, chunk_N)
        mel   = mel_transform(chunk)               # (1, n_mels, T_chunk)
        mel_chunks.append(mel)

    mel_full  = torch.cat(mel_chunks, dim=-1)      # (1, n_mels, T_total)
    log_mel   = (mel_full + 1e-9).log()
    return log_mel.squeeze(0).T.unsqueeze(0)       # (1, T_total, n_mels)


def _load_or_train_lid(
    model_path: str,
    device: torch.device,
    n_mels: int = 80,
) -> MultiHeadLIDModel:
    """
    Load weights if they exist, otherwise initialise a fresh model.
    In a real workflow, training is done via train_lid.py with labelled data.
    """
    model = MultiHeadLIDModel(n_mels=n_mels).to(device)
    if os.path.exists(model_path):
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)
        logger.info(f"LID weights loaded from {model_path}")
    else:
        logger.warning(
            f"No LID weights found at {model_path}. "
            "Running with random init – train with train_lid.py for F1 ≥ 0.85."
        )
    model.eval()
    return model


# Maximum frames the LID Transformer processes at once.
# 10-min @ 16kHz / 160-sample hop = ~60 000 frames → 57 GB RAM.
# We chunk into 3-second windows (300 frames) instead.
LID_CHUNK_FRAMES = 300   # 300 frames × 10 ms = 3 seconds per chunk


def run_lid(
    audio_path: str,
    device: torch.device,
    model_path: str = "checkpoints/lid_model.pt",
    hop_ms: float = 10.0,
    frame_ms: float = 25.0,
    smooth_window: int = 15,        # median smoothing (frames)
) -> Dict:
    """
    Run multi-head LID on an audio file in small chunks to avoid OOM.
    Returns a dict with:
      frame_labels, switch_times, f1, model_path, summary, switch_precision_ms
    """
    waveform, sr = load_audio(audio_path)
    log_mel = extract_log_mel(waveform, sample_rate=sr)  # (1, T, 80) — keep on CPU

    model = _load_or_train_lid(model_path, device)

    T_total = log_mel.shape[1]
    all_lang_preds = []

    # Process in chunks of LID_CHUNK_FRAMES to avoid OOM on long audio
    with torch.no_grad():
        for start in range(0, T_total, LID_CHUNK_FRAMES):
            end   = min(start + LID_CHUNK_FRAMES, T_total)
            chunk = log_mel[:, start:end, :].to(device)   # (1, chunk_T, 80)
            logits_lang, _ = model(chunk)                  # (1, chunk_T, 2)
            preds = logits_lang.argmax(dim=-1).squeeze(0).cpu().numpy()
            all_lang_preds.append(preds)

    frame_preds = np.concatenate(all_lang_preds, axis=0)  # (T_total,)

    # Median smoothing to reduce spurious switches
    from scipy.ndimage import median_filter
    frame_labels = median_filter(frame_preds, size=smooth_window).astype(int)

    # Detect switch timestamps
    hop_s = hop_ms / 1000.0
    switch_times = []
    for i in range(1, len(frame_labels)):
        if frame_labels[i] != frame_labels[i - 1]:
            switch_times.append(i * hop_s)

    n_hindi   = int((frame_labels == 0).sum())
    n_english = int((frame_labels == 1).sum())
    total     = len(frame_labels)
    summary   = (
        f"Hindi: {n_hindi/total*100:.1f}%  English: {n_english/total*100:.1f}%  "
        f"Switches: {len(switch_times)}"
    )

    # Without ground truth we cannot compute F1 here; return placeholder
    return {
        "frame_labels": frame_labels,
        "switch_times": switch_times,
        "f1": 0.0,          # updated after evaluation against ground truth
        "model_path": model_path,
        "summary": summary,
        "switch_precision_ms": 0.0,   # updated after ground-truth comparison
        "hop_ms": hop_ms,
    }


# ─────────────────────────────────────────────────────────────────────────────
# TASK 1.2 – N-GRAM LANGUAGE MODEL + LOGIT BIAS CONSTRAINED DECODING
# ─────────────────────────────────────────────────────────────────────────────

class NgramLM:
    """
    Stupid-back-off N-gram language model trained on the course syllabus.

    Probability with stupid back-off:
        P_sb(w | h) = count(h·w) / count(h)   if count(h·w) > 0
                    = 0.4 * P_sb(w | h[-n+2:]) otherwise

    Used to compute a logit bias for each Whisper token at decoding time.
    """

    def __init__(self, order: int = 3):
        self.order = order
        self.ngram_counts: Dict[tuple, Counter] = defaultdict(Counter)
        self.vocab_freq: Counter = Counter()

    def train(self, text: str) -> None:
        tokens = text.lower().split()
        self.vocab_freq.update(tokens)
        for n in range(1, self.order + 1):
            for i in range(len(tokens) - n + 1):
                ctx  = tuple(tokens[i : i + n - 1])
                word = tokens[i + n - 1]
                self.ngram_counts[ctx][word] += 1

    def train_file(self, path: str) -> None:
        if not os.path.exists(path):
            logger.warning(f"Syllabus file not found: {path}. N-gram LM will be empty.")
            return
        with open(path, encoding="utf-8") as f:
            self.train(f.read())
        logger.info(f"N-gram LM trained on {path} (order={self.order})")

    def log_prob(self, word: str, history: Tuple[str, ...]) -> float:
        """Stupid back-off log probability."""
        word = word.lower()
        for n in range(len(history), -1, -1):
            ctx = history[-n:] if n > 0 else ()
            cnt = self.ngram_counts.get(ctx, Counter())
            if word in cnt:
                total = sum(cnt.values())
                discount = 0.4 ** (len(history) - n)
                return math.log(discount * cnt[word] / total + 1e-12)
        return math.log(1e-12)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "NgramLM":
        with open(path, "rb") as f:
            return pickle.load(f)


TECHNICAL_TERMS = {
    "stochastic", "cepstrum", "mel", "spectrogram", "formant",
    "phoneme", "prosody", "fundamental", "frequency", "hidden",
    "markov", "gaussian", "mixture", "acoustic", "model",
    "viterbi", "baum", "welch", "connectionist", "temporal",
    "classification", "attention", "transformer", "whisper",
    "wav2vec", "conformer", "speaker", "diarization", "snr",
    "mfcc", "lfcc", "cqcc", "dtw", "warping", "synthesis",
}


def build_logit_bias_fn(
    tokenizer: WhisperTokenizer,
    ngram_lm: NgramLM,
    history_tokens: List[int],
    bias_scale: float = 3.0,
) -> torch.Tensor:
    """
    For each token in the vocabulary, compute a scalar logit bias as:
        bias(w) = bias_scale * LM_log_prob(w | history)

    Only non-zero for tokens whose text overlaps with TECHNICAL_TERMS or
    has high N-gram probability in the syllabus LM.
    """
    vocab_size = tokenizer.vocab_size
    biases = torch.zeros(vocab_size)

    # Decode history to words
    history_text = tokenizer.decode(history_tokens, skip_special_tokens=True)
    history_words = tuple(history_text.lower().split()[-ngram_lm.order + 1:])

    for tok_id in range(vocab_size):
        tok_str = tokenizer.decode([tok_id]).strip().lower()
        if not tok_str:
            continue
        lp = ngram_lm.log_prob(tok_str, history_words)
        # Extra boost for known technical terms
        if tok_str in TECHNICAL_TERMS:
            lp += math.log(10.0)
        biases[tok_id] = bias_scale * (lp - math.log(1e-12))

    # Clip to reasonable range to avoid dominating the model
    return torch.clamp(biases, min=-5.0, max=5.0)


def transcribe_constrained(
    audio_path: str,
    lid_results: Dict,
    syllabus_path: str,
    ngram_order: int = 3,
    device: torch.device = torch.device("cpu"),
    whisper_model: str = "openai/whisper-medium",   # faster on CPU; use large-v3 if you have GPU
    beam_size: int = 5,
    bias_scale: float = 3.0,
    ground_truth_en: Optional[str] = None,
    ground_truth_hi: Optional[str] = None,
) -> Dict:
    """
    Whisper-v3 transcription with N-gram logit-biased constrained beam search.

    Strategy
    --------
    1. Build N-gram LM from syllabus.
    2. Segment audio by language (from LID).
    3. For each segment, run Whisper with the appropriate language hint
       and apply per-step logit biases from the N-gram LM.
    4. Stitch segments together.
    5. Compute WER if ground truth is provided.
    """
    logger.info(f"Loading Whisper model: {whisper_model}")
    processor = WhisperProcessor.from_pretrained(whisper_model)
    model     = WhisperForConditionalGeneration.from_pretrained(
                    whisper_model,
                    torch_dtype=torch.float32,   # force float32 — avoids float/half mismatch
                ).to(device)
    model     = model.float()   # ensure all params are float32 even if HF cached as fp16
    model.eval()
    tokenizer = processor.tokenizer

    # Build N-gram LM
    ngram_lm = NgramLM(order=ngram_order)
    ngram_lm.train_file(syllabus_path)
    os.makedirs("checkpoints", exist_ok=True)
    ngram_lm.save("checkpoints/ngram_lm.pkl")

    # Load audio
    waveform, sr = load_audio(audio_path)
    if sr != 16_000:
        waveform = T.Resample(orig_freq=sr, new_freq=16_000)(waveform)
        sr = 16_000
    waveform_np = waveform.mean(0).numpy()

    frame_labels = lid_results["frame_labels"]
    hop_s        = lid_results["hop_ms"] / 1000.0

    # Build contiguous language segments
    segments = _build_language_segments(frame_labels, hop_s, min_dur_s=0.5)

    full_transcript_parts = []

    for seg in segments:
        t_start = seg["start"]
        t_end   = seg["end"]
        lang    = "hi" if seg["lang"] == 0 else "en"

        s_start = int(t_start * sr)
        s_end   = min(int(t_end * sr), len(waveform_np))
        chunk   = waveform_np[s_start:s_end]

        if len(chunk) < 400:   # skip tiny fragments
            continue

        # Build inputs with attention_mask to avoid pad-token warning
        proc_out = processor(
            chunk, sampling_rate=sr, return_tensors="pt",
            return_attention_mask=True,
        )
        inputs       = proc_out.input_features.to(device).float()
        attn_mask    = proc_out.get("attention_mask", None)
        if attn_mask is not None:
            attn_mask = attn_mask.to(device)

        # Custom logit processor for N-gram bias
        from transformers import LogitsProcessor, LogitsProcessorList

        class NgramLogitBias(LogitsProcessor):
            def __init__(self, lm: NgramLM, tok: WhisperTokenizer, scale: float):
                self.lm    = lm
                self.tok   = tok
                self.scale = scale

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
                for b in range(input_ids.shape[0]):
                    history = input_ids[b].tolist()
                    bias = build_logit_bias_fn(
                        self.tok, self.lm, history, self.scale
                    ).to(scores.device)
                    if bias.shape[0] < scores.shape[1]:
                        bias = F.pad(bias, (0, scores.shape[1] - bias.shape[0]))
                    elif bias.shape[0] > scores.shape[1]:
                        bias = bias[:scores.shape[1]]
                    scores[b] += bias
                return scores

        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            logit_processors = LogitsProcessorList([
                NgramLogitBias(ngram_lm, tokenizer, bias_scale)
            ])

        # Use language/task kwargs instead of deprecated forced_decoder_ids.
        # max_new_tokens must be < max_target_positions(448) - n_prompt_tokens(4) = 444
        # Whisper sets max_length=448 internally; max_new_tokens overrides it.
        # Setting max_length explicitly causes a warning — let max_new_tokens alone control it.
        generate_kwargs = dict(
            num_beams=beam_size,
            max_new_tokens=440,
        )
        if attn_mask is not None:
            generate_kwargs["attention_mask"] = attn_mask
        # Only add our logit processor if it won't conflict with Whisper's internal ones.
        # We add it AFTER Whisper builds its own processor list via suppress_tokens handling.
        if logit_processors:
            generate_kwargs["logits_processor"] = logit_processors
        # New transformers API: pass language/task directly
        try:
            with torch.no_grad():
                generated_ids = model.generate(
                    inputs,
                    language=lang,
                    task="transcribe",
                    **generate_kwargs,
                )
        except TypeError:
            # Older transformers: fall back to forced_decoder_ids
            forced_ids = processor.get_decoder_prompt_ids(
                language=lang, task="transcribe")
            with torch.no_grad():
                generated_ids = model.generate(
                    inputs,
                    forced_decoder_ids=forced_ids,
                    **generate_kwargs,
                )

        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        full_transcript_parts.append(text.strip())

    full_text = " ".join(full_transcript_parts)

    # WER computation (jiwer)
    wer_en = wer_hi = 0.0
    try:
        import jiwer
        if ground_truth_en:
            wer_en = jiwer.wer(ground_truth_en, full_text)
        if ground_truth_hi:
            wer_hi = jiwer.wer(ground_truth_hi, full_text)
    except ImportError:
        logger.warning("jiwer not installed; WER not computed.")

    return {
        "text": full_text,
        "segments": segments,
        "wer_en": wer_en,
        "wer_hi": wer_hi,
    }


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _build_language_segments(
    frame_labels: np.ndarray,
    hop_s: float,
    min_dur_s: float = 0.5,
) -> List[Dict]:
    """Convert frame-level labels to contiguous {lang, start, end} segments."""
    if len(frame_labels) == 0:
        return []
    segments = []
    cur_lang  = int(frame_labels[0])
    cur_start = 0.0

    for i in range(1, len(frame_labels)):
        if int(frame_labels[i]) != cur_lang:
            seg_dur = i * hop_s - cur_start
            if seg_dur >= min_dur_s:
                segments.append({
                    "lang":  cur_lang,
                    "start": cur_start,
                    "end":   i * hop_s,
                })
            cur_lang  = int(frame_labels[i])
            cur_start = i * hop_s

    # Last segment
    last_end = len(frame_labels) * hop_s
    if last_end - cur_start >= min_dur_s:
        segments.append({"lang": cur_lang, "start": cur_start, "end": last_end})

    return segments
