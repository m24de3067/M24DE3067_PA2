"""
train_lid.py
============
Standalone training script for the Multi-Head LID model (Task 1.1).

Usage
-----
python train_lid.py \
    --data_dir data/lid_dataset/ \
    --output   checkpoints/lid_model.pt \
    --epochs   50 \
    --lr       1e-3

Dataset format
--------------
data/lid_dataset/
  hindi/   *.wav   (Hindi-only utterances, ≥5 s)
  english/ *.wav   (English-only utterances, ≥5 s)

Label convention:  0 = Hindi,  1 = English
"""

import os
import argparse
import glob
import logging
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from audio_io import load_audio, save_audio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import f1_score

from part1_stt import MultiHeadLIDModel, extract_log_mel

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SR = 16_000
MAX_FRAMES = 1000   # ~10 s


class LIDDataset(Dataset):
    """
    Frame-level LID dataset.
    Each sample: log-Mel tensor (T, 80) + label tensor (T,) with 0 or 1.
    For monolingual files the entire sequence gets the same label.
    """

    def __init__(self, samples: List[Tuple[str, int]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, lang_id = self.samples[idx]
        waveform, sr = load_audio(path)
        if sr != SR:
            waveform = T.Resample(orig_freq=sr, new_freq=SR)(waveform)

        log_mel = extract_log_mel(waveform, SR).squeeze(0)   # (T, 80)
        T_len   = log_mel.shape[0]

        # Trim / pad to MAX_FRAMES
        if T_len >= MAX_FRAMES:
            log_mel = log_mel[:MAX_FRAMES]
            T_len   = MAX_FRAMES
        else:
            pad_len  = MAX_FRAMES - T_len
            log_mel  = F.pad(log_mel, (0, 0, 0, pad_len))

        labels = torch.full((MAX_FRAMES,), lang_id, dtype=torch.long)
        return log_mel, labels   # (MAX_FRAMES, 80), (MAX_FRAMES,)


def build_dataset(data_dir: str) -> Dataset:
    samples = []
    for lang_id, lang_name in [(0, "hindi"), (1, "english")]:
        folder = os.path.join(data_dir, lang_name)
        if not os.path.isdir(folder):
            logger.warning(f"Folder not found: {folder}")
            continue
        wavs = glob.glob(os.path.join(folder, "*.wav"))
        logger.info(f"{lang_name}: {len(wavs)} files")
        for w in wavs:
            samples.append((w, lang_id))
    return LIDDataset(samples)


def evaluate_f1(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits, _ = model(xb)
            preds = logits.argmax(dim=-1).cpu().numpy().flatten()
            labs  = yb.numpy().flatten()
            all_preds.extend(preds.tolist())
            all_labels.extend(labs.tolist())
    return f1_score(all_labels, all_preds, average="weighted")


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    full_ds  = build_dataset(args.data_dir)
    n_val    = max(1, int(0.15 * len(full_ds)))
    n_train  = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=2)

    model = MultiHeadLIDModel().to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr,
        steps_per_epoch=len(train_loader),
        epochs=args.epochs
    )

    best_f1 = 0.0
    os.makedirs(os.path.dirname(args.output) or "checkpoints", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()

            logits_lang, logits_cs = model(xb)   # (B, T, 2)

            # Lang classification loss (main)
            loss_lang = F.cross_entropy(
                logits_lang.view(-1, 2), yb.view(-1)
            )
            # Code-switch boundary detection (aux) — derive from label shifts
            cs_labels = (yb[:, 1:] != yb[:, :-1]).long()   # (B, T-1)
            cs_labels = F.pad(cs_labels, (0, 1))              # (B, T)
            loss_cs = F.cross_entropy(logits_cs.view(-1, 2), cs_labels.view(-1))

            loss = loss_lang + 0.2 * loss_cs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            epoch_loss += loss.item()

        val_f1 = evaluate_f1(model, val_loader, device)
        logger.info(
            f"Epoch {epoch:3d}/{args.epochs}  "
            f"loss={epoch_loss/len(train_loader):.4f}  val_F1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), args.output)
            logger.info(f"  → Best model saved (F1={best_f1:.4f})")

    logger.info(f"Training complete. Best val F1 = {best_f1:.4f}")
    if best_f1 < 0.85:
        logger.warning(
            "Val F1 < 0.85. Consider more data, longer training, or "
            "pre-trained feature extractor (Wav2Vec 2.0 features)."
        )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   required=True)
    p.add_argument("--output",     default="checkpoints/lid_model.pt")
    p.add_argument("--epochs",     type=int,   default=50)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--batch_size", type=int,   default=8)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
