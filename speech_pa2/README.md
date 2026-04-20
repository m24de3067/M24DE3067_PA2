# Speech Understanding – Programming Assignment 2
### Hinglish Code-Switched Lecture Transcription & LRL Re-Synthesis Pipeline

---

## Quick Start (All Operating Systems)

```bash
# Step 1 — clone / extract the zip, then:
python setup.py          # auto-detects OS, installs everything

# Step 2 — run the full pipeline
bash RUN_PA2.sh          # Mac / Linux
RUN_PA2.bat              # Windows (double-click)
```

---

## OS-Specific Setup

| OS | Setup Script | Run Script |
|----|-------------|------------|
| **Windows 10/11** | `SETUP_WINDOWS.bat` (double-click) OR `python setup.py` | `RUN_PA2.bat` |
| **macOS (Intel)** | `bash SETUP_MAC.sh` OR `python setup.py` | `bash RUN_PA2.sh` |
| **macOS (M1/M2/M3)** | `bash SETUP_MAC.sh` OR `python setup.py` | `bash RUN_PA2.sh` |
| **Ubuntu / Debian** | `bash SETUP_LINUX.sh` OR `python setup.py` | `bash RUN_PA2.sh` |
| **Fedora / RHEL** | `bash SETUP_LINUX.sh` OR `python setup.py` | `bash RUN_PA2.sh` |
| **Arch Linux** | `bash SETUP_LINUX.sh` OR `python setup.py` | `bash RUN_PA2.sh` |

**Recommended:** Use `python setup.py` — it works on every OS automatically.

---

## Prerequisites (installed automatically by setup scripts)

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.9 – 3.11 | Runtime |
| PyTorch | ≥ 2.1 | Deep learning |
| ffmpeg | any recent | Audio conversion |
| yt-dlp | latest | YouTube download |

---

## Repository Structure

```
speech_pa2/
├── setup.py               ← Universal setup (ALL OS)
├── SETUP_WINDOWS.bat      ← Windows-only setup
├── SETUP_MAC.sh           ← macOS-only setup
├── SETUP_LINUX.sh         ← Linux-only setup
├── RUN_ME.py              ← Interactive pipeline runner
├── pipeline.py            ← End-to-end orchestrator
├── part1_stt.py           ← Task 1.1–1.3: LID, STT, Denoising
├── part2_phonetic.py      ← Task 2.1–2.2: IPA, Translation
├── part3_tts.py           ← Task 3.1–3.3: Embedding, DTW, TTS
├── part4_adversarial.py   ← Task 4.1–4.2: Anti-spoof, FGSM
├── train_lid.py           ← LID model training
├── download_dataset.py    ← YouTube segment downloader
├── requirements.txt
├── data/
│   ├── syllabus.txt       ← N-gram LM training data
│   └── lrl_corpus.txt     ← 500-word Santhali corpus
└── Implementation_Note.pdf
```

---

## Running the Pipeline

```bash
python RUN_ME.py                             # full interactive run

# Skip steps already completed:
python RUN_ME.py --skip_download             # have original_segment.wav
python RUN_ME.py --skip_record               # have student_voice_ref.wav
python RUN_ME.py --skip_train                # have checkpoints/lid_model.pt
python RUN_ME.py --skip_download --skip_record --skip_train
```

### Phases executed

| Phase | Task | Output |
|-------|------|--------|
| 0 | Install dependencies | pa2_env/ |
| 1 | Download YouTube lecture (2h20m–2h54m) | original_segment.wav |
| 2 | Record 60s voice reference | student_voice_ref.wav |
| 3 | Train LID model | checkpoints/lid_model.pt |
| 4 | Run Parts I→IV | outputs/ |
| 5 | Metrics & submission checklist | outputs/metrics.json |

---

## Evaluation Metrics (Passing Criteria)

| Metric | Target |
|--------|--------|
| WER (English) | < 15% |
| WER (Hindi) | < 25% |
| LID F1 | ≥ 0.85 |
| Switch timestamp precision | < 200 ms |
| Anti-Spoof EER | < 10% |
| Adversarial SNR | ≥ 40 dB |

---

## LID Training Data (for F1 ≥ 0.85)

```
data/lid_dataset/
  hindi/    *.wav    ← Hindi-only utterances
  english/  *.wav    ← English-only utterances
```

Free datasets:
- Hindi: https://www.openslr.org/103/
- English: https://www.openslr.org/12/ (LibriSpeech)

---

## References

1. Radford et al. (2023). Whisper. ICML.
2. Snyder et al. (2018). X-Vectors. ICASSP.
3. Kim et al. (2021). VITS. ICML.
4. Goodfellow et al. (2015). FGSM. ICLR.
5. Brants et al. (2007). Stupid Back-off. EMNLP.
6. AI4Bharat (2023). IndicTrans2. arXiv.
7. Das et al. (2020). LFCC/CQCC anti-spoofing. ASVspoof.
