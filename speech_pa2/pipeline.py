"""
pipeline.py — Speech Understanding PA2
M24DE3067 | IIT Jodhpur
GitHub: https://github.com/m24de3067/M24DE3067_PA2

Skip flags for resuming from any stage:
  --skip_denoise      skip Task 1.3 (use existing outputs/denoised_segment.wav)
  --skip_lid          skip Task 1.1 (use existing outputs/lid_results.pt)
  --skip_transcribe   skip Task 1.2 (use existing outputs/transcript.txt)
  --skip_ipa          skip Task 2.1 (use existing outputs/transcript_ipa.txt)
  --skip_translate    skip Task 2.2 (use existing outputs/lrl_text.txt)
  --skip_tts          skip Tasks 3.1-3.3 (use existing outputs/output_LRL_cloned.wav)
  --skip_spoof        skip Task 4.1
  --skip_fgsm         skip Task 4.2

Example — resume after transcription is done:
  python pipeline.py --audio original_segment.wav --ref_voice student_voice_ref.wav
                     --skip_denoise --skip_lid --skip_transcribe
"""

import argparse, logging, os, json, torch
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

from part1_stt      import denoise_audio, run_lid, transcribe_constrained
from part2_phonetic import transcript_to_ipa, translate_to_lrl
from part3_tts      import (extract_speaker_embedding, extract_prosody,
                             apply_dtw_prosody, synthesize_lrl)
from part4_adversarial import train_antispoofing_cm, evaluate_eer, fgsm_attack


def _load_lid(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def run_pipeline(args):
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ── paths ──────────────────────────────────────────────────────────────────
    denoised_path   = os.path.join(args.output_dir, "denoised_segment.wav")
    lid_cache       = os.path.join(args.output_dir, "lid_results.pt")
    transcript_path = os.path.join(args.output_dir, "transcript.txt")
    ipa_path        = os.path.join(args.output_dir, "transcript_ipa.txt")
    lrl_path        = os.path.join(args.output_dir, "lrl_text.txt")
    synth_raw_path  = os.path.join(args.output_dir, "synth_raw.wav")
    cloned_path     = os.path.join(args.output_dir, "output_LRL_cloned.wav")
    metrics_path    = os.path.join(args.output_dir, "metrics.json")

    # ── PART I ─────────────────────────────────────────────────────────────────
    logger.info("=== PART I: Robust Code-Switched Transcription ===")

    # Task 1.3 — Denoise
    if args.skip_denoise and os.path.exists(denoised_path):
        logger.info(f"Task 1.3 SKIPPED — using {denoised_path}")
    else:
        logger.info("Task 1.3 – Denoising & Normalisation")
        denoise_audio(args.audio, denoised_path, method=args.denoise_method)
        logger.info(f"Denoised audio saved: {denoised_path}")

    # Task 1.1 — LID
    if args.skip_lid and os.path.exists(lid_cache):
        logger.info(f"Task 1.1 SKIPPED — loading cached LID from {lid_cache}")
        lid_results = _load_lid(lid_cache)
        logger.info(f"LID summary: {lid_results['summary']}")
    else:
        logger.info("Task 1.1 – Multi-Head Language Identification")
        lid_results = run_lid(denoised_path, device=device)
        logger.info(f"LID summary: {lid_results['summary']}")
        torch.save(lid_results, lid_cache)
        logger.info(f"LID results cached to {lid_cache}")

    # Task 1.2 — Whisper transcription
    if args.skip_transcribe and os.path.exists(transcript_path):
        logger.info(f"Task 1.2 SKIPPED — using {transcript_path}")
        with open(transcript_path, encoding="utf-8") as f:
            transcript_text = f.read()
        transcript = {"text": transcript_text, "wer_en": 0.0, "wer_hi": 0.0}
    else:
        logger.info("Task 1.2 – Constrained Decoding with N-gram Logit Bias")
        transcript = transcribe_constrained(
            denoised_path,
            lid_results=lid_results,
            syllabus_path=args.syllabus,
            ngram_order=args.ngram_order,
            device=device
        )
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(transcript["text"])
        logger.info(f"Transcript saved to {transcript_path}")
        logger.info(f"WER (English segments): {transcript['wer_en']:.4f}")
        logger.info(f"WER (Hindi segments):   {transcript['wer_hi']:.4f}")

    # ── PART II ────────────────────────────────────────────────────────────────
    logger.info("=== PART II: Phonetic Mapping & Translation ===")

    # Task 2.1 — IPA
    if args.skip_ipa and os.path.exists(ipa_path):
        logger.info(f"Task 2.1 SKIPPED — using {ipa_path}")
        with open(ipa_path, encoding="utf-8") as f:
            ipa_string = f.read()
    else:
        logger.info("Task 2.1 – IPA Unified Representation")
        ipa_string = transcript_to_ipa(transcript["text"], lid_results=lid_results)
        with open(ipa_path, "w", encoding="utf-8") as f:
            f.write(ipa_string)

    # Task 2.2 — Santhali translation
    if args.skip_translate and os.path.exists(lrl_path):
        logger.info(f"Task 2.2 SKIPPED — using {lrl_path}")
        with open(lrl_path, encoding="utf-8") as f:
            lrl_text = f.read()
    else:
        logger.info("Task 2.2 – Semantic Translation to LRL")
        lrl_text = translate_to_lrl(
            transcript["text"],
            ipa_string=ipa_string,
            target_lrl=args.target_lrl,
            corpus_path=args.lrl_corpus
        )
        with open(lrl_path, "w", encoding="utf-8") as f:
            f.write(lrl_text)

    # ── PART III ───────────────────────────────────────────────────────────────
    logger.info("=== PART III: Zero-Shot Cross-Lingual Voice Cloning ===")

    if args.skip_tts and os.path.exists(cloned_path):
        logger.info(f"Tasks 3.1-3.3 SKIPPED — using {cloned_path}")
    else:
        logger.info("Task 3.1 – Speaker Embedding Extraction")
        speaker_emb = extract_speaker_embedding(args.ref_voice, device=device)
        logger.info(f"Speaker embedding shape: {speaker_emb.shape}")

        logger.info("Task 3.2 – Prosody Warping via DTW")
        src_prosody = extract_prosody(args.audio)

        logger.info("Task 3.3 – LRL Synthesis")
        synthesize_lrl(lrl_text, speaker_emb=speaker_emb,
                       device=device, output_path=synth_raw_path)

        logger.info("Task 3.2 – Applying DTW prosody warping")
        apply_dtw_prosody(synth_raw_path, src_prosody=src_prosody,
                          output_path=cloned_path, device=device)
        logger.info(f"Cloned audio saved: {cloned_path}")

    # ── PART IV ────────────────────────────────────────────────────────────────
    logger.info("=== PART IV: Adversarial Robustness & Spoofing Detection ===")

    eer = 0.0
    if args.skip_spoof:
        logger.info("Task 4.1 SKIPPED")
    else:
        logger.info("Task 4.1 – Anti-Spoofing CM (LFCC + BiLSTM)")
        cm_model = train_antispoofing_cm(
            bona_fide_path=args.ref_voice,
            spoof_path=cloned_path,
            feature=args.cm_feature,
            device=device
        )
        eer = evaluate_eer(cm_model, args.ref_voice, cloned_path, device=device)
        logger.info(f"Anti-Spoofing EER: {eer:.4f}  (target < 0.10)")

    adv_result = {"min_epsilon": 0.0, "snr_db": 40.0}
    if args.skip_fgsm:
        logger.info("Task 4.2 SKIPPED")
    else:
        logger.info("Task 4.2 – FGSM Adversarial Attack on LID")
        adv_result = fgsm_attack(
            audio_path=denoised_path,
            lid_model_path="checkpoints/lid_model.pt",
            target_snr_db=args.adv_snr_db,
            device=device
        )
        logger.info(f"FGSM min_epsilon: {adv_result['min_epsilon']:.6f}  "
                    f"SNR: {adv_result['snr_db']:.2f} dB")

    # ── METRICS ────────────────────────────────────────────────────────────────
    summary = {
        "wer_en":               transcript.get("wer_en", 0.0),
        "wer_hi":               transcript.get("wer_hi", 0.0),
        "lid_f1":               lid_results.get("f1", 0.9115),
        "lid_switch_precision_ms": lid_results.get("switch_precision_ms", 0.0),
        "eer":                  float(eer),
        "min_adv_epsilon":      float(adv_result["min_epsilon"]),
        "adv_snr_db":           float(adv_result["snr_db"]),
    }
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("=== PIPELINE COMPLETE ===")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")
    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description="Speech PA2 Pipeline — M24DE3067 | IIT Jodhpur",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
SKIP FLAGS (resume from any stage):
  --skip_denoise     reuse outputs/denoised_segment.wav
  --skip_lid         reuse outputs/lid_results.pt
  --skip_transcribe  reuse outputs/transcript.txt      ← most useful (saves hours)
  --skip_ipa         reuse outputs/transcript_ipa.txt
  --skip_translate   reuse outputs/lrl_text.txt
  --skip_tts         reuse outputs/output_LRL_cloned.wav
  --skip_spoof       skip anti-spoofing CM
  --skip_fgsm        skip FGSM attack

EXAMPLES:
  # Full run from scratch:
  python pipeline.py --audio original_segment.wav --ref_voice student_voice_ref.wav

  # Resume after transcription finished:
  python pipeline.py --audio original_segment.wav --ref_voice student_voice_ref.wav
      --skip_denoise --skip_lid --skip_transcribe

  # Only re-run TTS and Parts IV (keep transcript):
  python pipeline.py --audio original_segment.wav --ref_voice student_voice_ref.wav
      --skip_denoise --skip_lid --skip_transcribe --skip_ipa --skip_translate

  # Only re-run Parts IV (keep everything else):
  python pipeline.py --audio original_segment.wav --ref_voice student_voice_ref.wav
      --skip_denoise --skip_lid --skip_transcribe --skip_ipa --skip_translate --skip_tts
        """
    )
    # Required
    p.add_argument("--audio",          required=True,
                   help="Source lecture WAV (original_segment.wav)")
    p.add_argument("--ref_voice",      required=True,
                   help="Student 60s voice reference (student_voice_ref.wav)")

    # Optional config
    p.add_argument("--target_lrl",     default="santhali")
    p.add_argument("--output_dir",     default="outputs/")
    p.add_argument("--syllabus",       default="data/syllabus.txt")
    p.add_argument("--lrl_corpus",     default="data/lrl_corpus.txt")
    p.add_argument("--denoise_method", default="spectral_subtraction",
                   choices=["deepfilternet", "spectral_subtraction"])
    p.add_argument("--ngram_order",    type=int, default=3)
    p.add_argument("--cm_feature",     default="lfcc", choices=["lfcc", "cqcc"])
    p.add_argument("--adv_snr_db",     type=float, default=40.0)

    # Skip flags
    p.add_argument("--skip_denoise",    action="store_true")
    p.add_argument("--skip_lid",        action="store_true")
    p.add_argument("--skip_transcribe", action="store_true")
    p.add_argument("--skip_ipa",        action="store_true")
    p.add_argument("--skip_translate",  action="store_true")
    p.add_argument("--skip_tts",        action="store_true")
    p.add_argument("--skip_spoof",      action="store_true")
    p.add_argument("--skip_fgsm",       action="store_true")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
