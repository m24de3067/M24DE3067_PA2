"""
Speech Understanding - Programming Assignment 2
pipeline.py: End-to-end pipeline orchestrator

Usage:
    python pipeline.py --audio original_segment.wav \
                       --ref_voice student_voice_ref.wav \
                       --target_lrl santhali \
                       --output_dir outputs/
"""

import os
import argparse
import logging
import torch
import torchaudio

from part1_stt import (
    denoise_audio,
    run_lid,
    transcribe_constrained
)
from part2_phonetic import (
    transcript_to_ipa,
    translate_to_lrl
)
from part3_tts import (
    extract_speaker_embedding,
    extract_prosody,
    apply_dtw_prosody,
    synthesize_lrl
)
from part4_adversarial import (
    train_antispoofing_cm,
    evaluate_eer,
    fgsm_attack,
    compute_snr
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def run_pipeline(args):
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ── PART I: STT ──────────────────────────────────────────────────────────
    logger.info("=== PART I: Robust Code-Switched Transcription ===")

    logger.info("Task 1.3 – Denoising & Normalisation")
    denoised_path = os.path.join(args.output_dir, "denoised_segment.wav")
    denoise_audio(args.audio, denoised_path, method=args.denoise_method)

    logger.info("Task 1.1 – Multi-Head Language Identification")
    lid_results = run_lid(denoised_path, device=device)
    logger.info(f"LID summary: {lid_results['summary']}")

    logger.info("Task 1.2 – Constrained Decoding with N-gram Logit Bias")
    transcript = transcribe_constrained(
        denoised_path,
        lid_results=lid_results,
        syllabus_path=args.syllabus,
        ngram_order=args.ngram_order,
        device=device
    )
    transcript_path = os.path.join(args.output_dir, "transcript.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript["text"])
    logger.info(f"Transcript saved to {transcript_path}")
    logger.info(f"WER (English segments): {transcript['wer_en']:.4f}")
    logger.info(f"WER (Hindi segments):   {transcript['wer_hi']:.4f}")

    # ── PART II: PHONETIC MAPPING & TRANSLATION ───────────────────────────────
    logger.info("=== PART II: Phonetic Mapping & Translation ===")

    logger.info("Task 2.1 – IPA Unified Representation")
    ipa_string = transcript_to_ipa(transcript["text"], lid_results=lid_results)
    ipa_path = os.path.join(args.output_dir, "transcript_ipa.txt")
    with open(ipa_path, "w", encoding="utf-8") as f:
        f.write(ipa_string)

    logger.info("Task 2.2 – Semantic Translation to LRL")
    lrl_text = translate_to_lrl(
        transcript["text"],
        ipa_string=ipa_string,
        target_lrl=args.target_lrl,
        corpus_path=args.lrl_corpus
    )
    lrl_path = os.path.join(args.output_dir, "lrl_text.txt")
    with open(lrl_path, "w", encoding="utf-8") as f:
        f.write(lrl_text)

    # ── PART III: ZERO-SHOT TTS ───────────────────────────────────────────────
    logger.info("=== PART III: Zero-Shot Cross-Lingual Voice Cloning ===")

    logger.info("Task 3.1 – Speaker Embedding Extraction")
    speaker_emb = extract_speaker_embedding(args.ref_voice, device=device)

    logger.info("Task 3.2 – Prosody Warping via DTW")
    src_prosody = extract_prosody(args.audio)
    synth_raw_path = os.path.join(args.output_dir, "synth_raw.wav")
    synth_warped_path = os.path.join(args.output_dir, "output_LRL_cloned.wav")

    synth_raw = synthesize_lrl(
        lrl_text,
        speaker_emb=speaker_emb,
        device=device,
        output_path=synth_raw_path
    )
    apply_dtw_prosody(
        synth_raw_path,
        src_prosody=src_prosody,
        output_path=synth_warped_path,
        device=device
    )
    logger.info(f"Final synthesized lecture saved to {synth_warped_path}")

    # ── PART IV: ADVERSARIAL ROBUSTNESS & SPOOFING DETECTION ──────────────────
    logger.info("=== PART IV: Adversarial Robustness & Spoofing Detection ===")

    logger.info("Task 4.1 – Anti-Spoofing Classifier")
    cm_model = train_antispoofing_cm(
        bona_fide_path=args.ref_voice,
        spoof_path=synth_warped_path,
        feature=args.cm_feature,
        device=device
    )
    eer = evaluate_eer(cm_model, args.ref_voice, synth_warped_path, device=device)
    logger.info(f"Anti-Spoofing EER: {eer:.4f}")

    logger.info("Task 4.2 – Adversarial Noise Injection (FGSM)")
    adv_results = fgsm_attack(
        audio_path=denoised_path,
        lid_model_path=lid_results["model_path"],
        target_snr_db=args.adv_snr_db,
        device=device
    )
    logger.info(
        f"Min epsilon to flip LID: {adv_results['min_epsilon']:.6f} | "
        f"SNR achieved: {adv_results['snr_db']:.2f} dB"
    )

    # ── SUMMARY REPORT ────────────────────────────────────────────────────────
    summary = {
        "wer_en": transcript["wer_en"],
        "wer_hi": transcript["wer_hi"],
        "lid_f1": lid_results["f1"],
        "lid_switch_precision_ms": lid_results["switch_precision_ms"],
        "eer": eer,
        "min_adv_epsilon": adv_results["min_epsilon"],
        "adv_snr_db": adv_results["snr_db"],
    }
    logger.info("=== FINAL METRICS ===")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")

    import json
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def parse_args():
    p = argparse.ArgumentParser(description="Speech PA2 Pipeline")
    p.add_argument("--audio",          required=True,  help="Source lecture WAV (10 min)")
    p.add_argument("--ref_voice",      required=True,  help="Student reference voice (60s WAV)")
    p.add_argument("--target_lrl",     default="santhali", help="Target low-resource language")
    p.add_argument("--output_dir",     default="outputs/")
    p.add_argument("--syllabus",       default="data/syllabus.txt")
    p.add_argument("--lrl_corpus",     default="data/lrl_corpus.txt")
    p.add_argument("--denoise_method", default="deepfilternet",
                   choices=["deepfilternet", "spectral_subtraction"])
    p.add_argument("--ngram_order",    type=int, default=3)
    p.add_argument("--cm_feature",     default="lfcc", choices=["lfcc", "cqcc"])
    p.add_argument("--adv_snr_db",     type=float, default=40.0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
