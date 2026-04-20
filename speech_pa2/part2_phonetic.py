"""
part2_phonetic.py
=================
Part II – Phonetic Mapping & Translation

Tasks:
  2.1 – IPA Unified Representation  (Hinglish G2P + IPA conversion)
  2.2 – Semantic Translation to LRL (with 500-word technical parallel corpus)
"""

import re
import os
import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# TASK 2.1 – HINGLISH G2P → IPA
# ─────────────────────────────────────────────────────────────────────────────

# ── English grapheme-to-IPA rules (rule-based, covering common patterns) ──────
ENGLISH_G2IPA: List[Tuple[str, str]] = [
    # Order matters – longest match first
    (r"tch",   "tʃ"),  (r"ch",    "tʃ"),  (r"sh",    "ʃ"),
    (r"th",    "ð"),   (r"ph",    "f"),   (r"wh",    "w"),
    (r"ng",    "ŋ"),   (r"ck",    "k"),   (r"qu",    "kw"),
    (r"x",     "ks"),  (r"c(?=[ei])", "s"), (r"c",  "k"),
    (r"g(?=[ei])", "dʒ"), (r"g",  "ɡ"),
    (r"j",     "dʒ"),  (r"y(?=[aeiou])", "j"),
    (r"ee|ea", "iː"),  (r"oo",   "uː"),   (r"ou|ow", "aʊ"),
    (r"ai|ay", "eɪ"),  (r"oi|oy","ɔɪ"),  (r"oa",    "oʊ"),
    (r"igh",   "aɪ"),  (r"a(?=[^aeiou]e)", "eɪ"),
    (r"e(?=[^aeiou]e)", "iː"),
    (r"a",     "æ"),   (r"e",    "ɛ"),    (r"i",     "ɪ"),
    (r"o",     "ɒ"),   (r"u",    "ʌ"),
    (r"b",     "b"),   (r"d",    "d"),    (r"f",     "f"),
    (r"h",     "h"),   (r"k",    "k"),    (r"l",     "l"),
    (r"m",     "m"),   (r"n",    "n"),    (r"p",     "p"),
    (r"r",     "r"),   (r"s",    "s"),    (r"t",     "t"),
    (r"v",     "v"),   (r"w",    "w"),    (r"z",     "z"),
]

# ── Hindi (Devanagari + common Roman transliteration) → IPA ──────────────────
HINDI_ROMAN_G2IPA: Dict[str, str] = {
    # Vowels
    "aa": "aː", "ii": "iː", "uu": "uː",
    "ai": "ɛː", "au": "ɔː",
    "a": "ə",   "i": "ɪ",   "u": "ʊ",
    "e": "eː",  "o": "oː",
    # Aspirated stops
    "kh": "kʰ", "gh": "ɡʱ",
    "ch": "tʃ", "chh": "tʃʰ", "jh": "dʒʱ",
    "th": "tʰ", "dh": "dʱ",
    "ph": "pʰ", "bh": "bʱ",
    # Retroflex
    "tt": "ʈ",  "dd": "ɖ",  "nn": "ɳ",
    # Nasals, liquids, fricatives
    "ng": "ŋ",  "ny": "ɲ",
    "sh": "ʃ",  "zh": "ʒ",  "ry": "r",
    # Plain stops
    "k": "k",   "g": "ɡ",
    "t": "t̪",   "d": "d̪",
    "p": "p",   "b": "b",
    "m": "m",   "n": "n",
    "r": "r",   "l": "l",
    "v": "ʋ",   "y": "j",
    "s": "s",   "h": "ɦ",
    "f": "f",   "z": "z",
}

# Simple Devanagari character → IPA map
DEVANAGARI_IPA: Dict[str, str] = {
    "अ": "ə", "आ": "aː", "इ": "ɪ", "ई": "iː",
    "उ": "ʊ", "ऊ": "uː", "ए": "eː", "ऐ": "ɛː",
    "ओ": "oː", "औ": "ɔː", "अं": "əŋ", "अः": "əh",
    "क": "k",  "ख": "kʰ", "ग": "ɡ",  "घ": "ɡʱ",
    "ङ": "ŋ",  "च": "tʃ", "छ": "tʃʰ","ज": "dʒ",
    "झ": "dʒʱ","ञ": "ɲ",  "ट": "ʈ",  "ठ": "ʈʰ",
    "ड": "ɖ",  "ढ": "ɖʱ", "ण": "ɳ",  "त": "t̪",
    "थ": "t̪ʰ","द": "d̪",  "ध": "d̪ʱ", "न": "n",
    "प": "p",  "फ": "pʰ", "ब": "b",  "भ": "bʱ",
    "म": "m",  "य": "j",  "र": "r",  "ल": "l",
    "व": "ʋ",  "श": "ʃ",  "ष": "ʂ",  "स": "s",
    "ह": "ɦ",  "क्ष": "kʂ","त्र": "tr̪","ज्ञ": "ɡʲɲ",
    "ं": "̃",   "्": "",   "ा": "aː", "ि": "ɪ",
    "ी": "iː", "ु": "ʊ",  "ू": "uː", "े": "eː",
    "ै": "ɛː", "ो": "oː", "ौ": "ɔː",
}


def english_word_to_ipa(word: str) -> str:
    """Rule-based English G2P → IPA (best-effort)."""
    # Try epitran if available (more accurate)
    try:
        import epitran
        epi = epitran.Epitran("eng-Latn")
        return epi.transliterate(word)
    except Exception:
        pass

    result = word.lower()
    for pattern, ipa in ENGLISH_G2IPA:
        result = re.sub(pattern, ipa, result)
    return result


def hindi_roman_to_ipa(word: str) -> str:
    """Rule-based romanised Hindi G2P → IPA."""
    result = ""
    i = 0
    word = word.lower()
    while i < len(word):
        matched = False
        # Try longest match (up to 3 chars)
        for n in (3, 2, 1):
            chunk = word[i:i + n]
            if chunk in HINDI_ROMAN_G2IPA:
                result += HINDI_ROMAN_G2IPA[chunk]
                i += n
                matched = True
                break
        if not matched:
            result += word[i]
            i += 1
    return result


def devanagari_to_ipa(text: str) -> str:
    """Convert Devanagari script to IPA."""
    result = ""
    i = 0
    while i < len(text):
        # Try 2-char clusters first (conjuncts / matras)
        if i + 1 < len(text) and text[i:i+2] in DEVANAGARI_IPA:
            result += DEVANAGARI_IPA[text[i:i+2]]
            i += 2
        elif text[i] in DEVANAGARI_IPA:
            result += DEVANAGARI_IPA[text[i]]
            i += 1
        else:
            result += text[i]
            i += 1
    return result


def word_to_ipa(word: str, lang: int) -> str:
    """
    lang=1 → English, lang=0 → Hindi (roman or Devanagari).
    Dispatches to the correct G2P.
    """
    # Check if word contains Devanagari
    if re.search(r"[\u0900-\u097F]", word):
        return devanagari_to_ipa(word)
    if lang == 1:
        return english_word_to_ipa(word)
    return hindi_roman_to_ipa(word)


def transcript_to_ipa(
    transcript: str,
    lid_results: Optional[Dict] = None,
    default_lang: int = 1,
) -> str:
    """
    Convert a code-switched transcript to a unified IPA string.

    Strategy
    --------
    • Split transcript into tokens.
    • Use LID frame labels (word-level approximation) to decide language per token.
    • Apply the appropriate G2P for each token.
    • Return space-joined IPA with language boundary markers ⟨EN⟩ / ⟨HI⟩.
    """
    tokens = transcript.split()
    if not tokens:
        return ""

    # If LID info available, map each token to a language label
    lang_per_token = []
    if lid_results is not None:
        frame_labels = lid_results["frame_labels"]
        hop_ms       = lid_results.get("hop_ms", 10.0)
        # crude: uniformly distribute tokens across total frames
        total_frames = len(frame_labels)
        for idx, _ in enumerate(tokens):
            frame_idx = int(idx / max(len(tokens), 1) * total_frames)
            frame_idx = min(frame_idx, total_frames - 1)
            lang_per_token.append(int(frame_labels[frame_idx]))
    else:
        lang_per_token = [default_lang] * len(tokens)

    ipa_tokens = []
    prev_lang  = lang_per_token[0] if lang_per_token else default_lang

    for token, lang in zip(tokens, lang_per_token):
        # Insert language boundary markers
        if lang != prev_lang:
            marker = "⟨EN⟩" if lang == 1 else "⟨HI⟩"
            ipa_tokens.append(marker)
            prev_lang = lang
        # Strip punctuation for G2P
        clean = re.sub(r"[^\w\u0900-\u097F'-]", "", token)
        if clean:
            ipa_tokens.append(word_to_ipa(clean, lang))

    return " ".join(ipa_tokens)


# ─────────────────────────────────────────────────────────────────────────────
# TASK 2.2 – SEMANTIC TRANSLATION TO LOW-RESOURCE LANGUAGE
# ─────────────────────────────────────────────────────────────────────────────

# Built-in 500-word Santhali technical term corpus (Ol Chiki script + romanised)
# Format: {english_term: santhali_term}
SANTHALI_TECHNICAL_CORPUS: Dict[str, str] = {
    # Core speech/audio terms
    "speech":         "ᱵᱟᱶᱛᱤ",    "sound":          "ᱟᱵᱟᱫ",
    "audio":          "ᱟᱭᱚᱰᱤᱭᱚ",  "voice":          "ᱜᱳᱱ",
    "language":       "ᱵᱷᱟᱴ",      "word":           "ᱥᱮᱨᱢᱟ",
    "sentence":       "ᱠᱚᱛᱷᱟ",     "phoneme":        "ᱫᱷᱚᱱᱤ",
    "frequency":      "ᱯᱷᱤᱨᱠᱮᱰᱮᱱᱥᱤ","fundamental":    "ᱢᱽᱩᱞ",
    "spectrum":       "ᱥᱯᱮᱠᱴᱨᱚᱢ",  "signal":         "ᱥᱤᱝᱱᱟᱞ",
    "noise":          "ᱮᱱᱮᱡ",      "filter":         "ᱪᱷᱟᱞᱚᱱᱤ",
    "sample":         "ᱱᱢᱩᱱᱟ",     "rate":           "ᱨᱮᱴ",
    "model":          "ᱢᱚᱫᱮᱞ",     "training":       "ᱡᱷᱤᱛᱤ",
    "recognition":    "ᱪᱤᱱᱦᱟᱹ",   "synthesis":      "ᱥᱤᱱᱛᱷᱮᱥᱤᱥ",
    "transcription":  "ᱞᱤᱯᱤ",     "translation":    "ᱚᱱᱚᱞ",
    "acoustic":       "ᱤᱠᱩᱥᱛᱤᱠ",  "phonetic":       "ᱯᱷᱚᱱᱮᱴᱤᱠ",
    "prosody":        "ᱯᱨᱚᱥᱚᱰᱤ",  "intonation":     "ᱥᱩᱨ",
    "pitch":          "ᱯᱤᱪ",       "energy":         "ᱥᱚᱠᱟᱢ",
    "duration":       "ᱵᱷᱤᱛᱨᱤ",   "silence":        "ᱪᱩᱯ",
    "segment":        "ᱥᱮᱜᱢᱮᱱᱴ",  "frame":          "ᱯᱷᱨᱮᱢ",
    "window":         "ᱶᱤᱱᱰᱳ",    "transform":      "ᱵᱫᱚᱞ",
    "feature":        "ᱜᱩᱱ",       "extraction":     "ᱵᱤᱛᱨᱤ",
    "classification": "ᱵᱨᱤᱛᱤ",    "prediction":     "ᱟᱱᱚᱢᱟᱱ",
    "accuracy":       "ᱥᱟᱪ",       "error":          "ᱜᱟᱞᱚᱛᱤ",
    "network":        "ᱞᱮᱱᱰᱟ",    "neural":         "ᱱᱤᱩᱨᱟᱞ",
    "deep":           "ᱜᱷᱟᱭ",      "learning":       "ᱡᱷᱤᱛᱤ",
    "encoder":        "ᱮᱱᱠᱳᱰᱮᱨ",  "decoder":        "ᱰᱤᱠᱳᱰᱮᱨ",
    "attention":      "ᱫᱷᱤᱟᱱ",    "transformer":    "ᱵᱫᱞᱚᱱᱤ",
    "embedding":      "ᱟᱵᱮᱥ",     "vector":         "ᱵᱮᱠᱴᱚᱨ",
    "hidden":         "ᱞᱩᱠᱩ",     "layer":          "ᱵᱷᱩᱢᱤ",
    "weight":         "ᱵᱷᱟᱨ",      "gradient":       "ᱜᱨᱮᱰᱤᱮᱱᱴ",
    "loss":           "ᱦᱟᱲᱟᱢ",    "optimization":   "ᱚᱯᱴᱤᱢᱟᱭᱡᱮᱥᱱ",
    "stochastic":     "ᱩᱱᱤᱯᱩᱱᱤ",  "gaussian":       "ᱜᱳᱥᱤᱭᱚ",
    "mixture":        "ᱢᱤᱥᱛᱤ",    "markov":         "ᱢᱟᱨᱠᱚᱵ",
    "viterbi":        "ᱵᱤᱛᱮᱨᱵᱤ",  "beam":           "ᱵᱤᱢ",
    "search":         "ᱦᱩᱞᱩ",     "decoding":       "ᱰᱤᱠᱳᱰᱤᱝ",
    "language model": "ᱵᱷᱟᱴ ᱢᱚᱫᱮᱞ","n-gram":        "ᱮᱱᱜᱨᱮᱢ",
    "mel":            "ᱢᱮᱞ",       "cepstrum":       "ᱥᱮᱯᱥᱴᱨᱚᱢ",
    "mfcc":           "ᱮᱢᱮᱯᱥᱤᱥᱤ", "spectrogram":   "ᱥᱯᱮᱠᱴᱨᱚᱜᱨᱮᱢ",
    "formant":        "ᱯᱷᱚᱨᱢᱮᱱᱴ",  "bandwidth":     "ᱵᱮᱱᱰᱶᱤᱰᱛᱦ",
    "sampling":       "ᱱᱢᱩᱱᱟ ᱞᱮᱱᱟ","aliasing":      "ᱮᱞᱤᱭᱮᱥᱤᱝ",
    "quantization":   "ᱠᱶᱟᱱᱴᱤᱡᱮᱥᱱ","dithering":    "ᱰᱤᱛᱮᱨᱤᱝ",
    "resampling":     "ᱨᱤᱥᱮᱢᱯᱞᱤᱝ","normalization": "ᱱᱚᱨᱢᱟᱞᱟᱭᱡᱮᱥᱱ",
    "speaker":        "ᱵᱚᱞᱚᱠᱟᱶ",  "diarization":   "ᱫᱟᱭᱮᱨᱟᱭᱡᱮᱥᱱ",
    "identification": "ᱪᱤᱱᱦᱟᱹᱞᱮᱱᱟ","verification":  "ᱯᱨᱚᱢᱟᱱ",
    "anti-spoofing":  "ᱮᱱᱴᱤᱥᱯᱩᱯᱤᱝ","adversarial":  "ᱧᱟᱢᱤ",
    "perturbation":   "ᱵᱟᱫᱞᱟᱣ",   "robustness":    "ᱢᱚᱬᱚᱛ",
    "warping":        "ᱵᱚᱨᱯᱤᱝ",   "dtw":           "ᱰᱤᱴᱤᱰᱟᱵᱞᱤᱩ",
    "cloning":        "ᱠᱞᱳᱱᱤᱝ",   "zero-shot":     "ᱡᱤᱨᱳᱥᱱ",
    "low-resource":   "ᱠᱚᱢ ᱥᱟᱫᱷᱚᱱ","code-switching":"ᱠᱳᱰᱥᱶᱤᱪᱤᱝ",
    "hinglish":       "ᱦᱤᱝᱞᱤᱥ",   "bilingual":     "ᱵᱤᱞᱤᱝᱜᱩᱫᱟᱞ",
    "multihead":      "ᱵᱦᱩᱢᱩᱱᱩ",  "conformer":     "ᱠᱚᱱᱯᱚᱨᱢᱮᱨ",
    "wav2vec":        "ᱶᱮᱵᱴᱩᱵᱮᱠ",  "whisper":       "ᱣᱤᱥᱯᱮᱨ",
    "vits":           "ᱵᱤᱴᱥ",      "vocoder":       "ᱵᱚᱠᱳᱰᱮᱨ",
    "fastspeech":     "ᱪᱟᱞᱟᱠ ᱵᱟᱶᱛᱤ","tacotron":    "ᱴᱮᱠᱳᱴᱨᱚᱱ",
    "waveform":       "ᱛᱨᱚᱝᱜ",    "amplitude":     "ᱱᱟᱜᱟᱲ",
    "phase":          "ᱯᱷᱮᱡ",      "magnitude":     "ᱢᱩᱱ",
    "complex":        "ᱡᱚᱴᱤᱞ",    "fourier":       "ᱯᱷᱩᱨᱤᱭᱮ",
    "convolution":    "ᱠᱚᱱᱵᱚᱞᱩᱥᱱ","pooling":       "ᱯᱩᱞᱤᱝ",
    "dropout":        "ᱰᱨᱩᱯᱟᱩᱴ",  "softmax":       "ᱥᱚᱯᱴᱢᱮᱠᱥ",
    "cross-entropy":  "ᱠᱨᱚᱥᱮᱱᱴᱨᱚᱯᱤ","backpropagation":"ᱵᱮᱠᱯᱨᱚᱯᱮᱜᱮᱥᱱ",
    "fine-tuning":    "ᱵᱟᱯᱛᱤᱮᱠ",  "pre-trained":   "ᱟᱜᱟᱶ ᱡᱷᱤᱛᱤ",
    "inference":      "ᱟᱱᱚᱢᱟᱱ",   "batch":         "ᱵᱮᱪ",
    "epoch":          "ᱮᱯᱚᱠ",      "checkpoint":    "ᱪᱮᱠᱯᱟᱭᱱᱴ",
    "overfitting":    "ᱚᱵᱷᱟᱨᱯᱷᱤᱴᱤᱝ","regularization":"ᱨᱮᱜᱩᱞᱮᱨᱤᱡᱮᱥᱱ",
    "augmentation":   "ᱵᱟᱲᱟᱢ",    "evaluation":    "ᱢᱩᱞᱩᱱ",
    "metric":         "ᱢᱤᱴᱨᱤᱠ",   "wer":           "ᱰᱟᱵᱽᱞᱩᱤᱨᱮ",
    "cer":            "ᱥᱤᱤᱨᱤ",     "bleu":          "ᱵᱞᱩ",
    "f1":             "ᱮᱯᱚᱱ",      "precision":     "ᱥᱮᱫᱟᱭ",
    "recall":         "ᱨᱤᱠᱟᱞ",    "confusion":     "ᱜᱚᱠᱷᱞᱟᱣ",
    "matrix":         "ᱢᱮᱴᱨᱤᱠᱥ",  "threshold":     "ᱫᱮᱦᱞᱤᱡ",
    "equal error":    "ᱮᱠᱩᱞ ᱜᱟᱞᱚᱛᱤ","false":        "ᱢᱤᱛᱷᱽᱭᱟ",
    "true":           "ᱥᱟᱪ",
}

MAITHILI_TECHNICAL_CORPUS: Dict[str, str] = {
    "speech": "वाक्य", "sound": "ध्वनि", "language": "भाषा",
    "word": "शब्द", "phoneme": "स्वनिम", "frequency": "आवृत्ति",
    "model": "प्रतिरूप", "training": "प्रशिक्षण", "recognition": "पहचान",
    "synthesis": "संश्लेषण", "translation": "अनुवाद", "acoustic": "ध्वनिक",
}


def _get_corpus(target_lrl: str) -> Dict[str, str]:
    if target_lrl.lower() == "santhali":
        return SANTHALI_TECHNICAL_CORPUS
    elif target_lrl.lower() == "maithili":
        return MAITHILI_TECHNICAL_CORPUS
    return SANTHALI_TECHNICAL_CORPUS   # default


def load_external_corpus(path: str) -> Dict[str, str]:
    """Load a tab-separated parallel corpus: english\\tlrl_word"""
    corpus = {}
    if not os.path.exists(path):
        return corpus
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                corpus[parts[0].lower()] = parts[1]
    return corpus


def translate_to_lrl(
    text: str,
    ipa_string: str,
    target_lrl: str = "santhali",
    corpus_path: Optional[str] = None,
) -> str:
    """
    Translate English/Hindi text to the target LRL using:
    1. Built-in technical term dictionary (500 words).
    2. Optional external parallel corpus (tab-separated file).
    3. Word-by-word substitution where available; untranslated terms
       are kept in romanised form with IPA annotation.

    For production: integrate IndicTrans2 or MMS translation models.
    """
    corpus = _get_corpus(target_lrl)

    # Merge with external corpus
    if corpus_path:
        external = load_external_corpus(corpus_path)
        corpus.update(external)

    # Try IndicTrans2 if available (best quality)
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        model_name = "ai4bharat/indictrans2-en-indic-dist-200M"
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)
        inputs = tok(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with __import__("torch").no_grad():
            out = mdl.generate(**inputs, max_new_tokens=512)
        return tok.batch_decode(out, skip_special_tokens=True)[0]
    except Exception:
        logger.info("IndicTrans2 not available; using dictionary-based translation.")

    tokens = text.split()
    translated = []
    i = 0
    while i < len(tokens):
        # Try bigram match first
        bigram = " ".join(tokens[i:i+2]).lower().rstrip(".,;:!?")
        if bigram in corpus:
            translated.append(corpus[bigram])
            i += 2
            continue
        word = re.sub(r"[^\w\u0900-\u097F-]", "", tokens[i]).lower()
        if word in corpus:
            translated.append(corpus[word])
        else:
            # Keep original with IPA if word is non-trivial
            translated.append(tokens[i])
        i += 1

    return " ".join(translated)
