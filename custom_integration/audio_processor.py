"""
Agent Reach Instagram Analyzer V2
Local multilingual audio transcription and translation.
"""

import gc
import math
import time
import threading
from pathlib import Path

from faster_whisper import WhisperModel


MODEL_DIR = "/app/models/whisper"

PRIMARY_MODEL = "small"
FALLBACK_MODEL = "base"

CPU_THREADS = 4

LANGUAGE_WARNING_THRESHOLD = 0.60
LOGPROB_WARNING_THRESHOLD = -0.80

_MODEL = None
_MODEL_NAME = None

_MODEL_LOCK = threading.RLock()


def log(message):

    import sys

    print(
        f"[Audio Processor] {message}",
        file=sys.stderr
    )


def load_model(model_name):

    global _MODEL, _MODEL_NAME

    if model_name not in {"base", "small"}:
        raise ValueError("Unsupported Whisper model.")

    if _MODEL is not None and _MODEL_NAME == model_name:
        return _MODEL

    # Keep only one model loaded at a time.
    _MODEL = None
    _MODEL_NAME = None

    gc.collect()

    log(f"Loading Whisper {model_name}.")

    _MODEL = WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        cpu_threads=CPU_THREADS,
        num_workers=1,
        download_root=MODEL_DIR,
        local_files_only=True
    )

    _MODEL_NAME = model_name

    return _MODEL


def transcribe_once(
    audio_path,
    model_name,
    language=None,
    multilingual=False,
    word_timestamps=False,
    vad_filter=True,
    task="transcribe"
):

    with _MODEL_LOCK:

        model = load_model(model_name)

        start = time.perf_counter()

        segments, info = model.transcribe(
            str(audio_path),
            language=language,
            task=task,
            beam_size=5,
            vad_filter=vad_filter,
            condition_on_previous_text=False,
            multilingual=(
                multilingual and language is None
            ),
            language_detection_segments=3,
            language_detection_threshold=0.5,
            word_timestamps=word_timestamps,
            hallucination_silence_threshold=(
                2.0 if word_timestamps else None
            )
        )

        segments = list(segments)

        elapsed = time.perf_counter() - start

    transcript = []

    for segment in segments:

        item = {
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "text": segment.text.strip(),
            "avg_logprob": round(
                segment.avg_logprob, 3
            ),
            "no_speech_prob": round(
                segment.no_speech_prob, 3
            )
        }

        if word_timestamps:

            item["words"] = [
                {
                    "word": word.word,
                    "start": round(word.start, 3),
                    "end": round(word.end, 3),
                    "probability": round(
                        word.probability, 3
                    )
                }
                for word in (segment.words or [])
            ]

        transcript.append(item)

    full_text = " ".join(
        item["text"]
        for item in transcript
        if item["text"]
    ).strip()

    average_logprob = (
        sum(s.avg_logprob for s in segments)
        / len(segments)
        if segments else None
    )

    probability = (
        float(info.language_probability)
        if language is None else None
    )

    if probability is not None:
        if not math.isfinite(probability):
            probability = None

    return {
        "model": model_name,
        "task": task,
        "language": info.language,
        "language_source": (
            "user_specified"
            if language else "automatic"
        ),
        "language_detection_confidence": (
            round(probability * 100, 2)
            if probability is not None else None
        ),
        "duration_seconds": round(
            info.duration, 3
        ),
        "duration_after_vad": round(
            info.duration_after_vad, 3
        ),
        "processing_seconds": round(
            elapsed, 3
        ),
        "real_time_factor": round(
            elapsed / max(info.duration, 0.001),
            3
        ),
        "segment_count": len(transcript),
        "average_logprob": (
            round(average_logprob, 3)
            if average_logprob is not None
            else None
        ),
        "vad_enabled": vad_filter,
        "multilingual_decoding": (
            multilingual and language is None
        ),
        "word_timestamps_enabled": word_timestamps,
        "segments": transcript,
        "full_text": full_text
    }


def assess_transcription(result):

    warnings = []

    confidence = result[
        "language_detection_confidence"
    ]

    average_logprob = result[
        "average_logprob"
    ]

    if (
        result["duration_after_vad"] == 0
        and result["vad_enabled"]
    ):

        warnings.append(
            "Voice activity detection retained no "
            "audio. Music, singing or other sounds "
            "may still be present."
        )

    if (
        confidence is not None
        and confidence <
        LANGUAGE_WARNING_THRESHOLD * 100
    ):

        warnings.append(
            "Automatic language detection has "
            "low confidence."
        )

    if (
        average_logprob is not None
        and average_logprob <
        LOGPROB_WARNING_THRESHOLD
    ):

        warnings.append(
            "Recognized speech may contain "
            "substantial transcription errors."
        )

    if not result["full_text"]:

        status = "no_recognizable_speech"

        warnings.append(
            "No reliable transcript was produced. "
            "This does not establish that the "
            "video is silent."
        )

    elif warnings:

        status = "transcribed_with_uncertainty"

    else:

        status = "transcribed"

    return status, warnings


def process_audio(
    audio_path,
    language=None,
    mode="quality",
    multilingual=False,
    word_timestamps=False,
    translate=False,
    vad_filter=True
):

    audio_path = Path(audio_path)

    if not audio_path.is_file():
        raise FileNotFoundError(
            "Audio input file not found."
        )

    if mode not in {"quality", "fast"}:
        raise ValueError("Invalid audio mode.")

    if language is not None:

        language = language.strip().lower()

        if (
            not language.isascii()
            or not language.isalpha()
            or len(language) not in {2, 3}
        ):
            raise ValueError("Invalid language code.")

    start = time.perf_counter()

    model_name = (
        PRIMARY_MODEL
        if mode == "quality"
        else FALLBACK_MODEL
    )

    warnings = []
    fallback_used = False

    options = {
        "language": language,
        "multilingual": multilingual,
        "word_timestamps": word_timestamps,
        "vad_filter": vad_filter
    }

    try:

        result = transcribe_once(
            audio_path,
            model_name,
            **options
        )

    except (RuntimeError, OSError) as exc:

        if model_name == FALLBACK_MODEL:
            raise

        log("Primary model failed. Trying Base.")

        warnings.append(
            f"Primary model failed: "
            f"{type(exc).__name__}. "
            "Fallback model used."
        )

        fallback_used = True

        result = transcribe_once(
            audio_path,
            FALLBACK_MODEL,
            **options
        )

    status, quality_warnings = (
        assess_transcription(result)
    )

    warnings.extend(quality_warnings)

    translation = None

    if translate and result["full_text"]:

        if (
            result["language"] == "en"
            and not multilingual
            and (
                language == "en"
                or (
                    result["language_detection_confidence"]
                    is not None
                    and result["language_detection_confidence"]
                    >= 80
                )
            )
        ):

            translation = {
                "language": "en",
                "full_text": result["full_text"],
                "segments": result["segments"],
                "method": "original_english_transcript"
            }

        else:

            try:

                translated = transcribe_once(
                    audio_path,
                    result["model"],
                    language=language,
                    multilingual=False,
                    word_timestamps=False,
                    vad_filter=vad_filter,
                    task="translate"
                )

                translation = {
                    "language": "en",
                    "full_text": translated["full_text"],
                    "segments": translated["segments"],
                    "method": "whisper_translation",
                    "processing_seconds": (
                        translated["processing_seconds"]
                    )
                }

                if not translated["full_text"]:

                    warnings.append(
                        "English translation "
                        "produced no text."
                    )

            except Exception as exc:

                warnings.append(
                    "English translation failed: "
                    f"{type(exc).__name__}."
                )

    return {
        "ok": True,
        "status": status,
        "audio_path": str(audio_path),
        "mode": mode,
        "fallback_used": fallback_used,
        "transcription": result,
        "translation": translation,
        "warnings": warnings,
        "total_processing_seconds": round(
            time.perf_counter() - start, 3
        ),
        "analysis_note": (
            "Transcription and translation may "
            "contain errors. Language detection "
            "confidence is not transcription "
            "accuracy. Do not infer silence, "
            "music identity or complete dialogue "
            "from missing speech."
        )
    }
