import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse
from faster_whisper import WhisperModel


BASE_DIR = Path("/app/media/instagram")
MODEL_DIR = "/app/models/whisper"
OPENCLI = "/root/.agent-reach/tools/npm-global/bin/opencli"

MODEL = None


def log(message):
    print(f"[Instagram Analyzer] {message}", file=sys.stderr)


def run_command(command, timeout=300):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout)

    return result.stdout


def validate_url(url):
    parsed = urlparse(url)

    if parsed.scheme != "https":
        raise ValueError("Only HTTPS URLs are supported.")

    if parsed.netloc.lower() not in (
        "www.instagram.com",
        "instagram.com"
    ):
        raise ValueError("Invalid Instagram URL.")

    match = re.fullmatch(
        r"/(reels?|p|tv)/([A-Za-z0-9_-]{1,64})/?",
        parsed.path
    )

    if not match:
        raise ValueError("Provide a valid Instagram post or Reel URL.")

    content_type, shortcode = match.groups()
    if content_type == 'reels':
        content_type = 'reel'

    clean_url = (
        f"https://www.instagram.com/"
        f"{content_type}/{shortcode}/"
    )

    return clean_url, shortcode


def download_video(url, shortcode):
    download_dir = BASE_DIR / "downloads"
    download_dir.mkdir(parents=True, exist_ok=True)

    target_dir = download_dir / shortcode
    videos = sorted(target_dir.glob("*.mp4"))

    if videos:
        log("Using previously downloaded video.")
        return videos[0]

    log("Preparing browser session.")

    run_command([
        "agent-reach", "browser", "setup"
    ])

    log("Downloading Instagram video.")

    run_command([
        OPENCLI,
        "instagram",
        "download",
        url,
        "--path",
        str(download_dir)
    ])

    videos = sorted(target_dir.glob("*.mp4"))

    if not videos:
        raise RuntimeError("No MP4 video was downloaded.")

    return videos[0]


def extract_metadata(video):
    log("Extracting video metadata.")

    output = run_command([
        "ffprobe",
        "-v", "error",
        "-show_format",
        "-show_streams",
        "-of", "json",
        str(video)
    ])

    return json.loads(output)


def extract_audio(video, shortcode):
    log("Extracting audio.")

    audio_dir = BASE_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    audio_path = audio_dir / f"{shortcode}.wav"

    run_command([
        "ffmpeg",
        "-y",
        "-i", str(video),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(audio_path)
    ])

    return audio_path


def transcribe_audio(audio, language=None):
    global MODEL

    log("Transcribing audio using Whisper.")

    if MODEL is None:
        MODEL = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            download_root=MODEL_DIR,
            local_files_only=True
        )

    segments, info = MODEL.transcribe(
        str(audio),
        language=language,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False
    )

    transcript = [
        {
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": segment.text.strip(),
            "avg_logprob": round(segment.avg_logprob, 3)
        }
        for segment in segments
    ]

    return {
        "language": info.language,
        "language_detection_confidence": (
            round(info.language_probability * 100, 2)
            if language is None else None
        ),
        "segments": transcript,
        "full_text": " ".join(
            segment["text"] for segment in transcript
        )
    }


def extract_frames(video, shortcode, duration):
    log("Extracting video frames.")

    frames_dir = BASE_DIR / "frames" / shortcode
    frames_dir.mkdir(parents=True, exist_ok=True)

    for old_frame in frames_dir.glob("frame_*.jpg"):
        old_frame.unlink()

    fps = min(1.0, 15 / max(duration, 1))

    run_command([
        "ffmpeg",
        "-y",
        "-i", str(video),
        "-vf", f"fps={fps}",
        "-frames:v", "15",
        "-q:v", "2",
        str(frames_dir / "frame_%03d.jpg")
    ])

    frames = sorted(frames_dir.glob("frame_*.jpg"))

    if not frames:
        raise RuntimeError("No video frames were extracted.")

    return frames, fps


def create_contact_sheet(video, shortcode, fps):
    log("Generating visual contact sheet.")

    contact_path = BASE_DIR / f"{shortcode}_contact.jpg"

    filters = (
        f"fps={fps},"
        "scale=360:640:force_original_aspect_ratio=decrease,"
        "pad=360:640:(ow-iw)/2:(oh-ih)/2,"
        "tile=5x3"
    )

    run_command([
        "ffmpeg",
        "-y",
        "-i", str(video),
        "-vf", filters,
        "-frames:v", "1",
        "-update", "1",
        "-q:v", "2",
        str(contact_path)
    ])

    return contact_path


def analyze_instagram(url, language=None):
    clean_url, shortcode = validate_url(url)

    video = download_video(clean_url, shortcode)
    metadata = extract_metadata(video)

    duration = float(metadata["format"]["duration"])

    video_stream = next(
        stream for stream in metadata["streams"]
        if stream["codec_type"] == "video"
    )

    has_audio = any(
        stream["codec_type"] == "audio"
        for stream in metadata["streams"]
    )

    audio = None
    transcript = None
    warnings = []

    if has_audio:
        try:
            audio = extract_audio(video, shortcode)
            transcript = transcribe_audio(audio, language)
        except Exception as exc:
            warnings.append(f"Audio processing failed: {exc}")
    else:
        warnings.append("Video has no audio stream.")

    frames, fps = extract_frames(
        video, shortcode, duration
    )

    contact_sheet = create_contact_sheet(
        video, shortcode, fps
    )

    result = {
        "ok": True,
        "url": clean_url,
        "shortcode": shortcode,
        "video": {
            "path": str(video),
            "duration_seconds": round(duration, 2),
            "width": video_stream["width"],
            "height": video_stream["height"],
            "codec": video_stream["codec_name"],
            "has_audio": has_audio
        },
        "audio_path": str(audio) if audio else None,
        "transcription": transcript,
        "visuals": {
            "frame_count": len(frames),
            "sampling_fps": fps,
            "frames": [str(frame) for frame in frames],
            "contact_sheet": str(contact_sheet)
        },
        "warnings": warnings,
        "analysis_note": (
            "Speech transcription may contain errors. "
            "Compare it with visible captions and scenes. "
            "Visual interpretation requires a vision-capable model."
        )
    }

    results_dir = BASE_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    result_path = results_dir / f"{shortcode}.json"
    result["result_path"] = str(result_path)

    result_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    log("Processing completed.")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Instagram Reel processing pipeline"
    )

    parser.add_argument("url")
    parser.add_argument("--language", default=None)

    args = parser.parse_args()

    try:
        result = analyze_instagram(args.url, args.language)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "error": str(exc)
        }, indent=2))
        sys.exit(1)
