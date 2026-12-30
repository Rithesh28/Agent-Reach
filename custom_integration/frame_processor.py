"""
Agent Reach Instagram Analyzer V2
Adaptive frame extraction and timestamped contact sheets.
"""

import json
import math
import re
import subprocess
import sys

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps


BASE_DIR = Path("/app/media/instagram")

TARGET_INTERVAL = 2.0
MAX_FRAMES = 60
FRAMES_PER_BATCH = 6

CELL_WIDTH = 480
CELL_HEIGHT = 800
LABEL_HEIGHT = 40

JPEG_QUALITY = 90
COMMAND_TIMEOUT = 300
MAX_DURATION = 600


def log(message):
    print(f"[Frame Processor] {message}", file=sys.stderr)


def run_ffmpeg(command):
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2000:])

    return result


def validate_shortcode(shortcode):
    if not re.fullmatch(
        r"[A-Za-z0-9_-]{1,64}", shortcode
    ):
        raise ValueError("Invalid shortcode.")


def calculate_sampling(duration):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid video duration.")

    if duration > MAX_DURATION:
        raise ValueError("Video exceeds 10-minute limit.")

    frame_count = min(
        MAX_FRAMES,
        max(1, math.ceil(duration / TARGET_INTERVAL))
    )

    interval = duration / frame_count

    timestamps = [
        round(i * interval, 3)
        for i in range(frame_count)
    ]

    return timestamps, interval


def extract_timestamped_frames(video, shortcode, duration):
    validate_shortcode(shortcode)

    video = Path(video)

    if not video.is_file():
        raise FileNotFoundError("Video not found.")

    timestamps, interval = calculate_sampling(duration)

    frames_dir = BASE_DIR / "frames_v2" / shortcode
    frames_dir.mkdir(parents=True, exist_ok=True)

    frames = []

    log(f"Target frames: {len(timestamps)}")
    log(f"Sampling interval: {interval:.2f}s")

    for index, timestamp in enumerate(timestamps, 1):

        frame_path = frames_dir / f"frame_{index:03d}.jpg"

        if frame_path.exists():
            frame_path.unlink()

        try:
            run_ffmpeg([
                "ffmpeg",
                "-hide_banner",
                "-loglevel", "error",
                "-nostdin",
                "-y",
                "-ss", str(timestamp),
                "-i", str(video),
                "-map", "0:v:0",
                "-frames:v", "1",
                "-an",
                "-vf",
                "scale=720:1280:"
                "force_original_aspect_ratio=decrease",
                "-q:v", "2",
                str(frame_path)
            ])

            if (
                frame_path.is_file()
                and frame_path.stat().st_size > 0
            ):
                frames.append({
                    "index": index,
                    "timestamp_seconds": timestamp,
                    "timestamp_type": "sampling_target",
                    "path": str(frame_path)
                })

        except Exception as exc:
            log(
                f"Frame {index} failed: "
                f"{type(exc).__name__}"
            )

    if not frames:
        raise RuntimeError("No frames extracted.")

    return {
        "frames": frames,
        "frame_count": len(frames),
        "target_frame_count": len(timestamps),
        "sampling_interval_seconds": round(interval, 3),
        "missing_frame_count": len(timestamps) - len(frames)
    }


def get_font(size=24):
    candidates = [
        "/usr/share/fonts/truetype/liberation/"
        "LiberationSans-Bold.ttf",

        "/usr/share/fonts/truetype/liberation2/"
        "LiberationSans-Bold.ttf",

        "/usr/share/fonts/truetype/dejavu/"
        "DejaVuSans-Bold.ttf"
    ]

    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)

    return ImageFont.load_default(size=size)


def format_timestamp(seconds):
    minutes = int(seconds // 60)
    remaining = seconds % 60

    return f"{minutes:02d}:{remaining:06.3f}"


def create_batch_sheet(frames, output_path):
    columns = min(3, len(frames))
    rows = math.ceil(len(frames) / columns)

    sheet = Image.new(
        "RGB",
        (
            columns * CELL_WIDTH,
            rows * (CELL_HEIGHT + LABEL_HEIGHT)
        ),
        (24, 24, 24)
    )

    draw = ImageDraw.Draw(sheet)
    font = get_font(24)

    for position, frame in enumerate(frames):

        col = position % columns
        row = position // columns

        x = col * CELL_WIDTH
        y = row * (CELL_HEIGHT + LABEL_HEIGHT)

        with Image.open(frame["path"]) as original:

            image = ImageOps.exif_transpose(original)
            image = image.convert("RGB")

            image.thumbnail(
                (CELL_WIDTH, CELL_HEIGHT),
                Image.Resampling.LANCZOS
            )

            image_x = x + (CELL_WIDTH - image.width) // 2
            image_y = (
                y + LABEL_HEIGHT
                + (CELL_HEIGHT - image.height) // 2
            )

            sheet.paste(image, (image_x, image_y))

        timestamp = format_timestamp(
            frame["timestamp_seconds"]
        )

        label = f'Frame {frame["index"]:02d} | ~{timestamp}'

        draw.text(
            (x + 12, y + 7),
            label,
            fill="white",
            font=font
        )

    sheet.save(
        output_path,
        format="JPEG",
        quality=JPEG_QUALITY,
        optimize=True
    )

    return output_path


def create_visual_batches(frames, shortcode):
    validate_shortcode(shortcode)

    if not frames:
        raise ValueError("No frames supplied.")

    batch_dir = BASE_DIR / "visual_batches" / shortcode
    batch_dir.mkdir(parents=True, exist_ok=True)

    batches = []

    for offset in range(0, len(frames), FRAMES_PER_BATCH):

        batch_frames = frames[
            offset:offset + FRAMES_PER_BATCH
        ]

        batch_number = len(batches) + 1

        output_path = (
            batch_dir / f"batch_{batch_number:03d}.jpg"
        )

        create_batch_sheet(batch_frames, output_path)

        batches.append({
            "batch": batch_number,
            "image_path": str(output_path),
            "frame_count": len(batch_frames),
            "start_seconds": batch_frames[0][
                "timestamp_seconds"
            ],
            "end_seconds": batch_frames[-1][
                "timestamp_seconds"
            ],
            "timestamps": [
                frame["timestamp_seconds"]
                for frame in batch_frames
            ]
        })

    return batches


def process_video_frames(video, shortcode, duration):
    start = extract_timestamped_frames(
        video, shortcode, duration
    )

    batches = create_visual_batches(
        start["frames"], shortcode
    )

    result = {
        "ok": True,
        "shortcode": shortcode,
        "duration_seconds": duration,
        "frame_count": start["frame_count"],
        "target_frame_count": start["target_frame_count"],
        "missing_frame_count": start["missing_frame_count"],
        "sampling_interval_seconds": start[
            "sampling_interval_seconds"
        ],
        "frames": start["frames"],
        "batch_count": len(batches),
        "batches": batches,
        "timestamp_note": (
            "Timestamps are approximate sampling targets, "
            "not independently measured source-frame PTS."
        )
    }

    output_dir = BASE_DIR / "visual_batches" / shortcode
    manifest_path = output_dir / "manifest.json"

    result["manifest_path"] = str(manifest_path)

    manifest_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    log(f"Extracted {result['frame_count']} frames.")
    log(f"Created {result['batch_count']} batches.")

    return result


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Agent Reach V2 frame processor"
    )

    parser.add_argument("video")
    parser.add_argument("shortcode")
    parser.add_argument("duration", type=float)

    args = parser.parse_args()

    try:
        result = process_video_frames(
            args.video,
            args.shortcode,
            args.duration
        )

        print(json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ))

    except Exception as exc:

        print(json.dumps({
            "ok": False,
            "error": str(exc)
        }, indent=2))

        raise SystemExit(1)
