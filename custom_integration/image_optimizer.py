"""
Agent Reach Instagram Analyzer V2
Conservative border removal and adaptive sheet layouts.
"""

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps


BRIGHTNESS_THRESHOLD = 32
SAFETY_MARGIN = 24
MIN_REMOVABLE_RATIO = 0.15

MAX_SHEET_DIMENSION = 1920
LABEL_HEIGHT = 36
JPEG_QUALITY = 90


def detect_content_bounds(image):

    image = image.convert("RGB")

    from PIL import ImageChops

    r, g, b = image.split()

    brightness = ImageChops.lighter(
        ImageChops.lighter(r, g), b
    )

    mask = brightness.point(
        lambda p: 255
        if p > BRIGHTNESS_THRESHOLD else 0
    )

    bbox = mask.getbbox()

    if bbox is None:
        return (0, 0, image.width, image.height)

    left, top, right, bottom = bbox

    # Preserve the complete horizontal width.
    return (
        0,
        max(0, top - SAFETY_MARGIN),
        image.width,
        min(image.height, bottom + SAFETY_MARGIN)
    )


def calculate_shared_crop(images):

    width, height = images[0].size

    if any(
        image.size != (width, height)
        for image in images
    ):
        return None

    bounds = [
        detect_content_bounds(image)
        for image in images
    ]

    top = min(box[1] for box in bounds)
    bottom = max(box[3] for box in bounds)

    removable = 1 - ((bottom - top) / height)

    if removable < MIN_REMOVABLE_RATIO:
        return None

    return (0, top, width, bottom)


def get_font(size=22):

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


def create_optimized_sheet(
    frames,
    output_path,
    enable_crop=True
):

    if not frames:
        raise ValueError("No frames supplied.")

    if len(frames) > 6:
        raise ValueError("Maximum six frames per batch.")

    images = []

    for frame in frames:

        with Image.open(frame["path"]) as original:

            image = ImageOps.exif_transpose(original)
            images.append(image.convert("RGB"))

    crop = (
        calculate_shared_crop(images)
        if enable_crop else None
    )

    original_size = images[0].size

    if crop is not None:

        images = [
            image.crop(crop)
            for image in images
        ]

    aspect_ratio = (
        images[0].width / images[0].height
    )

    if aspect_ratio >= 1.2:
        columns = min(2, len(images))
    else:
        columns = min(3, len(images))

    rows = math.ceil(len(images) / columns)

    cell_width = min(
        images[0].width,
        MAX_SHEET_DIMENSION // columns
    )

    cell_height = round(
        cell_width / aspect_ratio
    )

    max_cell_height = (
        MAX_SHEET_DIMENSION // rows
        - LABEL_HEIGHT
    )

    if cell_height > max_cell_height:

        cell_height = max_cell_height

        cell_width = round(
            cell_height * aspect_ratio
        )

    sheet = Image.new(
        "RGB",
        (
            columns * cell_width,
            rows * (cell_height + LABEL_HEIGHT)
        ),
        (24, 24, 24)
    )

    draw = ImageDraw.Draw(sheet)
    font = get_font()

    for position, (frame, image) in enumerate(
        zip(frames, images)
    ):

        col = position % columns
        row = position // columns

        x = col * cell_width
        y = row * (cell_height + LABEL_HEIGHT)

        image.thumbnail(
            (cell_width, cell_height),
            Image.Resampling.LANCZOS
        )

        image_x = (
            x + (cell_width - image.width) // 2
        )

        image_y = (
            y + LABEL_HEIGHT
            + (cell_height - image.height) // 2
        )

        sheet.paste(image, (image_x, image_y))

        timestamp = format_timestamp(
            frame["timestamp_seconds"]
        )

        label = (
            f'Frame {frame["index"]:02d} '
            f'| ~{timestamp}'
        )

        draw.text(
            (x + 8, y + 6),
            label,
            fill="white",
            font=font
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sheet.save(
        output_path,
        format="JPEG",
        quality=JPEG_QUALITY,
        optimize=True
    )

    removed_ratio = 0

    if crop is not None:

        removed_ratio = 1 - (
            images[0].height / original_size[1]
        )

        # Use crop dimensions, not resized tile dimensions.
        removed_ratio = 1 - (
            (crop[3] - crop[1]) / original_size[1]
        )

    return {
        "image_path": str(output_path),
        "crop_applied": crop is not None,
        "crop_bounds": list(crop) if crop else None,
        "removed_percent": round(
            removed_ratio * 100, 2
        ),
        "original_frame_size": list(original_size),
        "sheet_size": list(sheet.size),
        "columns": columns,
        "rows": rows,
        "frame_count": len(frames),
        "size_bytes": output_path.stat().st_size
    }
