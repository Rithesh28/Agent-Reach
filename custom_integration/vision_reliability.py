"""
Vision reliability utilities for Instagram Analyzer V2.

Provides bounded retries, attempt tracking and
generated frame-label filtering.
"""

import copy
import math
import re
import sys
import time

import vision_analyzer as vision


MAX_ATTEMPTS = 2
RETRY_DELAY_SECONDS = 3

RETRYABLE_HTTP_CODES = {
    408, 500, 502, 503, 504
}

FRAME_LABEL_PATTERN = re.compile(
    r"^\s*Frame\s+\d+\s*\|\s*"
    r"~?\s*\d{2,}:\d{2}"
    r"(?:\.\d{1,3})?\s*$",
    re.IGNORECASE
)


def log(message):

    print(
        f"[Vision Reliability] {message}",
        file=sys.stderr,
        flush=True
    )


def extract_http_code(result):
    """Read structured HTTP status or legacy error text."""

    code = result.get("http_code")

    if (
        isinstance(code, int)
        and not isinstance(code, bool)
        and 100 <= code <= 599
    ):
        return code

    error = result.get("error", "")

    if not isinstance(error, str):
        return None

    match = re.search(
        r"\bHTTP\s+(\d{3})\b",
        error
    )

    return int(match.group(1)) if match else None


def is_retryable(result):
    """Retry only explicitly approved failure categories."""

    if result.get("ok"):
        return False

    if result.get("retryable") is not True:
        return False

    category = result.get("error_category")

    response_categories = {
        "invalid_json",
        "invalid_response_schema",
        "image_visibility_unconfirmed",
        "response_truncated",
        "invalid_response_format"
    }

    code = result.get("http_code")

    if code is None:
        code = extract_http_code(result)

    if category in response_categories:
        return code is None or code == 200

    if code is not None:
        return code in RETRYABLE_HTTP_CODES

    return False


def extract_generated_frame_labels(item):

    """Recognize entries containing only generated metadata."""

    if not isinstance(item, str):
        return []

    if FRAME_LABEL_PATTERN.fullmatch(item):
        return [item.strip()]

    # Recognize grouped labels conservatively.
    # Every segment must match the generated metadata format.

    parts = re.split(r";\s*|\r?\n", item.strip())

    labels = []

    descriptive_pattern = re.compile(
        r"""^\s*Frame\s+(\d+)\s*"""
        r"""(?:timestamp\s*)?:?\s*"""
        r"""(['"])(Frame\s+(\d+)\s*\|\s*"""
        r"""~?\s*\d{2,}:\d{2}"""
        r"""(?:\.\d{1,3})?)\2\s*\.?\s*$""",
        re.IGNORECASE
    )

    for part in parts:

        part = part.strip()

        if not part:
            return []

        if FRAME_LABEL_PATTERN.fullmatch(part):

            labels.append(part)
            continue

        # Handle quoted standalone generated labels.

        if (
            len(part) >= 2
            and part[0] in ("'", '"')
            and part[-1] == part[0]
        ):

            inner = part[1:-1]

            if FRAME_LABEL_PATTERN.fullmatch(inner):

                labels.append(inner.strip())
                continue

        # Handle descriptive entries such as:
        # Frame 01 timestamp 'Frame 01 | ~00:00.000'

        match = descriptive_pattern.fullmatch(part)

        if match:

            outer_number = int(match.group(1))
            inner_number = int(match.group(4))

            if outer_number != inner_number:
                return []

            labels.append(match.group(3).strip())
            continue

        # Preserve the complete entry if any segment
        # contains potentially genuine video content.

        return []

    return labels


def clean_visual_response(result):

    cleaned = copy.deepcopy(result)

    if not cleaned.get("ok"):
        return cleaned

    analysis = cleaned.get("analysis")

    if not isinstance(analysis, dict):
        return cleaned

    visible_text = analysis.get("visible_text")

    if not isinstance(visible_text, list):
        return cleaned

    # Preserve the original raw observations when
    # an already-cleaned response is processed again.

    raw_visible_text = cleaned.get("raw_visible_text")

    if isinstance(raw_visible_text, list):

        visible_text = raw_visible_text

    retained = []
    removed = []
    removed_entries = []

    for item in visible_text:

        labels = extract_generated_frame_labels(item)

        if labels:

            removed.extend(labels)
            removed_entries.append(item)

        else:

            retained.append(item)

    analysis["visible_text"] = retained

    cleaned["generated_frame_labels"] = removed
    cleaned["raw_visible_text"] = copy.deepcopy(visible_text)
    cleaned["removed_label_count"] = len(removed)

    cleaned["removed_metadata_entries"] = removed_entries
    cleaned["removed_metadata_entry_count"] = len(removed_entries)

    return cleaned


def analyze_with_retry(
    image_path,
    deadline=None,
    max_attempts=MAX_ATTEMPTS,
    retry_delay=RETRY_DELAY_SECONDS
):
    """Analyze a batch with bounded model fallback."""

    if (
        not isinstance(max_attempts, int)
        or isinstance(max_attempts, bool)
        or not 1 <= max_attempts <= MAX_ATTEMPTS
    ):
        raise ValueError("Invalid maximum attempts.")

    if (
        not isinstance(retry_delay, (int, float))
        or not math.isfinite(retry_delay)
        or retry_delay < 0
    ):
        raise ValueError("Invalid retry delay.")

    if deadline is not None and (
        not isinstance(deadline, (int, float))
        or not math.isfinite(deadline)
    ):
        raise ValueError("Invalid deadline.")

    started = time.perf_counter()

    models = [
        vision.PRIMARY_MODEL,
        vision.FALLBACK_MODEL
    ]

    history = []

    result = {
        "ok": False,
        "error": "No visual request was attempted.",
        "error_category": "not_attempted",
        "retryable": False,
        "analysis": None
    }

    stop_reason = None

    for index in range(max_attempts):

        if (
            deadline is not None
            and time.perf_counter() >= deadline
        ):
            stop_reason = "time_budget_exhausted"
            break

        model = models[index]
        attempt_started = time.perf_counter()

        try:

            result = vision.analyze_visuals(
                image_path,
                model=model
            )

            if not isinstance(result, dict):
                raise TypeError("Invalid analyzer result.")

        except Exception as exc:

            result = {
                "ok": False,
                "error": type(exc).__name__,
                "error_category": "unexpected_error",
                "requested_model": model,
                "retryable": False,
                "analysis": None
            }

        elapsed = round(
            time.perf_counter() - attempt_started,
            3
        )

        eligible = is_retryable(result)

        history.append({
            "attempt": index + 1,
            "ok": bool(result.get("ok")),
            "requested_model": model,
            "provider_model": result.get("provider_model"),
            "http_code": extract_http_code(result),
            "error": result.get("error"),
            "error_category": result.get("error_category"),
            "stage": result.get("stage"),
            "finish_reason": result.get("finish_reason"),
            "retryable": eligible,
            "elapsed_seconds": elapsed
        })

        if result.get("ok"):

            result = clean_visual_response(result)

            stop_reason = "success"
            break

        if not eligible:

            stop_reason = "non_retryable_failure"
            break

        if index + 1 >= max_attempts:

            stop_reason = "attempt_limit_reached"
            break

        if deadline is not None:

            remaining = deadline - time.perf_counter()

            required = (
                retry_delay + vision.REQUEST_TIMEOUT
            )

            if remaining < required:

                stop_reason = "insufficient_retry_budget"
                break

        if retry_delay > 0:
            time.sleep(retry_delay)

    result["attempt_history"] = history
    result["attempt_count"] = len(history)

    result["retry_count"] = max(
        0, len(history) - 1
    )

    result["stop_reason"] = stop_reason

    result["total_request_seconds"] = round(
        time.perf_counter() - started,
        3
    )

    result["fallback_used"] = len(history) > 1

    result["fallback_recovered"] = (
        len(history) > 1
        and bool(result.get("ok"))
    )

    return result
