"""
Vision reliability utilities for Instagram Analyzer V2.

Provides bounded retries, attempt tracking, circuit breaker,
dynamic timeout allocation, and generated frame-label filtering.
"""

import copy
import math
import re
import sys
import time
import threading
from dataclasses import dataclass, field
from typing import Optional

import vision_analyzer as vision


MAX_ATTEMPTS = 2
RETRY_DELAY_SECONDS = 3

# HTTP codes that are eligible for retry (transient failures)
RETRYABLE_HTTP_CODES = {
    408, 500, 502, 503, 504
}

FRAME_LABEL_PATTERN = re.compile(
    r"^\s*Frame\s+\d+\s*\|\s*"
    r"~?\s*\d{2,}:\d{2}"
    r"(?:\.\d{1,3})?\s*$",
    re.IGNORECASE
)


@dataclass
class CircuitBreakerState:
    """Thread-safe circuit breaker state for a model."""
    failures: int = 0
    last_failure_time: float = 0
    is_open: bool = False
    cooldown_seconds: float = 30.0  # Time before allowing retry after circuit opens
    failure_threshold: int = 3      # Consecutive failures before opening circuit


class CircuitBreaker:
    """Lightweight thread-safe circuit breaker for model failures."""

    def __init__(self):
        self._states: dict[str, CircuitBreakerState] = {}
        self._lock = threading.Lock()

    def _get_state(self, model: str) -> CircuitBreakerState:
        with self._lock:
            if model not in self._states:
                self._states[model] = CircuitBreakerState()
            return self._states[model]

    def record_failure(self, model: str) -> None:
        """Record a failure for the model, potentially opening the circuit."""
        state = self._get_state(model)
        with self._lock:
            state.failures += 1
            state.last_failure_time = time.perf_counter()
            if state.failures >= state.failure_threshold:
                state.is_open = True

    def record_success(self, model: str) -> None:
        """Record a success, resetting failure count and closing circuit."""
        state = self._get_state(model)
        with self._lock:
            state.failures = 0
            state.is_open = False

    def is_available(self, model: str) -> bool:
        """Check if the model is available (circuit not open or cooldown expired)."""
        state = self._get_state(model)
        with self._lock:
            if not state.is_open:
                return True
            # Check if cooldown has expired
            if time.perf_counter() - state.last_failure_time >= state.cooldown_seconds:
                state.is_open = False
                state.failures = 0
                return True
            return False

    def get_status(self, model: str) -> dict:
        """Get circuit breaker status for a model."""
        state = self._get_state(model)
        with self._lock:
            return {
                "model": model,
                "is_open": state.is_open,
                "failure_count": state.failures,
                "last_failure_seconds_ago": round(
                    time.perf_counter() - state.last_failure_time, 1
                ) if state.last_failure_time > 0 else None,
                "cooldown_remaining_seconds": round(
                    max(0, state.cooldown_seconds - (time.perf_counter() - state.last_failure_time)), 1
                ) if state.is_open and state.last_failure_time > 0 else 0
            }


# Global circuit breaker instance (in-memory, per-process)
_circuit_breaker = CircuitBreaker()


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


def _is_auth_failure(result) -> bool:
    """Check if result indicates authentication/authorization failure."""
    category = result.get("error_category", "")
    code = result.get("http_code") or extract_http_code(result)
    return category in ("authentication_failed", "authorization_failed") or code in (401, 403)


def _is_invalid_image(result) -> bool:
    """Check if result indicates invalid local image input."""
    category = result.get("error_category", "")
    return category == "invalid_image"


def _is_rate_limited(result) -> bool:
    """Check if result indicates rate limiting (HTTP 429)."""
    category = result.get("error_category", "")
    code = result.get("http_code") or extract_http_code(result)
    return category == "rate_limited" or code == 429


def _get_retry_after_seconds(result) -> Optional[float]:
    """Extract Retry-After seconds from result if available."""
    # Check if vision_analyzer captured it
    retry_after = result.get("retry_after_seconds")
    if isinstance(retry_after, (int, float)) and retry_after >= 0:
        return float(retry_after)
    return None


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


def _calculate_request_timeout(remaining_budget: float, is_fallback: bool) -> float:
    """
    Calculate the request timeout for the current attempt.

    Args:
        remaining_budget: Seconds remaining in the overall visual budget
        is_fallback: Whether this is a fallback attempt (not the primary)

    Returns:
        Timeout in seconds for this request
    """
    # Minimum viable budget for any request
    min_budget = vision.MIN_VIABLE_BUDGET_SECONDS

    # Reserve time for fallback if this is the primary attempt
    reserve = vision.FALLBACK_RESERVE_SECONDS if not is_fallback else 0

    # Available time for this request
    available = remaining_budget - reserve - RETRY_DELAY_SECONDS

    if available < min_budget:
        return min_budget  # Still attempt with minimum timeout

    # Use available time but cap at default timeout
    return min(available, vision.DEFAULT_REQUEST_TIMEOUT)


def _should_attempt_request(remaining_budget: float, is_fallback: bool) -> tuple[bool, str]:
    """
    Determine if we should attempt a request given the remaining budget.

    Returns:
        tuple: (should_attempt, reason_if_not)
    """
    min_budget = vision.MIN_VIABLE_BUDGET_SECONDS
    reserve = vision.FALLBACK_RESERVE_SECONDS if not is_fallback else 0
    required = min_budget + reserve + RETRY_DELAY_SECONDS

    if remaining_budget < min_budget:
        return False, "insufficient_budget_for_minimum_request"

    if not is_fallback and remaining_budget < required:
        # Primary attempt but not enough for fallback reserve
        # Still allow primary but note fallback may not be possible
        return True, "primary_only_budget"

    return True, ""


def analyze_with_retry(
    image_path,
    deadline=None,
    max_attempts=MAX_ATTEMPTS,
    retry_delay=RETRY_DELAY_SECONDS
):
    """Analyze a batch with bounded model fallback, circuit breaker, and dynamic timeout."""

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

    # Use auto-fallback models (excludes legacy model from automatic selection)
    models = list(vision.AUTO_FALLBACK_MODELS)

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

        # Check deadline before attempting
        if (
            deadline is not None
            and time.perf_counter() >= deadline
        ):
            stop_reason = "time_budget_exhausted"
            break

        model = models[index]
        attempt_started = time.perf_counter()

        # Check circuit breaker
        if not _circuit_breaker.is_available(model):
            cb_status = _circuit_breaker.get_status(model)
            history.append({
                "attempt": index + 1,
                "ok": False,
                "requested_model": model,
                "provider_model": None,
                "http_code": None,
                "error": f"Circuit breaker open for {model}",
                "error_category": "circuit_breaker_open",
                "stage": "circuit_breaker",
                "finish_reason": None,
                "retryable": False,
                "elapsed_seconds": 0,
                "circuit_breaker": cb_status
            })
            # Skip to next model if available
            if index + 1 < max_attempts:
                continue
            stop_reason = "circuit_breaker_open"
            break

        # Calculate dynamic timeout based on remaining budget
        remaining_budget = deadline - time.perf_counter() if deadline else float('inf')
        is_fallback = index > 0
        request_timeout = _calculate_request_timeout(remaining_budget, is_fallback)

        # Check if we should even attempt
        should_attempt, budget_reason = _should_attempt_request(remaining_budget, is_fallback)
        if not should_attempt:
            history.append({
                "attempt": index + 1,
                "ok": False,
                "requested_model": model,
                "provider_model": None,
                "http_code": None,
                "error": "Insufficient time budget for request",
                "error_category": "time_budget_exhausted",
                "stage": "budget_check",
                "finish_reason": None,
                "retryable": False,
                "elapsed_seconds": 0,
                "remaining_budget_seconds": round(remaining_budget, 3)
            })
            stop_reason = "time_budget_exhausted"
            break

        try:

            result = vision.analyze_visuals(
                image_path,
                model=model,
                request_timeout=request_timeout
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

        # Check if deadline expired during request
        deadline_expired = deadline is not None and time.perf_counter() >= deadline

        # Determine retry eligibility
        eligible = is_retryable(result)

        # Authentication failures, invalid images, and rate limits are not retryable
        if _is_auth_failure(result) or _is_invalid_image(result):
            eligible = False

        # Rate limiting: don't retry same model, but may fallback to different model
        if _is_rate_limited(result):
            eligible = False  # Don't retry same model
            # But allow fallback if another model is available

        # Record circuit breaker status
        cb_status = _circuit_breaker.get_status(model)

        # Update circuit breaker
        if result.get("ok"):
            _circuit_breaker.record_success(model)
        elif eligible and (result.get("http_code") in RETRYABLE_HTTP_CODES or result.get("error_category") in ("transport_error", "request_timeout", "provider_error", "invalid_json", "invalid_response_schema", "image_visibility_unconfirmed", "response_truncated", "invalid_response_format")):
            _circuit_breaker.record_failure(model)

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
            "elapsed_seconds": elapsed,
            "request_timeout_seconds": round(request_timeout, 1),
            "remaining_budget_seconds": round(deadline - time.perf_counter(), 3) if deadline else None,
            "circuit_breaker": cb_status,
            "deadline_expired_during_request": deadline_expired,
            "retry_after_seconds": result.get("retry_after_seconds")
        })

        if result.get("ok"):

            result = clean_visual_response(result)

            stop_reason = "success"
            break

        if not eligible:

            if _is_auth_failure(result):
                stop_reason = "authentication_failure"
            elif _is_invalid_image(result):
                stop_reason = "invalid_image"
            elif _is_rate_limited(result):
                stop_reason = "rate_limited"
                # Check if there's a Retry-After header
                retry_after = _get_retry_after_seconds(result)
                if retry_after is not None:
                    # Cap maximum acceptable wait at 300 seconds
                    if retry_after > 300:
                        stop_reason = "retry_after_exceeds_max_wait"
                        break
                    # Check if we can wait it out within our budget
                    if deadline is not None:
                        remaining = deadline - time.perf_counter()
                        # Need time for cooldown + min viable request
                        if retry_after + vision.MIN_VIABLE_BUDGET_SECONDS > remaining:
                            stop_reason = "insufficient_retry_budget"
                            break
                    # Wait the full requested cooldown
                    time.sleep(retry_after)
                    # After waiting, check if this is the second consecutive 429
                    # Two consecutive 429s: stop retry sequence. Do not claim
                    # confirmed provider-wide throttling without explicit evidence.
                    if len(history) >= 2:
                        prev_attempt = history[-2]
                        if prev_attempt.get("error_category") == "rate_limited":
                            # Second consecutive 429: stop sequence
                            stop_reason = "consecutive_rate_limits"
                            break
                    # After waiting, continue to next model (fallback) - scope still unknown
                    continue
                # No Retry-After header: may be model-specific, allow fallback if available
                if index + 1 < max_attempts and _circuit_breaker.is_available(models[index + 1]):
                    # Continue to fallback (next iteration of loop)
                    continue
                else:
                    break
            else:
                stop_reason = "non_retryable_failure"
            break

        if index + 1 >= max_attempts:

            stop_reason = "attempt_limit_reached"
            break

        if deadline is not None:

            remaining = deadline - time.perf_counter()

            # Use Retry-After if provided, otherwise use configured retry_delay
            retry_after = _get_retry_after_seconds(result)
            effective_retry_delay = retry_after if retry_after is not None else retry_delay

            required = effective_retry_delay + vision.MIN_VIABLE_BUDGET_SECONDS

            if remaining < required:

                stop_reason = "insufficient_retry_budget"
                break

            if retry_after is not None:
                # Provider-wide cooldown: never shorten the requested cooldown.
                # If the full cooldown exceeds remaining budget, stop the retry sequence.
                if retry_after > remaining:
                    stop_reason = "insufficient_retry_budget"
                    break
                time.sleep(retry_after)
            elif retry_delay > 0:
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


def get_circuit_breaker_status() -> dict:
    """Get circuit breaker status for all known models."""
    return {
        model: _circuit_breaker.get_status(model)
        for model in vision.APPROVED_MODELS
    }


def reset_circuit_breaker(model: Optional[str] = None) -> None:
    """Reset circuit breaker state for a model or all models."""
    if model:
        with _circuit_breaker._lock:
            if model in _circuit_breaker._states:
                _circuit_breaker._states[model] = CircuitBreakerState()
    else:
        with _circuit_breaker._lock:
            _circuit_breaker._states.clear()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Vision reliability test"
    )

    parser.add_argument("image", help="Path to the image or contact sheet")
    parser.add_argument("--deadline", type=float, help="Deadline as absolute timestamp")
    parser.add_argument("--budget", type=float, help="Budget in seconds from now")

    args = parser.parse_args()

    deadline = None
    if args.deadline:
        deadline = args.deadline
    elif args.budget:
        deadline = time.perf_counter() + args.budget

    result = analyze_with_retry(args.image, deadline=deadline)

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )

    raise SystemExit(0 if result["ok"] else 1)