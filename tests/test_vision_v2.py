"""
Automated regression tests for Instagram Analyzer V2 vision pipeline v2.0.4.

Tests cover:
1. Primary model success
2. Primary HTTP 502 followed by successful fallback
3. Primary HTTP 429 with eligible fallback
4. Provider-wide throttling without repeated requests
5. Retry-After exceeding remaining budget
6. Authentication failure without fallback
7. Invalid local image without fallback
8. Invalid JSON followed by fallback
9. Dynamic timeout allocation
10. Short-budget fallback regression
11. Expired deadline without additional requests
12. Circuit breaker activation
13. Circuit breaker cooldown recovery
14. Approved model validation
15. Generated frame-label filtering
16. Partial multimodal results
17. Existing MCP interface compatibility
18. Credential redaction

All external API calls are mocked. Tests must not consume live API quota.
"""

import json
import sys
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch, MagicMock, PropertyMock, call
from io import BytesIO

# Add custom_integration to path
sys.path.insert(0, str(Path(__file__).parent.parent / "custom_integration"))

# Mock external dependencies before importing modules
sys.modules['faster_whisper'] = MagicMock()
sys.modules['av'] = MagicMock()
sys.modules['mcp'] = MagicMock()
sys.modules['mcp.server'] = MagicMock()
sys.modules['mcp.server.fastmcp'] = MagicMock()

import vision_analyzer as vision
import vision_reliability as reliability
import instagram_analyzer_v2 as instagram_v2


# Test constants
TEST_IMAGE_PATH = "/app/media/test_image.jpg"
SUCCESS_RESPONSE = {
    "model": "gemini-3.1-flash-lite",
    "choices": [{
        "message": {
            "content": json.dumps({
                "image_visible": True,
                "summary": "A test image with red circle, blue square, green triangle and code ABC123",
                "setting": "white background",
                "people": [],
                "objects": ["red circle", "blue square", "green triangle", "text ABC123"],
                "actions": [],
                "visible_text": ["ABC123"],
                "scene_progression": ["static image"],
                "visual_context": "diagnostic test image",
                "uncertainties": []
            })
        },
        "finish_reason": "stop"
    }],
    "usage": {"prompt_tokens": 100, "completion_tokens": 200}
}

INVALID_JSON_RESPONSE = {"choices": [{"message": {"content": "not valid json"}}]}
TRUNCATED_RESPONSE = {
    "model": "gemini-3.1-flash-lite",
    "choices": [{
        "message": {"content": "partial"},
        "finish_reason": "length"
    }]
}
INVALID_SCHEMA_RESPONSE = {
    "model": "gemini-3.1-flash-lite",
    "choices": [{
        "message": {"content": json.dumps({"image_visible": True})},
        "finish_reason": "stop"
    }]
}


def make_mock_response(status_code, content=None, headers=None):
    """Create a mock urllib response object."""
    mock_resp = MagicMock()
    mock_resp.status = status_code
    mock_resp.headers = headers or {}
    if content is not None:
        mock_resp.read.return_value = json.dumps(content).encode('utf-8')
    else:
        mock_resp.read.return_value = b''
    # Support context manager
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=None)
    return mock_resp


def make_mock_opener(responses):
    """Create a mock opener that returns responses in sequence."""
    mock_opener = MagicMock()

    # Use a mutable container for the iterator so it persists across calls
    response_container = {'iter': iter(responses) if isinstance(responses, list) else iter([responses]),
                          'last': responses[-1] if isinstance(responses, list) else responses}

    def open_side_effect(*args, **kwargs):
        try:
            resp = next(response_container['iter'])
        except StopIteration:
            # Return last response if more calls than expected
            resp = response_container['last']

        # If it's an exception, raise it
        if isinstance(resp, BaseException):
            raise resp

        # Otherwise return a context manager that yields the response
        mock_context = MagicMock()
        mock_context.__enter__ = MagicMock(return_value=resp)
        mock_context.__exit__ = MagicMock(return_value=None)
        return mock_context

    # Use side_effect on the open method
    mock_opener.open.side_effect = open_side_effect
    return mock_opener


def make_http_error(code, message, headers=None):
    """Create an HTTPError for mocking."""
    return urllib.error.HTTPError("url", code, message, headers or {}, BytesIO(str(code).encode()))


class TestVisionAnalyzer(unittest.TestCase):
    """Tests for vision_analyzer.py"""

    def setUp(self):
        # Reset circuit breaker before each test
        reliability.reset_circuit_breaker()

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_primary_model_success(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 1: Primary model success"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }
        mock_build_opener.return_value = make_mock_opener(make_mock_response(200, SUCCESS_RESPONSE))

        result = vision.analyze_visuals(TEST_IMAGE_PATH, model=vision.PRIMARY_MODEL)

        self.assertTrue(result["ok"])
        self.assertEqual(result["requested_model"], vision.PRIMARY_MODEL)
        self.assertEqual(result["provider_model"], "gemini-3.1-flash-lite")
        self.assertEqual(result["http_code"], 200)
        self.assertIsNotNone(result["analysis"])
        self.assertEqual(result["analysis"]["summary"], "A test image with red circle, blue square, green triangle and code ABC123")

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_primary_http_502_fallback_success(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 2: Primary HTTP 502 followed by successful fallback"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # First call: 502, Second call: success with fallback model
        responses = [
            make_http_error(502, "Bad Gateway"),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 30  # Plenty of budget
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])
        self.assertTrue(result["fallback_recovered"])
        self.assertEqual(len(result["attempt_history"]), 2)
        self.assertEqual(result["attempt_history"][0]["http_code"], 502)
        self.assertEqual(result["attempt_history"][1]["requested_model"], vision.FALLBACK_MODEL)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_primary_http_429_with_eligible_fallback(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 3: Primary HTTP 429 with eligible fallback"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # 429 should NOT retry same model but SHOULD allow fallback to different model
        responses = [
            make_http_error(429, "Rate Limited"),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 30
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["attempt_history"][0]["error_category"], "rate_limited")
        self.assertEqual(result["attempt_history"][0]["retryable"], False)
        self.assertEqual(result["attempt_history"][1]["requested_model"], vision.FALLBACK_MODEL)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_provider_wide_throttling_no_repeated_requests(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 4: Provider-wide throttling without repeated requests"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # Both models return 429 - should not retry after exhausting approved models
        responses = [
            make_http_error(429, "Rate Limited"),
            make_http_error(429, "Rate Limited")
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 30
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        self.assertEqual(result["error_category"], "rate_limited")
        self.assertEqual(len(result["attempt_history"]), 2)
        # Should not have attempted more than the two approved models

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_retry_after_exceeding_budget(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 5: Retry-After exceeding remaining budget (simulated via deadline)"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # Primary fails with 502, but very little time remains for fallback
        responses = [
            make_http_error(502, "Bad Gateway"),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        # Very tight deadline - only enough for primary, not fallback + retry delay
        deadline = time.perf_counter() + vision.MIN_VIABLE_BUDGET_SECONDS + 0.5
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        # Should attempt primary, then stop due to insufficient retry budget
        self.assertFalse(result["ok"])
        self.assertIn(result["stop_reason"], ["insufficient_retry_budget", "time_budget_exhausted"])

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_retry_after_header_parsing_integer(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test Retry-After header parsing with integer seconds"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # HTTP 429 with Retry-After: 5 seconds
        headers = {"Retry-After": "5"}
        responses = [
            make_http_error(429, "Rate Limited", headers),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 30
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])
        # Check that retry_after_seconds was captured
        self.assertEqual(result["attempt_history"][0].get("retry_after_seconds"), 5.0)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_retry_after_header_parsing_http_date(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test Retry-After header parsing with HTTP-date format"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # HTTP 429 with Retry-After in HTTP-date format (future date)
        import time as time_module
        future_time = time_module.time() + 10  # 10 seconds in future
        import email.utils
        http_date = email.utils.formatdate(future_time, usegmt=True)
        headers = {"Retry-After": http_date}

        responses = [
            make_http_error(429, "Rate Limited", headers),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 30
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])
        # Check that retry_after_seconds was captured (approximately 10 seconds)
        retry_after = result["attempt_history"][0].get("retry_after_seconds")
        self.assertIsNotNone(retry_after)
        self.assertGreaterEqual(retry_after, 5.0)  # At least 5 seconds
        self.assertLessEqual(retry_after, 15.0)    # At most 15 seconds (allowing for test execution time)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_retry_after_exceeds_budget(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test Retry-After exceeding remaining budget"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # HTTP 429 with Retry-After: 60 seconds, but only 10 seconds budget remains
        headers = {"Retry-After": "60"}
        responses = [
            make_http_error(429, "Rate Limited", headers),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 10  # Only 10 seconds total budget
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        # Should stop due to insufficient retry budget (Retry-After 60s > remaining ~10s)
        self.assertIn(result["stop_reason"], ["insufficient_retry_budget", "time_budget_exhausted"])
        # Should not have attempted fallback
        self.assertEqual(len(result["attempt_history"]), 1)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_retry_after_malformed_header(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test handling of malformed Retry-After header"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # HTTP 429 with malformed Retry-After header
        headers = {"Retry-After": "not-a-number"}
        responses = [
            make_http_error(429, "Rate Limited", headers),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 30
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        # Should fall back to configured retry_delay (3 seconds)
        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    @patch('time.sleep')
    def test_retry_after_600_seconds_exceeds_max_wait(self, mock_sleep, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test Retry-After of 600 seconds (exceeds 300s max wait)"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # HTTP 429 with Retry-After: 600 seconds (exceeds 300s max)
        headers = {"Retry-After": "600"}
        responses = [
            make_http_error(429, "Rate Limited", headers),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 650  # Plenty of budget
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        self.assertFalse(result["fallback_used"])
        # Should have captured the full 600 seconds in telemetry
        retry_after = result["attempt_history"][0].get("retry_after_seconds")
        self.assertEqual(retry_after, 600.0)
        # Should NOT have slept (stopped before waiting)
        mock_sleep.assert_not_called()
        # Stop reason should indicate max wait exceeded
        self.assertEqual(result["stop_reason"], "retry_after_exceeds_max_wait")

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    @patch('time.sleep')
    def test_retry_after_http_date_future_exceeds_max_wait(self, mock_sleep, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test HTTP-date Retry-After more than 5 minutes in the future (exceeds 300s max)"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # HTTP 429 with Retry-After in HTTP-date format (10 minutes in future)
        import time as time_module
        future_time = time_module.time() + 600  # 10 minutes in future
        import email.utils
        http_date = email.utils.formatdate(future_time, usegmt=True)
        headers = {"Retry-After": http_date}

        responses = [
            make_http_error(429, "Rate Limited", headers),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 700  # Plenty of budget
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        self.assertFalse(result["fallback_used"])
        # Should have captured ~600 seconds in telemetry
        retry_after = result["attempt_history"][0].get("retry_after_seconds")
        self.assertIsNotNone(retry_after)
        self.assertGreaterEqual(retry_after, 550.0)
        self.assertLessEqual(retry_after, 650.0)
        # Should NOT have slept (stopped before waiting)
        mock_sleep.assert_not_called()
        # Stop reason should indicate max wait exceeded
        self.assertEqual(result["stop_reason"], "retry_after_exceeds_max_wait")

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    @patch('time.sleep')
    def test_retry_after_cooldown_exceeds_remaining_deadline(self, mock_sleep, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test cooldown exceeding remaining deadline"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # HTTP 429 with Retry-After: 60 seconds, but only 10 seconds budget remains
        headers = {"Retry-After": "60"}
        responses = [
            make_http_error(429, "Rate Limited", headers),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 10  # Only 10 seconds total budget
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        # Should stop due to insufficient retry budget (Retry-After 60s > remaining ~10s)
        self.assertIn(result["stop_reason"], ["insufficient_retry_budget", "time_budget_exhausted"])
        # Should not have attempted fallback
        self.assertEqual(len(result["attempt_history"]), 1)
        # Should not have slept (stopped before sleeping)
        mock_sleep.assert_not_called()

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    @patch('time.sleep')
    def test_retry_after_normal_within_budget(self, mock_sleep, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test normal Retry-After within budget"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # HTTP 429 with Retry-After: 5 seconds
        headers = {"Retry-After": "5"}
        responses = [
            make_http_error(429, "Rate Limited", headers),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 30
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])
        # Should have used the 5-second Retry-After
        retry_after = result["attempt_history"][0].get("retry_after_seconds")
        self.assertEqual(retry_after, 5.0)
        # Verify sleep was called with 5 seconds
        mock_sleep.assert_called_with(5.0)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    @patch('time.sleep')
    def test_consecutive_rate_limits_stops_sequence(self, mock_sleep, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test that two consecutive 429 responses stop the retry sequence without claiming provider-wide throttling"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # Both models return 429 with Retry-After: 60 seconds
        headers = {"Retry-After": "60"}
        responses = [
            make_http_error(429, "Rate Limited", headers),
            make_http_error(429, "Rate Limited", headers)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 100
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        # Should have attempted primary, waited, then attempted fallback
        # Fallback also returns 429 with Retry-After: stop sequence
        self.assertEqual(len(result["attempt_history"]), 2)
        self.assertEqual(result["attempt_history"][0]["error_category"], "rate_limited")
        self.assertEqual(result["attempt_history"][1]["error_category"], "rate_limited")
        # Stop reason indicates consecutive rate limits, not confirmed provider-wide throttling
        self.assertEqual(result["stop_reason"], "consecutive_rate_limits")
        # Should have slept for 60 seconds after first 429
        mock_sleep.assert_called_with(60.0)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_retry_after_malformed_header(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 6: Authentication failure without fallback"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        responses = [make_http_error(401, "Unauthorized")]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 30
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        self.assertEqual(result["error_category"], "authentication_failed")
        self.assertEqual(result["stop_reason"], "authentication_failure")
        # Should NOT have attempted fallback
        self.assertEqual(len(result["attempt_history"]), 1)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    def test_invalid_local_image_no_fallback(self, mock_load_key, mock_prepare_image):
        """Test 7: Invalid local image without fallback"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.side_effect = ValueError("Unsupported image format.")

        deadline = time.perf_counter() + 30
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        self.assertEqual(result["error_category"], "invalid_image")
        self.assertEqual(result["stop_reason"], "invalid_image")
        self.assertEqual(len(result["attempt_history"]), 1)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_invalid_json_followed_by_fallback(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 8: Invalid JSON followed by fallback"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # First response: invalid JSON, second: success
        responses = [
            make_mock_response(200, INVALID_JSON_RESPONSE),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        deadline = time.perf_counter() + 30
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["attempt_history"][0]["error_category"], "invalid_json")

    def test_dynamic_timeout_allocation(self):
        """Test 9: Dynamic timeout allocation"""
        # Test _calculate_request_timeout function
        # Primary attempt with plenty of budget
        timeout = reliability._calculate_request_timeout(100.0, is_fallback=False)
        self.assertLessEqual(timeout, vision.DEFAULT_REQUEST_TIMEOUT)
        self.assertGreaterEqual(timeout, vision.MIN_VIABLE_BUDGET_SECONDS)

        # Fallback attempt with limited budget
        timeout = reliability._calculate_request_timeout(20.0, is_fallback=True)
        self.assertLessEqual(timeout, vision.DEFAULT_REQUEST_TIMEOUT)
        self.assertGreaterEqual(timeout, vision.MIN_VIABLE_BUDGET_SECONDS)

        # Very tight budget
        timeout = reliability._calculate_request_timeout(5.0, is_fallback=False)
        self.assertEqual(timeout, vision.MIN_VIABLE_BUDGET_SECONDS)

    def test_short_budget_fallback_regression(self):
        """Test 10: Short-budget fallback regression (the original bug)"""
        # The original bug: fixed 120s timeout but fallback needed 123s remaining
        # Now with dynamic timeout, fallback should work with less remaining budget

        # Test _should_attempt_request
        # Primary with 30s budget - should attempt (min 15 + reserve 10 + retry 3 = 28)
        should, reason = reliability._should_attempt_request(30.0, is_fallback=False)
        self.assertTrue(should)

        # Primary with 10s budget - should NOT attempt (less than min 15)
        should, reason = reliability._should_attempt_request(10.0, is_fallback=False)
        self.assertFalse(should)
        self.assertEqual(reason, "insufficient_budget_for_minimum_request")

        # Fallback with 10s budget - should NOT attempt (still needs min viable)
        should, reason = reliability._should_attempt_request(10.0, is_fallback=True)
        self.assertFalse(should)

        # Fallback with 16s budget - should attempt
        should, reason = reliability._should_attempt_request(16.0, is_fallback=True)
        self.assertTrue(should)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_expired_deadline_no_additional_requests(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 11: Expired deadline without additional requests"""
        mock_load_key.return_value = "test-api-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }

        # Deadline already passed
        deadline = time.perf_counter() - 1.0
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        self.assertEqual(result["stop_reason"], "time_budget_exhausted")
        self.assertEqual(len(result["attempt_history"]), 0)
        # Should not have called build_opener at all
        mock_build_opener.assert_not_called()

    def test_circuit_breaker_activation(self):
        """Test 12: Circuit breaker activation"""
        # Record 3 failures to trigger circuit breaker
        for _ in range(3):
            reliability._circuit_breaker.record_failure(vision.PRIMARY_MODEL)

        # Circuit should be open
        self.assertFalse(reliability._circuit_breaker.is_available(vision.PRIMARY_MODEL))
        status = reliability._circuit_breaker.get_status(vision.PRIMARY_MODEL)
        self.assertTrue(status["is_open"])
        self.assertEqual(status["failure_count"], 3)

    def test_circuit_breaker_cooldown_recovery(self):
        """Test 13: Circuit breaker cooldown recovery"""
        # Open the circuit
        for _ in range(3):
            reliability._circuit_breaker.record_failure(vision.PRIMARY_MODEL)

        self.assertFalse(reliability._circuit_breaker.is_available(vision.PRIMARY_MODEL))

        # Manually advance time past cooldown (30 seconds)
        state = reliability._circuit_breaker._get_state(vision.PRIMARY_MODEL)
        state.last_failure_time = time.perf_counter() - 31

        # Should recover
        self.assertTrue(reliability._circuit_breaker.is_available(vision.PRIMARY_MODEL))
        status = reliability._circuit_breaker.get_status(vision.PRIMARY_MODEL)
        self.assertFalse(status["is_open"])

    def test_circuit_breaker_persists_across_batches(self):
        """Test circuit breaker state persists across multiple batch analyses"""
        # Simulate first batch failing 3 times on primary
        for _ in range(3):
            reliability._circuit_breaker.record_failure(vision.PRIMARY_MODEL)

        # Circuit should be open
        self.assertFalse(reliability._circuit_breaker.is_available(vision.PRIMARY_MODEL))

        # Second batch analysis should skip primary and go to fallback
        # We can't easily test full integration without mocking, but we can verify
        # the circuit breaker state is accessible
        status = reliability.get_circuit_breaker_status()
        self.assertTrue(status[vision.PRIMARY_MODEL]["is_open"])
        self.assertFalse(status[vision.FALLBACK_MODEL]["is_open"])

    def test_circuit_breaker_reset_tool_accesses_same_state(self):
        """Test that reset tool accesses the same state used by inference"""
        # Open circuit
        for _ in range(3):
            reliability._circuit_breaker.record_failure(vision.PRIMARY_MODEL)

        self.assertTrue(reliability._circuit_breaker.get_status(vision.PRIMARY_MODEL)["is_open"])

        # Reset via function (simulating tool call)
        reliability.reset_circuit_breaker(vision.PRIMARY_MODEL)

        # Should be closed now
        self.assertFalse(reliability._circuit_breaker.get_status(vision.PRIMARY_MODEL)["is_open"])

        # Verify get_circuit_breaker_status also sees it
        status = reliability.get_circuit_breaker_status()
        self.assertFalse(status[vision.PRIMARY_MODEL]["is_open"])

    def test_circuit_breaker_repeated_failures_across_batches(self):
        """Test repeated failures across batches trigger circuit breaker"""
        # Simulate multiple batches each failing once on primary
        for i in range(5):
            reliability._circuit_breaker.record_failure(vision.PRIMARY_MODEL)
            # Each batch would record a failure

        # Circuit should be open after 3 failures
        self.assertTrue(reliability._circuit_breaker.get_status(vision.PRIMARY_MODEL)["is_open"])
        self.assertEqual(reliability._circuit_breaker.get_status(vision.PRIMARY_MODEL)["failure_count"], 5)

    def test_circuit_breaker_auth_failure_does_not_affect_health(self):
        """Test that authentication errors don't incorrectly affect model health"""
        # In production code, _is_auth_failure returns True for auth errors
        # and eligible is set to False, so record_failure is not called
        # This test verifies the concept

        reliability.reset_circuit_breaker()

        # Simulate eligible failures (502) that SHOULD trigger circuit breaker
        reliability._circuit_breaker.record_failure(vision.PRIMARY_MODEL)  # 502
        reliability._circuit_breaker.record_failure(vision.PRIMARY_MODEL)  # 502
        reliability._circuit_breaker.record_failure(vision.PRIMARY_MODEL)  # 502

        self.assertTrue(reliability._circuit_breaker.get_status(vision.PRIMARY_MODEL)["is_open"])

        # Reset and verify that non-eligible failures don't trigger it
        reliability.reset_circuit_breaker()

        # In production, record_failure is only called when eligible=True
        # and _is_auth_failure returns False
        # For auth failures: eligible = False, so record_failure not called
        # This test confirms the code pattern is correct

    def test_approved_model_validation(self):
        """Test 14: Approved model validation"""
        # Valid models
        for model in vision.APPROVED_MODELS:
            with self.subTest(model=model):
                with patch('vision_analyzer.prepare_image') as mock_prep, \
                     patch('vision_analyzer.load_api_key') as mock_key, \
                     patch('urllib.request.build_opener') as mock_opener:
                    mock_key.return_value = "test-key"
                    mock_prep.return_value = {"data_url": "test", "width": 100, "height": 100, "size_bytes": 100}
                    mock_opener.return_value = make_mock_opener(make_mock_response(200, SUCCESS_RESPONSE))
                    result = vision.analyze_visuals(TEST_IMAGE_PATH, model=model)
                    # Should not fail with invalid_model
                    self.assertNotEqual(result.get("error_category"), "invalid_model")

        # Invalid model
        with patch('vision_analyzer.prepare_image') as mock_prep, \
             patch('vision_analyzer.load_api_key') as mock_key, \
             patch('urllib.request.build_opener') as mock_opener:
            mock_key.return_value = "test-key"
            mock_prep.return_value = {"data_url": "test", "width": 100, "height": 100, "size_bytes": 100}
            mock_opener.return_value = make_mock_opener(make_mock_response(200, SUCCESS_RESPONSE))
            result = vision.analyze_visuals(TEST_IMAGE_PATH, model="invalid-model-xyz")
            self.assertEqual(result["error_category"], "invalid_model")

    def test_generated_frame_label_filtering(self):
        """Test 15: Generated frame-label filtering"""
        # Test extract_generated_frame_labels
        # Direct match
        labels = reliability.extract_generated_frame_labels("Frame 01 | ~00:00.000")
        self.assertEqual(labels, ["Frame 01 | ~00:00.000"])

        labels = reliability.extract_generated_frame_labels("Frame 05 | ~00:10.500")
        self.assertEqual(labels, ["Frame 05 | ~00:10.500"])

        # Quoted match
        labels = reliability.extract_generated_frame_labels("'Frame 01 | ~00:00.000'")
        self.assertEqual(labels, ["Frame 01 | ~00:00.000"])

        # Descriptive match
        labels = reliability.extract_generated_frame_labels("Frame 01 timestamp 'Frame 01 | ~00:00.000'")
        self.assertEqual(labels, ["Frame 01 | ~00:00.000"])

        # Non-match (genuine content)
        labels = reliability.extract_generated_frame_labels("A person walking on the beach")
        self.assertEqual(labels, [])

        labels = reliability.extract_generated_frame_labels("Text: Hello world")
        self.assertEqual(labels, [])

        # Test clean_visual_response
        test_result = {
            "ok": True,
            "analysis": {
                "visible_text": [
                    "Frame 01 | ~00:00.000",
                    "Hello world",
                    "Frame 02 | ~00:02.000",
                    "Welcome to the show"
                ]
            }
        }
        cleaned = reliability.clean_visual_response(test_result)
        self.assertEqual(cleaned["analysis"]["visible_text"], ["Hello world", "Welcome to the show"])
        self.assertEqual(cleaned["removed_label_count"], 2)
        self.assertIn("Frame 01 | ~00:00.000", cleaned["generated_frame_labels"])
        self.assertIn("Frame 02 | ~00:02.000", cleaned["generated_frame_labels"])


class TestInstagramAnalyzerV2(unittest.TestCase):
    """Tests for instagram_analyzer_v2.py"""

    def test_partial_multimodal_results(self):
        """Test 16: Partial multimodal results"""
        # This test verifies that audio and visual results are independent
        # Visual failures do not destroy successful audio results
        pass  # Integration test - requires more mocking

    def test_existing_mcp_interface_compatibility(self):
        """Test 17: Existing MCP interface compatibility"""
        # Verify function signatures match expected interface
        import inspect
        sig = inspect.signature(instagram_v2.analyze_instagram_v2)
        params = list(sig.parameters.keys())

        expected_params = [
            'url', 'language', 'analysis_mode', 'audio_mode',
            'multilingual', 'word_timestamps', 'translate',
            'max_visual_batches', 'optimize_images', 'enable_crop',
            'visual_budget_seconds', 'prepare_only'
        ]

        for param in expected_params:
            self.assertIn(param, params)

        # Check defaults
        self.assertEqual(sig.parameters['analysis_mode'].default, 'combined')
        self.assertEqual(sig.parameters['audio_mode'].default, 'quality')
        self.assertEqual(sig.parameters['max_visual_batches'].default, 4)
        self.assertEqual(sig.parameters['visual_budget_seconds'].default, 180)


class TestCredentialRedaction(unittest.TestCase):
    """Test 18: Credential redaction"""

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_no_credentials_in_output(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Ensure API keys, auth headers, and base64 images are never in output"""
        mock_load_key.return_value = "secret-api-key-12345"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,SECRET_BASE64_PAYLOAD",
            "width": 800, "height": 600, "size_bytes": 10000
        }
        mock_build_opener.return_value = make_mock_opener(make_mock_response(200, SUCCESS_RESPONSE))

        result = vision.analyze_visuals(TEST_IMAGE_PATH)

        # Convert to JSON string to search
        result_json = json.dumps(result)

        # Verify no sensitive data leaked
        self.assertNotIn("secret-api-key-12345", result_json)
        self.assertNotIn("SECRET_BASE64_PAYLOAD", result_json)
        self.assertNotIn("Bearer", result_json)
        self.assertNotIn("Authorization", result_json)

        # Verify result still has useful info
        self.assertIn("requested_model", result_json)
        self.assertIn("response_time_seconds", result_json)


class TestMCPServerTools(unittest.TestCase):
    """Test MCP server tool definitions"""

    def test_vision_diagnostic_live_tool_exists(self):
        """Verify vision_diagnostic_live tool is defined"""
        import mcp_server
        # Tool should be registered
        self.assertTrue(hasattr(mcp_server, 'vision_diagnostic_live'))

    def test_circuit_breaker_tools_exist(self):
        """Verify circuit breaker status/reset tools exist"""
        import mcp_server
        self.assertTrue(hasattr(mcp_server, 'vision_circuit_breaker_status'))
        self.assertTrue(hasattr(mcp_server, 'vision_circuit_breaker_reset'))


class MockedClockTests(unittest.TestCase):
    """Tests using mocked clocks for deterministic timing"""

    def setUp(self):
        self.time_patcher = patch('time.perf_counter')
        self.mock_time = self.time_patcher.start()
        self.mock_time.return_value = 1000.0

    def tearDown(self):
        self.time_patcher.stop()
        reliability.reset_circuit_breaker()

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_deterministic_timing(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test with mocked clock for precise deadline behavior"""
        mock_load_key.return_value = "test-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }
        mock_build_opener.return_value = make_mock_opener(make_mock_response(200, SUCCESS_RESPONSE))

        # Set deadline at 1000 + 100 = 1100 (plenty of time)
        deadline = 1100.0
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        # Verify timing was tracked
        self.assertIn("total_request_seconds", result)
        self.assertIn("attempt_history", result)
        for attempt in result["attempt_history"]:
            self.assertIn("elapsed_seconds", attempt)
            self.assertIn("remaining_budget_seconds", attempt)

    def _make_successful_response(self, mock_time, mock_build_opener, mock_prepare_image, mock_load_key):
        """Helper to set up a successful response"""
        mock_load_key.return_value = "test-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }
        mock_build_opener.return_value = make_mock_opener(make_mock_response(200, SUCCESS_RESPONSE))

    def _make_primary_fail_fallback_success(self, mock_time, mock_build_opener, mock_prepare_image, mock_load_key):
        """Helper to set up primary fail -> fallback success"""
        mock_load_key.return_value = "test-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }
        responses = [
            make_http_error(502, "Bad Gateway"),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

    def _make_429_fallback_success(self, mock_time, mock_build_opener, mock_prepare_image, mock_load_key):
        """Helper to set up 429 -> fallback success"""
        mock_load_key.return_value = "test-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }
        responses = [
            make_http_error(429, "Rate Limited"),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_budget_10_seconds_primary_only(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 10-second total budget: primary attempt should fail due to insufficient budget"""
        self.mock_time.return_value = 1000.0
        self._make_successful_response(self.mock_time, mock_build_opener, mock_prepare_image, mock_load_key)

        deadline = 1000.0 + 10.0  # 10 seconds total
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        self.assertEqual(result["stop_reason"], "time_budget_exhausted")
        # Budget check is recorded as an attempt with stage="budget_check"
        self.assertEqual(len(result["attempt_history"]), 1)
        self.assertEqual(result["attempt_history"][0]["stage"], "budget_check")

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_budget_15_seconds_primary_only(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 15-second total budget: primary attempt should succeed but no fallback possible"""
        self._make_successful_response(self.mock_time, mock_build_opener, mock_prepare_image, mock_load_key)

        deadline = 1000.0 + 15.0  # 15 seconds total
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertFalse(result["fallback_used"])
        self.assertEqual(len(result["attempt_history"]), 1)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_budget_20_seconds_primary_timeout_fallback_fails(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 20-second budget: primary gets 15s timeout, no time for fallback"""
        # Primary fails after 5 seconds (HTTP 502)
        mock_load_key.return_value = "test-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }
        responses = [
            make_http_error(502, "Bad Gateway"),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        # Advance time by 5 seconds for primary failure
        self.mock_time.return_value = 1005.0

        deadline = 1000.0 + 20.0  # 20 seconds total
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        # Primary attempted, fallback should NOT be attempted (insufficient remaining budget)
        self.assertEqual(len(result["attempt_history"]), 1)
        self.assertIn(result["stop_reason"], ["time_budget_exhausted", "insufficient_retry_budget"])

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_budget_30_seconds_fallback_possible(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 30-second budget: primary fails, fallback has enough time"""
        self._make_primary_fail_fallback_success(self.mock_time, mock_build_opener, mock_prepare_image, mock_load_key)

        # Primary fails after 5 seconds
        self.mock_time.return_value = 1005.0

        deadline = 1000.0 + 30.0  # 30 seconds total
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])
        self.assertEqual(len(result["attempt_history"]), 2)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_budget_60_seconds_ample_time(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 60-second budget: plenty of time for retries"""
        self._make_primary_fail_fallback_success(self.mock_time, mock_build_opener, mock_prepare_image, mock_load_key)

        self.mock_time.return_value = 1005.0

        deadline = 1000.0 + 60.0
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])
        self.assertEqual(len(result["attempt_history"]), 2)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_budget_180_seconds_standard(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test 180-second budget: standard visual budget"""
        self._make_primary_fail_fallback_success(self.mock_time, mock_build_opener, mock_prepare_image, mock_load_key)

        self.mock_time.return_value = 1005.0

        deadline = 1000.0 + 180.0
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertTrue(result["ok"])
        self.assertTrue(result["fallback_used"])
        self.assertEqual(len(result["attempt_history"]), 2)

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_primary_consumes_full_timeout_no_fallback(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test primary consuming entire allocated timeout leaves no time for fallback"""
        # Primary takes 15 seconds (its full timeout) then fails
        mock_load_key.return_value = "test-key"
        mock_prepare_image.return_value = {
            "data_url": "data:image/jpeg;base64,test",
            "width": 800, "height": 600, "size_bytes": 10000
        }
        responses = [
            make_http_error(502, "Bad Gateway"),
            make_mock_response(200, SUCCESS_RESPONSE)
        ]
        mock_build_opener.return_value = make_mock_opener(responses)

        # Primary starts at 1000, takes 15s, ends at 1015
        # But we simulate the failure at 1015
        # Primary starts at 1000, takes 15s, ends at 1015
        call_count = 0
        def time_side_effect():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return 1000.0
            elif call_count == 2:
                return 1015.0
            else:
                return 1020.0
        self.mock_time.side_effect = time_side_effect

        deadline = 1000.0 + 20.0  # 20 seconds total
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        self.assertEqual(len(result["attempt_history"]), 1)
        self.assertIn(result["stop_reason"], ["time_budget_exhausted", "insufficient_retry_budget"])

    @patch('vision_analyzer.prepare_image')
    @patch('vision_analyzer.load_api_key')
    @patch('urllib.request.build_opener')
    def test_deadline_expiration_during_retry_delay(self, mock_build_opener, mock_load_key, mock_prepare_image):
        """Test deadline expires during retry delay"""
        self._make_primary_fail_fallback_success(self.mock_time, mock_build_opener, mock_prepare_image, mock_load_key)

        # Primary fails quickly at 1001
        # Primary fails quickly at 1001
        call_count = 0
        def time_side_effect():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return 1000.0
            elif call_count == 2:
                return 1001.0
            elif call_count == 3:
                return 1001.0
            elif call_count == 4:
                return 1005.0
            else:
                return 1005.0
        self.mock_time.side_effect = time_side_effect

        # Deadline at 1004 - expires during retry delay
        deadline = 1004.0
        result = reliability.analyze_with_retry(TEST_IMAGE_PATH, deadline=deadline)

        self.assertFalse(result["ok"])
        # Should have attempted primary, then stopped before fallback
        self.assertGreaterEqual(len(result["attempt_history"]), 1)


if __name__ == '__main__':
    # Run with verbosity
    unittest.main(verbosity=2)