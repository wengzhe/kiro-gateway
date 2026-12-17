# -*- coding: utf-8 -*-

"""Unit tests for kiro_refusals: what Kiro's error bodies mean for retrying."""

import json

import pytest

from kiro.kiro_refusals import (
    backoff_seconds,
    error_reasons,
    is_account_rate_limited,
    is_brief_server_error,
    is_client_invalid,
    is_suspended,
    is_throttle,
    said_wait_seconds,
)


def body(message: str, reason: str = None) -> str:
    data = {"message": message}
    if reason:
        data["reason"] = reason
    return json.dumps(data)


class TestErrorReasons:
    def test_reads_top_level_and_nested_reason(self):
        """
        What it does: Reads the reason at the top level and under "error".
        Goal: both places Kiro puts it are found.
        """
        assert error_reasons(body("x", "TOOL_SCHEMA_INVALID")) == ["TOOL_SCHEMA_INVALID"]
        assert error_reasons(json.dumps({"error": {"reason": "USAGE_LIMIT"}})) == ["USAGE_LIMIT"]
        assert error_reasons("<html>Bad gateway</html>") == []


class TestThrottleVersusAccountLimit:
    def test_user_request_rate_is_a_throttle(self):
        """
        What it does: Classifies Kiro's per-request throttle.
        Goal: it is waited out on the same account, not treated as the account's limit.
        """
        refusal = body("Too many requests", "USER_REQUEST_RATE_EXCEEDED")
        assert is_throttle(refusal)
        assert not is_account_rate_limited(refusal)

    @pytest.mark.parametrize("reason", ["CREDIT_CONSUMPTION_RATE_EXCEEDED", "SERVICE_REQUEST_RATE_EXCEEDED"])
    def test_account_rate_limits_are_not_throttles(self, reason):
        """
        What it does: Classifies an account's own rate limits.
        Goal: they go back for another account instead of being waited out.
        """
        refusal = body("limit", reason)
        assert is_account_rate_limited(refusal)
        assert not is_throttle(refusal)

    def test_kiro_plain_words_account_limit(self):
        """
        What it does: Classifies Kiro's reasonless "Too many requests, please wait" refusal.
        Goal: it is an account limit (Kiro's own app answers on the same account meanwhile).
        """
        assert is_account_rate_limited(body("Too many requests, please wait before trying again."))

    @pytest.mark.parametrize("reason", ["MONTHLY_REQUEST_COUNT", "USAGE_LIMIT"])
    def test_used_up_allowance_is_not_a_throttle(self, reason):
        """
        What it does: Classifies a used-up allowance.
        Goal: waiting a few seconds can't clear it, so it isn't retried.
        """
        assert not is_throttle(body("limit reached", reason))

    def test_model_capacity_is_waited_out(self):
        """
        What it does: Classifies INSUFFICIENT_MODEL_CAPACITY.
        Goal: Kiro says to try again shortly, and this gateway usually has no other account.
        """
        assert is_throttle(body("I am experiencing high traffic", "INSUFFICIENT_MODEL_CAPACITY"))


class TestServerErrors:
    def test_temporarily_unavailable_is_brief(self):
        """
        What it does: Classifies the 500 Kiro sends under load (seen 65 times on this gateway).
        Goal: it is retried on the same account.
        """
        refusal = body("Encountered unexpectedly high load", "MODEL_TEMPORARILY_UNAVAILABLE")
        assert is_brief_server_error(500, refusal)

    @pytest.mark.parametrize("reason", ["TOOL_USE_RESULT_MISMATCH", "TOOL_SCHEMA_INVALID"])
    def test_client_invalid_5xx_is_not_retried(self, reason):
        """
        What it does: Classifies a request Kiro can never take but answers with a 5xx.
        Goal: it is returned at once instead of being sent again.
        """
        refusal = body("bad request", reason)
        assert is_client_invalid(refusal)
        assert not is_brief_server_error(500, refusal)

    def test_non_server_status_is_not_brief(self):
        assert not is_brief_server_error(400, body("x"))


class TestSuspended:
    def test_suspension_by_reason_and_by_words(self):
        """
        What it does: Recognizes a suspended account from its reason and from Kiro's words.
        Goal: a token refresh or another try isn't spent on it.
        """
        assert is_suspended(body("Account suspended", "TEMPORARILY_SUSPENDED"))
        assert is_suspended(body("Your account is suspended: we have locked your account."))
        assert not is_suspended(body("The bearer token included in the request is invalid."))


class TestSaidWait:
    def test_kiro_header_in_milliseconds_comes_first(self):
        """
        What it does: Reads the wait from Kiro's own header, in milliseconds, before the others.
        Goal: the order Kiro's clients read it in is kept.
        """
        headers = {"x-amzn-kiro-ratelimit-retry-after": "2500", "retry-after": "9"}
        assert said_wait_seconds(headers, "") == 2.5

    def test_body_retry_after_milliseconds(self):
        assert said_wait_seconds({}, json.dumps({"retryAfterMilliseconds": 4000})) == 4.0

    def test_retry_after_in_seconds(self):
        assert said_wait_seconds({"retry-after": "7"}, "") == 7.0

    def test_no_wait_said(self):
        assert said_wait_seconds({}, body("Too many requests")) is None


class TestBackoff:
    def test_doubles_with_jitter_and_caps_at_20s(self):
        """
        What it does: Computes the pause before each retry.
        Goal: about 1s, 2s, 4s… with 20% jitter, never above 20s.
        """
        for attempt, base in [(0, 1.0), (1, 2.0), (2, 4.0)]:
            delay = backoff_seconds(attempt)
            assert base * 0.8 <= delay <= base * 1.2
        assert backoff_seconds(10) <= 20.0 * 1.2
