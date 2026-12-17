# -*- coding: utf-8 -*-

# Kiro Gateway
# https://github.com/jwadow/kiro-gateway
# Copyright (C) 2025 Jwadow
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""
What Kiro's refusals mean, read from the response body as Kiro's own clients read it.

The HTTP status alone doesn't say what to do: Kiro answers a request it can never
take with a 5xx, an account's own rate limit and its suspension with a 429 or 403,
and a throttle that clears in seconds with a 429 too. Rules follow @mi/magpie-kiro
0.2.0 (itself after kiro.rs and the Kiro IDE), except where noted for this gateway.
"""

import json
import random
import time
from email.utils import parsedate_to_datetime
from typing import Any, List, Mapping, Optional


USER_REQUEST_RATE = "USER_REQUEST_RATE_EXCEEDED"
ACCOUNT_RATE_REASONS = frozenset({"CREDIT_CONSUMPTION_RATE_EXCEEDED", "SERVICE_REQUEST_RATE_EXCEEDED"})
CLIENT_INVALID_REASONS = ("TOOL_USE_RESULT_MISMATCH", "TOOL_SCHEMA_INVALID")
USED_UP_REASONS = ("MONTHLY_REQUEST_COUNT", "USAGE_LIMIT")
SPENT_REASONS = USED_UP_REASONS + ("CONTENT_LENGTH_EXCEEDS_THRESHOLD",)

BRIEF_SERVER_STATUSES = frozenset({500, 502, 503, 504})

# Kiro IDE's throttling backoff: 1s doubling, 20% either way, at most 20s.
BACKOFF_BASE_SECONDS = 1.0
BACKOFF_JITTER = 0.2
BACKOFF_MAX_SECONDS = 20.0


def _parse(body: str) -> Optional[dict]:
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def error_reasons(body: str) -> List[str]:
    """Reason codes of a Kiro error body, at its top level or under "error"."""
    parsed = _parse(body)
    if parsed is None:
        return []
    nested = parsed.get("error") if isinstance(parsed.get("error"), dict) else {}
    return [r for r in (parsed.get("reason"), nested.get("reason")) if isinstance(r, str)]


def _message(body: str) -> str:
    parsed = _parse(body)
    if parsed and isinstance(parsed.get("message"), str):
        return parsed["message"]
    return body or ""


def is_account_rate_limited(body: str) -> bool:
    """This account's own request limit: another account may still answer."""
    reasons = error_reasons(body)
    if USER_REQUEST_RATE in reasons:
        return False
    if any(r in ACCOUNT_RATE_REASONS for r in reasons):
        return True
    message = _message(body).strip().lower()
    return (
        ("suspicious activity" in message and "temporary limits" in message)
        or "5-minute credit limit exceeded" in message
        or message.rstrip(".") == "too many requests, please wait before trying again"
    )


def is_client_invalid(body: str) -> bool:
    """A request Kiro can never take, even when it answers it with a 5xx."""
    body = body or ""
    if any(reason in body for reason in CLIENT_INVALID_REASONS):
        parsed = _parse(body)
        if parsed is None or any(r in CLIENT_INVALID_REASONS for r in error_reasons(body)):
            return True
    return "Expected toolResult blocks" in body


def is_suspended(body: str) -> bool:
    """An account Kiro suspended: a refreshed token or another try gets the same."""
    body = body or ""
    if "TEMPORARILY_SUSPENDED" in body:
        parsed = _parse(body)
        if parsed is None or "TEMPORARILY_SUSPENDED" in error_reasons(body):
            return True
    lower = body.lower()
    return "suspended" in lower and ("locked your account" in lower or "locked it" in lower)


def is_final(body: str) -> bool:
    """Trying again on this account can't change the answer."""
    return is_account_rate_limited(body) or is_client_invalid(body) or is_suspended(body)


def is_brief_server_error(status_code: int, body: str) -> bool:
    """Kiro briefly unable to answer: worth asking again on the same account."""
    body = body or ""
    return (
        status_code in BRIEF_SERVER_STATUSES
        and not any(reason in body for reason in SPENT_REASONS)
        and not is_final(body)
    )


def is_throttle(body: str) -> bool:
    """
    A 429 worth waiting out on the same account.

    Not one: this account's own rate limit, a suspension, or a used-up allowance;
    those go back so another account (or the client's fallback) can answer.
    INSUFFICIENT_MODEL_CAPACITY stays one: Kiro says to try again shortly, and this
    gateway usually has no other account to hand it to.
    """
    if is_account_rate_limited(body) or is_suspended(body):
        return False
    return not any(reason in (body or "") for reason in USED_UP_REASONS)


def said_wait_seconds(headers: Mapping[str, Any], body: str) -> Optional[float]:
    """
    The wait Kiro said before asking again, in seconds, or None.

    Read in the order Kiro's clients read it: x-amzn-kiro-ratelimit-retry-after and
    the body's retryAfterMilliseconds (Kiro IDE, milliseconds), x-amz-retry-after
    (kiro-cli's AWS SDK, milliseconds), then HTTP's Retry-After (seconds or a date).
    """
    def positive(value: Any) -> Optional[float]:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if number > 0 else None

    def header(name: str) -> Optional[str]:
        value = headers.get(name)
        return value if isinstance(value, str) and value else None

    millis = positive(header("x-amzn-kiro-ratelimit-retry-after"))
    if millis is None:
        parsed = _parse(body)
        millis = positive(parsed.get("retryAfterMilliseconds")) if parsed else None
    if millis is None:
        millis = positive(header("x-amz-retry-after"))
    if millis is not None:
        return millis / 1000

    retry_after = header("retry-after")
    if retry_after is None:
        return None
    seconds = positive(retry_after)
    if seconds is not None:
        return seconds
    try:
        return positive(parsedate_to_datetime(retry_after).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def backoff_seconds(attempt: int) -> float:
    """The pause before the next try after the given 0-based attempt."""
    base = min(BACKOFF_MAX_SECONDS, BACKOFF_BASE_SECONDS * (2 ** attempt))
    return base * (1 - BACKOFF_JITTER + random.random() * 2 * BACKOFF_JITTER)
