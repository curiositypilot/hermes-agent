"""Anthropic's API spend cap arrives as a 400 invalid_request_error (intake t_96ce99d9)."""

import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class _APIError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.status_code = 400
        self.body = {"error": {"type": "invalid_request_error", "message": message}}


def test_400_spend_cap_is_billing_and_falls_back():
    result = classify_api_error(_APIError(
        "You have reached your specified API usage limits. You will regain access on 2027-01-01 at 00:00 UTC."),
        provider="anthropic")
    assert result.reason == FailoverReason.billing
    assert result.should_rotate_credential is True and result.should_fallback is True


@pytest.mark.parametrize("message", [
    "max_tokens: usage limits field must be an integer",
    "messages: at least one message is required",
])
def test_400_validation_error_is_not_billing(message):
    assert classify_api_error(_APIError(message), provider="anthropic").reason != FailoverReason.billing
