"""The auth failure text names the credential the provider refused (intake t_96ce99d9)."""

import pytest

from agent.error_classifier import classify_api_error
from agent import turn_failure_copy as tfc


class _APIError(Exception):
    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code
        self.body = {"error": {"message": message}}


@pytest.mark.parametrize("status, message, says, never_says", [
    (403, "OAuth authentication is currently not allowed for this organization.", "rejected your sign-in", "API key"),
    (401, "invalid x-api-key", "rejected your API key", "sign-in"),
])
def test_auth_copy_names_the_refused_credential(status, message, says, never_says):
    classified = classify_api_error(_APIError(message, status), provider="anthropic")
    text = tfc.nonretryable_copy(
        classified, provider="anthropic", model="m", summary=f"HTTP {status}: {message}")
    assert says in text and never_says not in text
