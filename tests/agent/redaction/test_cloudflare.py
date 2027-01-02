"""Cloudflare prefixed tokens redact; short or embedded look-alikes do not (#176977)."""

from agent.redact import redact_terminal_output


def test_cloudflare_token_prefixes():
    """Cloudflare prefixed tokens redact even in code-like terminal output (#176977)."""
    body = "FAKE" + "0" * 36
    checksum = "f8c5aaaa"
    for prefix in ("cfat_", "cfut_", "cfk_", "cfast_", "cfoat_"):
        token = prefix + body + checksum
        line = f"ValueError: Invalid header value b'Bearer # x\\nCF_TOKEN={token}\\nCF_ACCOUNT=0'"
        result = redact_terminal_output(line, "python3 check.py", force=True)
        assert token not in result, f"{prefix} token survived redaction: {result!r}"
        assert body + checksum not in result, f"{prefix} body survived redaction: {result!r}"


def test_cloudflare_prefix_requires_full_token_shape():
    """Short or embedded Cloudflare-shaped identifiers must not false-positive."""
    body = "A" * 40
    checksum = "f8c5aaaa"
    for benign in (
        "cfat_short",
        "xcfat_" + body + checksum,
        "cfat_" + "A" * 47,
    ):
        assert redact_terminal_output(benign, "python3 check.py", force=True) == benign
