"""Tests for Hindsight's declared config surface."""

from plugins.memory.config_schema import (
    KIND_JSON,
    KIND_SECRET,
    KIND_SELECT,
    get_provider_config_schema,
)


def test_hindsight_is_declared():
    provider = get_provider_config_schema("hindsight")

    assert provider is not None
    assert provider.label == "Hindsight"
    assert {field.key for field in provider.fields} == {
        "mode",
        "api_key",
        "api_url",
        "bank_id",
        "recall_budget",
        "auto_retain_foreign_speaker_patterns",
        "auto_retain_foreign_speaker_action",
    }


def test_connection_fields_stay_inline():
    provider = get_provider_config_schema("hindsight")
    assert provider is not None

    # Connection fields stay in the compact panel. The foreign-speaker guard
    # is a regex list, so it lives in the full-config modal.
    inline = {field.key for field in provider.fields if field.inline}
    assert inline == {"mode", "api_key", "api_url", "bank_id", "recall_budget"}


def test_mode_gating_is_expressed_as_select_options():
    provider = get_provider_config_schema("hindsight")
    assert provider is not None

    mode = next(field for field in provider.fields if field.key == "mode")
    assert mode.kind == KIND_SELECT
    assert mode.allowed_values() == {"cloud", "local_external"}
    # local_embedded is intentionally unsupported on desktop.
    assert "local_embedded" not in mode.allowed_values()


def test_api_key_is_a_secret_bound_to_env():
    provider = get_provider_config_schema("hindsight")
    assert provider is not None

    api_key = next(field for field in provider.fields if field.key == "api_key")
    assert api_key.kind == KIND_SECRET
    assert api_key.is_secret is True
    assert api_key.env_key == "HINDSIGHT_API_KEY"


def test_foreign_speaker_fields():
    provider = get_provider_config_schema("hindsight")
    assert provider is not None
    fields = {field.key: field for field in provider.fields}

    patterns = fields["auto_retain_foreign_speaker_patterns"]
    assert patterns.kind == KIND_JSON
    assert patterns.default == ""

    action = fields["auto_retain_foreign_speaker_action"]
    assert action.kind == KIND_SELECT
    assert action.default == "stop"
    assert action.allowed_values() == {"stop", "stop_and_delete"}
