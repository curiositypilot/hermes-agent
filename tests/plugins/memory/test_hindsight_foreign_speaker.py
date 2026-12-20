"""Opt-in foreign-speaker guard on Hindsight auto-retain."""

import json
import logging
import threading

import pytest
from unittest.mock import AsyncMock

from plugins.memory.hindsight.foreign_speaker import strip_quoted
from tests.plugins.memory.test_hindsight_provider import (
    _clean_env,
    _init_provider,
    _retained_items,
    _write_config,
)

_PATTERN = "marker"


def _texts(p) -> list[str]:
    texts = []
    for item in _retained_items(p):
        for turn in json.loads(item["content"]):
            for msg in turn:
                if msg["role"] == "user":
                    texts.append(msg["content"])
    return texts


def _provider(tmp_path, monkeypatch, *, user_name="", **overrides):
    overrides.setdefault("auto_retain_foreign_speaker_patterns", [_PATTERN])
    _write_config(tmp_path, monkeypatch, **overrides)
    return _init_provider(tmp_path, user_name=user_name)


def _api_exception():
    """The SDK's ApiException when installed; a stand-in when the test fake is injected."""
    import hindsight_client_api.exceptions as exc_mod

    existing = getattr(exc_mod, "ApiException", None)
    if existing is not None:
        return existing

    class ApiException(Exception):
        def __init__(self, status=None, reason=None, **_kwargs):
            self.status = status
            super().__init__(reason or "")

    exc_mod.ApiException = ApiException
    return ApiException


@pytest.mark.parametrize("patterns", [None, []])
def test_empty_patterns_do_not_change_retain(tmp_path, monkeypatch, patterns):
    overrides = {}
    if patterns is not None:
        overrides["auto_retain_foreign_speaker_patterns"] = patterns
    _write_config(tmp_path, monkeypatch, **overrides)
    p = _init_provider(tmp_path)

    p.sync_turn("marker", "ok")
    p._retain_queue.join()

    assert any("marker" in text for text in _texts(p))


def test_match_latches_the_session_and_keeps_earlier_turns(tmp_path, monkeypatch, caplog):
    p = _provider(tmp_path, monkeypatch, auto_retain_foreign_speaker_patterns=["MARKER"])
    caplog.set_level(logging.DEBUG, logger="plugins.memory.hindsight")
    private_text = "unique-private-phrase"

    p.sync_turn("one", "a")
    p.sync_turn("two", "b")
    p._retain_queue.join()
    before = len(_retained_items(p))

    p.sync_turn(f"{private_text} marker", "c")
    p.sync_turn("three", "d")
    p.sync_turn("marker again", "e")
    p._retain_queue.join()

    texts = _texts(p)
    assert len(_retained_items(p)) == before
    assert any("one" in text for text in texts)
    assert any("two" in text for text in texts)
    assert not any("marker" in text for text in texts)
    assert not any("three" in text for text in texts)
    warnings = [r for r in caplog.records if "foreign-speaker pattern" in r.getMessage()]
    assert len(warnings) == 1
    assert p._session_id in warnings[0].getMessage()
    assert "pattern 0" in warnings[0].getMessage()
    assert private_text not in warnings[0].getMessage()
    assert any("skipped (foreign speaker)" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "user",
    [
        "\u00abmarker\u00bb hello",
        "\u201cmarker\u201d hello",
        '"marker" hello',
        "> marker\nhello",
        "```\nmarker\n```\nhello",
        "~~~\nmarker\n~~~\nhello",
    ],
)
def test_quoted_marker_does_not_latch(tmp_path, monkeypatch, user):
    p = _provider(tmp_path, monkeypatch)

    p.sync_turn(user, "ok")
    p.sync_turn("still here", "yes")
    p._retain_queue.join()

    texts = _texts(p)
    assert any("marker" in text for text in texts)
    assert any("still here" in text for text in texts)
    assert p._foreign_speaker_latched is False


def test_marker_outside_a_quote_still_latches(tmp_path, monkeypatch):
    p = _provider(tmp_path, monkeypatch)

    p.sync_turn("\u00abmarker\u00bb but marker is mine", "ok")
    p.sync_turn("later", "no")
    p._retain_queue.join()

    assert _retained_items(p) == []
    assert p._foreign_speaker_latched is True


def test_match_latches_even_when_this_turn_has_no_assistant(tmp_path, monkeypatch):
    p = _provider(tmp_path, monkeypatch)

    p.sync_turn("marker", "")
    p.sync_turn("hello", "ok")
    p._retain_queue.join()

    assert _retained_items(p) == []


@pytest.mark.parametrize("user_name", ["misha b", "  misha b  "])
def test_known_user_name_is_exempt(tmp_path, monkeypatch, user_name):
    p = _provider(tmp_path, monkeypatch, user_name=user_name)

    p.sync_turn("marker", "ok")
    p.sync_turn("later", "yes")
    p._retain_queue.join()

    texts = _texts(p)
    assert any("marker" in text for text in texts)
    assert any("later" in text for text in texts)
    assert p._foreign_speaker_latched is False


def test_blank_user_name_is_not_an_exemption(tmp_path, monkeypatch):
    p = _provider(tmp_path, monkeypatch, user_name="   ")

    p.sync_turn("marker", "ok")
    p._retain_queue.join()

    assert _retained_items(p) == []
    assert p._foreign_speaker_latched is True


def test_session_switch_clears_the_latch(tmp_path, monkeypatch):
    p = _provider(tmp_path, monkeypatch)

    p.sync_turn("marker", "a")
    assert p._foreign_speaker_latched is True
    p.on_session_switch("sess-2")
    assert p._foreign_speaker_latched is False

    p.sync_turn("hello", "b")
    p.sync_turn("marker", "c")
    p.sync_turn("after", "d")
    p._retain_queue.join()

    texts = _texts(p)
    assert any("hello" in text for text in texts)
    assert not any("after" in text for text in texts)
    assert p._session_id == "sess-2"


def test_invalid_regex_is_dropped_and_valid_ones_work(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="plugins.memory.hindsight")
    p = _provider(
        tmp_path,
        monkeypatch,
        auto_retain_foreign_speaker_patterns=["[", "marker"],
    )

    dropped = [r for r in caplog.records if "patterns[0]" in r.getMessage()]
    assert dropped
    assert "not a valid regex" in dropped[0].getMessage()

    p.sync_turn("fine", "a")
    p.sync_turn("marker", "b")
    p.sync_turn("later", "c")
    p._retain_queue.join()

    texts = _texts(p)
    assert any("fine" in text for text in texts)
    assert not any("marker" in text for text in texts)
    assert not any("later" in text for text in texts)


def test_stop_issues_no_delete(tmp_path, monkeypatch):
    p = _provider(tmp_path, monkeypatch, auto_retain_foreign_speaker_action="stop")
    p._client.documents.delete_document = AsyncMock()

    p.sync_turn("one", "a")
    p.sync_turn("marker", "b")
    p.sync_turn("marker again", "c")
    p._retain_queue.join()

    p._client.documents.delete_document.assert_not_awaited()


def test_unknown_action_does_not_delete(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="plugins.memory.hindsight")
    p = _provider(tmp_path, monkeypatch, auto_retain_foreign_speaker_action="erase")
    p._client.documents.delete_document = AsyncMock()

    p.sync_turn("marker", "ok")
    p._retain_queue.join()

    p._client.documents.delete_document.assert_not_awaited()
    assert any("using stop" in r.getMessage() for r in caplog.records)


def test_stop_and_delete_deletes_once_after_the_pending_retain(tmp_path, monkeypatch):
    p = _provider(
        tmp_path,
        monkeypatch,
        auto_retain_foreign_speaker_action="stop_and_delete",
    )
    order = []
    seen = {}
    started = threading.Event()
    release = threading.Event()

    async def retain(**kwargs):
        seen["doc"] = kwargs["document_id"]
        order.append("retain")
        started.set()
        assert release.wait(5)

    async def delete(bank_id, document_id, **_kwargs):
        order.append("delete")
        seen["deleted"] = document_id
        seen["bank"] = bank_id

    p._client.aretain_batch = AsyncMock(side_effect=retain)
    p._client.documents.delete_document = AsyncMock(side_effect=delete)
    try:
        p.sync_turn("hello", "hi")
        assert started.wait(5)
        p.sync_turn("marker", "ok")
        p.sync_turn("marker again", "later")
        assert order == ["retain"]
        release.set()
        p._retain_queue.join()
    finally:
        release.set()
        p.shutdown()

    assert order == ["retain", "delete"]
    assert seen["deleted"] == seen["doc"]
    assert seen["bank"] == "test-bank"


@pytest.mark.parametrize("append", [True, False])
def test_stop_and_delete_drops_the_unsent_tail(tmp_path, monkeypatch, append):
    p = _provider(
        tmp_path,
        monkeypatch,
        retain_every_n_turns=3,
        auto_retain_foreign_speaker_action="stop_and_delete",
    )
    monkeypatch.setattr(
        "plugins.memory.hindsight._check_api_supports_update_mode_append",
        lambda *_a, **_k: append,
    )
    deleted = {}

    async def delete(_bank_id, document_id, **_kwargs):
        deleted["doc"] = document_id

    p._client.documents.delete_document = AsyncMock(side_effect=delete)
    p.sync_turn("one", "a")
    p.sync_turn("two", "b")
    p.sync_turn("marker", "c")
    p._retain_queue.join()

    assert _retained_items(p) == []
    assert deleted["doc"]
    assert p._client.documents.delete_document.await_count == 1

    # A switch must not flush the dropped turns back into the deleted document.
    p.on_session_switch("sess-2")
    p._retain_queue.join()
    assert _retained_items(p) == []


def test_delete_404_is_success(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="plugins.memory.hindsight")
    p = _provider(tmp_path, monkeypatch, auto_retain_foreign_speaker_action="stop_and_delete")
    ApiException = _api_exception()

    async def delete(*_args, **_kwargs):
        raise ApiException(status=404, reason="Not Found")

    p._client.documents.delete_document = AsyncMock(side_effect=delete)
    p.sync_turn("marker", "ok")
    p._retain_queue.join()

    assert not any("delete failed" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("status", [500, None])
def test_delete_failure_warns_and_does_not_raise(tmp_path, monkeypatch, caplog, status):
    caplog.set_level(logging.WARNING, logger="plugins.memory.hindsight")
    p = _provider(tmp_path, monkeypatch, auto_retain_foreign_speaker_action="stop_and_delete")
    ApiException = _api_exception()

    async def delete(*_args, **_kwargs):
        if status is None:
            raise ConnectionError("transport down")
        raise ApiException(status=status, reason="nope")

    p._client.documents.delete_document = AsyncMock(side_effect=delete)
    p.sync_turn("private-user-text marker", "ok")
    p._retain_queue.join()

    failed = [r for r in caplog.records if "delete failed" in r.getMessage()]
    assert len(failed) == 1
    assert p._document_id in failed[0].getMessage()
    assert "private-user-text" not in failed[0].getMessage()


def test_delete_bug_is_not_swallowed_as_a_bank_error(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="plugins.memory.hindsight")
    p = _provider(tmp_path, monkeypatch, auto_retain_foreign_speaker_action="stop_and_delete")
    _api_exception()
    p._client.documents.delete_document = AsyncMock(side_effect=RuntimeError("bug"))

    p.sync_turn("marker", "ok")
    p._retain_queue.join()

    assert not any("delete failed" in r.getMessage() for r in caplog.records)
    assert any("Hindsight retain failed: bug" in r.getMessage() for r in caplog.records)


def test_wizard_schema_defaults_the_guard_off(tmp_path, monkeypatch):
    _write_config(tmp_path, monkeypatch)
    p = _init_provider(tmp_path)
    fields = {field["key"]: field for field in p.get_config_schema()}

    assert fields["auto_retain_foreign_speaker_patterns"]["default"] == []
    assert fields["auto_retain_foreign_speaker_action"]["default"] == "stop"
    assert fields["auto_retain_foreign_speaker_action"]["choices"] == [
        "stop",
        "stop_and_delete",
    ]


def test_strip_quoted_removes_only_complete_spans():
    assert "marker" not in strip_quoted("\u00abmarker\u00bb")
    assert "marker" not in strip_quoted("\u201cmarker\u201d")
    assert "marker" not in strip_quoted('"marker"')
    assert "marker" not in strip_quoted("> marker\nnext")
    assert "marker" not in strip_quoted("```\nmarker\n```")
    # A stray opener must not hide the rest of the message.
    assert "marker" in strip_quoted('"unclosed marker')
    assert "marker" in strip_quoted("```\nmarker")


# The spec's pattern and its must-match / must-not-match lines.
_UK_PATTERN = r"(?<!\w)я\s+(?:\w+\s+){0,2}\w*[аеиіоуяюєї]л(?:а|ась|ася)(?!\w)"
_MERYALA = "бери більші, я міряла циркулем"
_PEREDUMALA = "стоп. я передумала"
_HOTILA = "я би хотіла lego"
_POBACHYLA = "я не побачила"
_KUPYV = "я купив скла"
_POMINJAV = "я поміняв чохла"
_VONA = "вона міряла"
_GOLOSYLA = "я голосила"


def _uk_provider(tmp_path, monkeypatch, **overrides):
    return _provider(
        tmp_path,
        monkeypatch,
        auto_retain_foreign_speaker_patterns=[_UK_PATTERN],
        **overrides,
    )


@pytest.mark.parametrize("user", [_MERYALA, _PEREDUMALA, _HOTILA, _POBACHYLA])
def test_spec_pattern_latches_a_matching_line(tmp_path, monkeypatch, user):
    p = _uk_provider(tmp_path, monkeypatch)

    p.sync_turn("earlier", "a")
    p.sync_turn(user, "b")
    p.sync_turn("later", "c")
    p._retain_queue.join()

    texts = _texts(p)
    assert any("earlier" in text for text in texts)
    assert not any("later" in text for text in texts)
    assert p._foreign_speaker_latched is True


@pytest.mark.parametrize("user", [_KUPYV, _POMINJAV, _VONA])
def test_spec_pattern_leaves_a_non_match(tmp_path, monkeypatch, user):
    p = _uk_provider(tmp_path, monkeypatch)

    p.sync_turn(user, "ok")
    p.sync_turn("later", "yes")
    p._retain_queue.join()

    texts = _texts(p)
    assert any(user in text for text in texts)
    assert any("later" in text for text in texts)
    assert p._foreign_speaker_latched is False


@pytest.mark.parametrize(
    "user",
    [
        "\u00ab" + _GOLOSYLA + "\u00bb",
        "\u201c" + _GOLOSYLA + "\u201d",
        "> " + _MERYALA,
        "```\n" + _MERYALA + "\n```",
    ],
)
def test_spec_pattern_ignores_a_quoted_match(tmp_path, monkeypatch, user):
    p = _uk_provider(tmp_path, monkeypatch)

    p.sync_turn(user, "ok")
    p.sync_turn("later", "yes")
    p._retain_queue.join()

    texts = _texts(p)
    assert any("later" in text for text in texts)
    assert p._foreign_speaker_latched is False


def test_spec_pattern_latch_at_turn_3_of_5(tmp_path, monkeypatch):
    p = _uk_provider(tmp_path, monkeypatch)

    p.sync_turn("one", "a")
    p.sync_turn("two", "b")
    p.sync_turn(_MERYALA, "c")
    p.sync_turn("four", "d")
    p.sync_turn("five", "e")
    p._retain_queue.join()

    texts = _texts(p)
    assert any("one" in text for text in texts)
    assert any("two" in text for text in texts)
    assert not any("four" in text for text in texts)
    assert not any("five" in text for text in texts)
    assert not any(_MERYALA in text for text in texts)


def test_spec_pattern_known_user_name_is_exempt(tmp_path, monkeypatch):
    p = _uk_provider(tmp_path, monkeypatch, user_name="misha b")

    p.sync_turn(_MERYALA, "ok")
    p.sync_turn("later", "yes")
    p._retain_queue.join()

    texts = _texts(p)
    assert any(_MERYALA in text for text in texts)
    assert any("later" in text for text in texts)
    assert p._foreign_speaker_latched is False

