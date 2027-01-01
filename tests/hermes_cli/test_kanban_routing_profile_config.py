"""``kanban.routing.active_profile`` / ``profiles`` are registered config keys (intake t_90148d3d)."""

import pytest

from hermes_cli import kanban_routing as kr
from hermes_cli.config import load_config, set_config_value

NOTICE = "not a recognized config key"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "kanban:\n  routing:\n    enabled: true\n    tiers:\n      S: [{model: live-s, provider: anthropic}]\n",
        encoding="utf-8")
    return tmp_path


def _s_models() -> list[str]:
    return [c.model for c in kr.load_routing_config(load_config()["kanban"]).tiers["S"]]


def test_defaults_keep_the_live_tiers(home):
    assert _s_models() == ["live-s"]


def test_switching_profile_and_overriding_a_lane_prints_no_notice(home, capsys):
    set_config_value("kanban.routing.active_profile", "pro")
    assert _s_models() == [c.model for c in kr.PRO_TIERS["S"]]
    set_config_value("kanban.routing.profiles.pro.tiers.S", '[{"model": "mine", "provider": "anthropic"}]')
    assert _s_models() == ["mine"]
    set_config_value("kanban.routing.active_profile", "")
    assert _s_models() == ["live-s"]
    captured = capsys.readouterr()
    assert NOTICE not in captured.out + captured.err


def test_typo_next_to_the_profile_keys_is_still_flagged(home, capsys):
    set_config_value("kanban.routing.active_profil", "pro")
    captured = capsys.readouterr()
    assert NOTICE in captured.out + captured.err
