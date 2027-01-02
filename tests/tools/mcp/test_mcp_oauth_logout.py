"""MCP logout must not report a retained login as cleared."""

import asyncio
import errno
import os
from argparse import Namespace
from pathlib import Path

import pytest

from hermes_cli import mcp_config
from tests.tools.mcp.fixtures import RunningFakeOAuthServer, reset_mcp_state
from tests.tools.mcp.test_mcp_oauth_refresh_outage import _SignedIn, _token
from tools.mcp.auth import OAuthNonInteractiveError
from tools.mcp.auth.storage import HermesTokenStorage


@pytest.mark.parametrize("all_servers", [False, True])
def test_logout_does_not_silently_skip_lookup_errors(tmp_path, monkeypatch, capsys, all_servers):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_config, "_get_mcp_servers", lambda: {"reports": {"url": "https://reports.example/mcp"}})
    store = HermesTokenStorage("reports")
    path = store._tokens_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    args = Namespace(name=None if all_servers else "reports", all=all_servers)
    assert mcp_config.cmd_mcp_logout(args) == 0
    assert not store._client_binding_lock_path().exists()
    capsys.readouterr()
    path.write_text("{}", encoding="utf-8")

    def fail_once(lookup):
        def checked(target, *args, **kwargs):
            if isinstance(target, (str, Path)) and Path(target) == path:
                patch.undo()
                raise OSError(errno.EIO, "lookup failed")
            return lookup(target, *args, **kwargs)

        return checked

    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", fail_once(os.stat))
        patch.setattr(os, "lstat", fail_once(os.lstat))
        with pytest.raises(OSError, match="lookup failed"):
            mcp_config.cmd_mcp_logout(args)
    assert "Cleared stored OAuth tokens" not in capsys.readouterr().out
    assert path.exists()
    assert mcp_config.cmd_mcp_logout(args) == 0
    assert not path.exists()


@pytest.mark.parametrize("when", ["before the request", "during the refresh"])
def test_running_process_does_not_write_a_removed_sign_in_back(hermes_home, monkeypatch, when):
    """Another process logs out while this one holds the pair in memory: nothing is saved or sent with it, and
    the next sign-in works without a restart."""
    with reset_mcp_state(), RunningFakeOAuthServer() as srv:
        signed_in = _SignedIn(hermes_home, srv, monkeypatch)
        path = signed_in.storage._tokens_path()
        srv.config.refresh_failure = (503, "0")
        signed_in.get()  # the pair is in memory now, and still on disk
        assert path.exists()
        srv.config.refresh_failure = None
        signed_in.skew = 10.0

        if when == "before the request":
            path.unlink()
            expected = []
        else:
            handle = signed_in.provider._handle_refresh_response

            async def removed_meanwhile(response):
                path.unlink()
                return await handle(response)

            monkeypatch.setattr(signed_in.provider, "_handle_refresh_response", removed_meanwhile)
            expected = [("/token", None)]
        assert signed_in.get() == expected
        assert isinstance(signed_in.error, OAuthNonInteractiveError), signed_in.error
        assert not path.exists()
        assert signed_in.provider.context.current_tokens is None

        asyncio.run(signed_in.storage.set_tokens(_token("A2", "R2")))
        assert signed_in.get() == [("/mcp", "Bearer A2")]
        assert signed_in.error is None
