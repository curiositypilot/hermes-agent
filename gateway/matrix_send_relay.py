"""Out-of-process Matrix delivery through the gateway that owns the crypto store.

A second E2EE client on the gateway's store and device reuses Olm ratchet steps the gateway already
holds in memory, and the user's devices then fail to decrypt every later reply. So a process that is
not the gateway hands its send over the control socket and never opens the store while a gateway runs.
"""

import json

_OUTCOME_UNKNOWN = "Gateway delivery outcome unknown; not retrying to avoid duplicates"


def _gateway_is_alive(home) -> bool:
    from gateway.control_socket import identify_gateway
    from gateway.status import get_running_pid
    return identify_gateway(home) is not None or get_running_pid(home / "gateway.pid", cleanup_stale=False) is not None


def _serving_home(home):
    """The home whose control socket answers for *home*: one gateway serves every profile."""
    from hermes_cli.gateway import _current_profile_name
    from hermes_cli.gateway_platform_live import serving_gateway_home
    return serving_gateway_home(_current_profile_name() or "default", home.resolve())


def relay_matrix_delivery(chat_id, message, *, media_files=None, thread_id=None, force_document=False):
    """The gateway's send result, an error dict, or None only when no gateway runs for this home."""
    from gateway.control_socket import _MAX_REQUEST_BYTES, CONTROL_PROTOCOL_VERSION, query_gateway_control
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    gateway_home = _serving_home(home)
    live = query_gateway_control(gateway_home, "send-capabilities")
    if not live:
        if not _gateway_is_alive(gateway_home):
            return None
        return {"error": "Matrix message not sent: the running gateway does not accept sends from other "
                         "processes (it runs older code or did not answer), and sending beside it would break "
                         "message decryption. Restart the gateway, then send again"}
    if "matrix-send" not in live.get("supported_verbs", []):
        return {"error": "Matrix message not sent: the running gateway lacks Matrix relay support. "
                         "Restart the gateway, then send again"}
    params = {"home": str(home), "chat_id": chat_id, "message": message, "media_files": media_files or [],
              "thread_id": thread_id, "force_document": force_document}
    # Same envelope as query_gateway_control: the server drops an oversized line without an answer,
    # which would read as "outcome unknown" although nothing was sent.
    envelope = {"verb": "matrix-send", "id": 1, "protocol": CONTROL_PROTOCOL_VERSION, "params": params}
    if len(json.dumps(envelope).encode("utf-8")) + 1 > _MAX_REQUEST_BYTES:
        return {"error": f"Matrix message not sent: it exceeds the gateway's {_MAX_REQUEST_BYTES // 1024} KB "
                         "request limit. Shorten it or attach the text as a file"}
    result = query_gateway_control(gateway_home, "matrix-send", params=params, timeout=60)
    return result if result is not None else {"error": _OUTCOME_UNKNOWN}
