"""Bedrock Converse helpers for the streaming facade (``agent.chat_completion_helpers``): the boto3
call with the adapter's in-attempt recovery, the Relay finalizer for a Converse event stream, and
the shape of a response cut at the --run-budget deadline. Nothing here imports the facade."""

from __future__ import annotations

from agent.errors import EmptyStreamError


def _bedrock_converse_call(api_kwargs: dict, *, stream: bool, on_stream_denied=None):
    """Pop the Hermes routing keys and call ``converse`` / ``converse_stream`` (boto3 directly) with the
    adapter's shared recovery: a cachePoint rejection (Nova: toolConfig.tools, #97281) or a replayed sealed
    reasoning rejection resends once without the offending blocks inside the same attempt; a streaming IAM
    denial hands off to ``on_stream_denied(client, kwargs, exc)``; a stale connection evicts the cached
    client so the outer retry builds a fresh pool. Streaming returns the event stream; else a SimpleNamespace."""
    from agent.bedrock_adapter import (_get_bedrock_runtime_client, invalidate_runtime_client,
        is_stale_connection_error, is_streaming_access_denied_error, normalize_converse_response,
        recover_from_cache_point_rejection, recover_from_redacted_reasoning_rejection)
    region = api_kwargs.pop("__bedrock_region__", "us-east-1")
    api_kwargs.pop("__bedrock_converse__", None)
    client = _get_bedrock_runtime_client(region, api_kwargs.get("modelId"))  # the active model's timeout
    method = client.converse_stream if stream else client.converse
    finish = (lambda raw: raw.get("stream", [])) if stream else normalize_converse_response
    try:
        raw_response = method(**api_kwargs)
    except Exception as exc:
        retry_kwargs = (recover_from_cache_point_rejection(exc, api_kwargs)
                        or recover_from_redacted_reasoning_rejection(exc, api_kwargs))
        if retry_kwargs is not None:
            return finish(method(**retry_kwargs))
        if on_stream_denied is not None and is_streaming_access_denied_error(exc):
            return on_stream_denied(client, api_kwargs, exc)
        if is_stale_connection_error(exc):
            invalidate_runtime_client(region)
        raise
    return finish(raw_response)


def _finalize_bedrock_relay_events(events):
    """Relay finalizer for Bedrock: a stream without messageStop has no complete
    response to record, so return None and let the live consumer raise (#109988)."""
    from agent.bedrock_adapter import stream_converse_with_callbacks
    try:
        return stream_converse_with_callbacks({"stream": list(events)})
    except EmptyStreamError:
        return None


def _bedrock_budget_cut_response(budget, partial):
    """The partial a deadline cut left before ``messageStop``. The adapter reports it as
    ``end_turn``, so mark it ``length`` (the run-budget truncation path keeps the text and ends
    the turn) and drop every toolUse: no tool starts past the deadline and no unpaired toolUse
    is replayed."""
    choice = partial.choices[0]
    choice.finish_reason = "length"
    message = choice.message
    message.tool_calls = None
    message.bedrock_content_blocks = [block for block in message.bedrock_content_blocks or ()
        if "toolUse" not in block] or None
    return budget.mark(partial)
