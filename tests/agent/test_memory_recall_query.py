"""Fork: which turns auto-recall runs for, and the topic it searches (``agent.turn_context``)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.memory_provider import user_text_for_memory
from agent.turn_context import _memory_turn_start_and_prefetch
from gateway.inbound_reply_context import reply_pointer
from session_rules.turns import register_auto_load_scaffold


def _recall(message, job_prompt=""):
    """The manager after one turn start, asked through the real entry point."""
    manager = MagicMock()
    manager.prefetch_all.return_value = "- fact"
    agent = SimpleNamespace(_memory_manager=manager, session_id="s", _user_turn_count=1)
    _memory_turn_start_and_prefetch(agent, message, None, "", job_prompt)
    return manager


def _topic(message, job_prompt=""):
    return _recall(message, job_prompt).prefetch_all.call_args.args[0]


@pytest.mark.parametrize("message", [
    "card", "good", "1", "garmin?", "thanks!",
    "[IMPORTANT: Background process p1 completed (exit code 0).\nOutput: done",
    "[ASYNC DELEGATION COMPLETE — d_1]\nA background subagent you dispatched earlier has finished.",
    "[ASYNC DELEGATION BATCH COMPLETE — d_2]\n--- TASK 1/2 ...",
    "A background subagent you dispatched earlier has finished. Summary: ok",
])
def test_no_recall_without_a_topic(message):
    manager = _recall(message)
    manager.prefetch_all.assert_not_called()
    manager.skip_prefetch.assert_called_once()


@pytest.mark.parametrize("message", ["what did we decide about the deploy?", "昨日の会議の結論は何でしたか"])
def test_an_ordinary_question_is_the_topic(message):
    assert _topic(message) == message


@pytest.mark.parametrize("own", [True, False])
def test_reply_asks_with_the_typed_words_first_then_the_quote_tail(own):
    quote = "start " + "x" * 2000 + "\nsecond line END"
    topic = _topic(f"{reply_pointer(quote, own_message=own)}\n\nwhich one is cheaper?")
    assert topic.startswith("which one is cheaper?\n\n") and topic.endswith("\nsecond line END")
    assert len(topic) <= 800


def test_one_word_reply_recalls_on_the_quote():
    assert _topic(f"{reply_pointer('Job-fit brief: 1. Osavul analyst role')}\n\n1") == (
        "1\n\nJob-fit brief: 1. Osavul analyst role")


def test_cron_turn_asks_with_the_jobs_own_prompt():
    assert _topic("[SYSTEM: cron hint ...]\n\nframe", " what moved in the ledger? ") == "what moved in the ledger?"


def test_providers_never_see_skill_bodies_or_attached_files():
    scaffold = '[IMPORTANT: The "x" skill is auto-loaded. Follow its instructions for this session.]\n\nSKILL BODY\n\n'
    register_auto_load_scaffold(scaffold)
    pointer = reply_pointer("the old plan")
    footer = "\n\n--- Attached Context ---\n\nFILE BODY"
    assert user_text_for_memory(f"{scaffold}fix @file:a.md{footer}") == "fix @file:a.md"
    assert user_text_for_memory(f"{pointer}\n\n{scaffold}fix my bike") == f"{pointer}\n\nfix my bike"
    assert user_text_for_memory(footer.lstrip()) is None
    assert user_text_for_memory("why is --- Attached Context --- there?") == "why is --- Attached Context --- there?"
