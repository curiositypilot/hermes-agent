"""Fork: a delegated child's first user turn carries the parent's memory recall on its goal (t_2354171e).

Children stay ``skip_memory=True``: no provider, no writes, no memory tools.
"""
import threading
from unittest.mock import MagicMock, patch

from agent.subagents.progress import child_task_message
from agent.subagents.routes import TaskRoute
from agent.subagents.spawn import _build_children

_CREDS = {"provider": None, "base_url": None, "api_key": None, "api_mode": None, "model": None}


def _build(goals, manager, **kw):
    parent = MagicMock(
        base_url="https://openrouter.ai/api/v1", api_key="k", provider="openrouter", api_mode="chat_completions",
        model="m", platform="cli", _session_db=None, _delegate_depth=0, _active_children=[],
        _active_children_lock=threading.Lock(), _print_fn=None, tool_progress_callback=None,
        enabled_toolsets=["terminal"], disabled_toolsets=[], _memory_manager=manager)
    with patch("run_agent.AIAgent") as agent_cls:
        agent_cls.side_effect = lambda **_: MagicMock()
        children, err = _build_children(
            [{"goal": g} for g in goals], [None] * len(goals), [TaskRoute(creds=dict(_CREDS), routing_cfg={}) for _ in goals],
            top_role="leaf", max_iterations=5, parent_agent=parent, live_deleg_id=None, live_writers=[], **kw)
    assert err is None
    assert all(c.kwargs["skip_memory"] is True for c in agent_cls.call_args_list)
    return [child._delegate_recall for _, _, child in children]


def test_each_child_gets_the_recall_on_its_own_goal():
    manager = MagicMock()
    manager.delegation_contexts.side_effect = lambda goals: [f"fact for {g}" for g in goals]
    assert _build(["a", "b"], manager) == ["fact for a", "fact for b"]
    manager.delegation_contexts.assert_called_once_with(["a", "b"])


def test_no_manager_or_a_continued_child_means_no_recall():
    assert _build(["a"], None) == [""]
    manager = MagicMock()
    assert _build(["a"], manager, rebuild=[{}]) == [""]
    manager.delegation_contexts.assert_not_called()


def test_recall_follows_the_goal_and_keeps_the_shared_prefix():
    plain, recalled = child_task_message("goal", "brief"), child_task_message("goal", "brief", "- fact")
    assert recalled.startswith(plain) and recalled.endswith("RECALLED MEMORY (may be stale; verify before acting):\n- fact")
