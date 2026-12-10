"""Per-task skill pins: normalize the list and check each name resolves for the assignee.

``create_task`` is the one writer every filer shares (``kanban_create`` tool, ``hermes kanban
create --skill``, scripts calling ``create_task`` directly), so a dead pin is refused there
instead of costing two ``kanban_skills_unavailable`` crashes and a gave_up at spawn.
"""

from __future__ import annotations

import json
from typing import Iterable, Optional


def normalize_task_skills(skills: Optional[Iterable[str]]) -> Optional[list[str]]:
    """Strip/dedupe a skills list. Commas are refused (a comma-joined string must
    not land in one argv slot); toolset names are rejected all at once because
    agents that confuse the two usually pass several."""
    if skills is None:
        return None
    from hermes_cli.kanban_db import KNOWN_TOOLSET_NAMES

    cleaned: list[str] = []
    seen: set[str] = set()
    toolset_typos: list[str] = []
    for s in skills:
        name = str(s).strip() if s else ""
        if not name:
            continue
        if "," in name:
            raise ValueError(
                f"skill name cannot contain comma: {name!r} "
                f"(pass a list of separate names instead of a comma-joined string)"
            )
        if name.casefold() in KNOWN_TOOLSET_NAMES:
            toolset_typos.append(name)
            continue
        if name in seen:
            continue
        seen.add(name)
        cleaned.append(name)
    if toolset_typos:
        quoted = ", ".join(repr(n) for n in toolset_typos)
        noun = "is a toolset name" if len(toolset_typos) == 1 else "are toolset names"
        raise ValueError(
            f"{quoted} {noun}, not skill name(s). "
            "Put toolsets in the assignee profile's `toolsets:` config "
            "instead of per-task skills. Skills are named skill bundles "
            "(e.g. `blogwatcher`, `github-code-review`); toolsets are runtime "
            "capabilities (e.g. `web`, `browser`, `terminal`)."
        )
    return cleaned


def refuse_missing_skills(missing: list[str], assignee: Optional[str]) -> None:
    """ValueError naming the pins ``missing_task_skills`` found; no-op when none."""
    if missing:
        raise ValueError(
            f"skill(s) not installed for profile {assignee!r}: {', '.join(missing)}; "
            "pin an installed skill (hermes skills list) or omit skills"
        )


def missing_task_skills(skills: Optional[list[str]], assignee: Optional[str]) -> list[str]:
    """Pinned names the assignee's profile cannot load, in pin order.

    Resolves through the worker's own loader (``skill_view`` after
    ``normalize_skill_lookup_name``, as ``agent.skill_commands._load_skill_payload``), under the
    assignee's home, so local, ``external_dirs`` and ``plugin:skill`` pins behave as at spawn.
    Disabled skills count as missing, as ``build_preloaded_skills_prompt`` treats them. No skills,
    no assignee or an unknown profile → ``[]``: other gates own those cases.
    """
    if not skills:
        return []
    from hermes_cli.kanban_routing import resolve_profile_home

    profile_home = resolve_profile_home(assignee)
    if not profile_home:
        return []
    from agent.skill_utils import get_disabled_skill_names, normalize_skill_lookup_name
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.skills_tool import skill_view

    token = set_hermes_home_override(str(profile_home))
    try:
        disabled = get_disabled_skill_names()
        missing: list[str] = []
        for name in skills:
            loaded = json.loads(skill_view(normalize_skill_lookup_name(name), preprocess=False))
            loaded_name = str(loaded.get("name") or name)
            if not loaded.get("success") or _is_disabled(name, loaded_name, disabled):
                missing.append(name)
        return missing
    finally:
        reset_hermes_home_override(token)


def _is_disabled(identifier: str, loaded_name: str, disabled: set[str]) -> bool:
    """Mirror of ``agent.skill_commands._load_skill_blocks``'s disabled test."""
    if not disabled:
        return False
    return (loaded_name in disabled or identifier in disabled
            or (":" in loaded_name and loaded_name.split(":", 1)[1] in disabled))
