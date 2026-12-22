# Hindsight Memory Provider

Long-term memory with knowledge graph, entity resolution, and multi-strategy retrieval. Supports cloud, local embedded, and local external modes.

## Requirements

- **Cloud:** API key from [ui.hindsight.vectorize.io](https://ui.hindsight.vectorize.io)
- **Local Embedded:** API key for a supported LLM provider (OpenAI, Anthropic, Gemini, Groq, OpenRouter, MiniMax, Ollama, or any OpenAI-compatible endpoint). Embeddings and reranking run locally — no additional API keys needed.
- **Local External:** A running Hindsight instance (Docker or self-hosted) reachable over HTTP.

## Setup

```bash
hermes memory setup    # select "hindsight"
```

The setup wizard installs dependencies automatically via `uv`, walks you through configuration, and offers to seed the bank with a **starter memory template** (a curated set of dispositions/instructions for common agent roles) — you can skip it, and it warns before overwriting an already-configured bank.

Or manually (cloud mode with defaults):
```bash
hermes config set memory.provider hindsight
echo "HINDSIGHT_API_KEY=your-key" >> ~/.hermes/.env
```

### Cloud

Connects to the Hindsight Cloud API. Requires an API key from [ui.hindsight.vectorize.io](https://ui.hindsight.vectorize.io).

### Local Embedded

Hermes spins up a local Hindsight daemon with built-in PostgreSQL. Requires an LLM API key for memory extraction and synthesis. The daemon starts automatically in the background on first use and stops after 5 minutes of inactivity.

Supports any OpenAI-compatible LLM endpoint (llama.cpp, vLLM, LM Studio, etc.) — pick `openai_compatible` as the provider and enter the base URL.

Daemon startup logs: `~/.hermes/logs/hindsight-embed.log`
Daemon runtime logs: `~/.hindsight/profiles/<profile>.log`

To open the Hindsight web UI (local embedded mode only):
```bash
hindsight-embed -p hermes ui start
```

### Local External

Points the plugin at an existing Hindsight instance you're already running (Docker, self-hosted, etc.). No daemon management — just a URL and an optional API key.

## Config

Config file: `~/.hermes/hindsight/config.json`

### Connection

| Key | Default | Description |
|-----|---------|-------------|
| `mode` | `cloud` | `cloud`, `local_embedded`, or `local_external` |
| `api_url` | `https://api.hindsight.vectorize.io` | API URL (cloud and local_external modes) |

### Memory Bank

| Key | Default | Description |
|-----|---------|-------------|
| `bank_id` | `hermes` | Memory bank name (static fallback used when `bank_id_template` is unset or resolves empty) |
| `bank_id_template` | — | Optional template to derive the bank name dynamically. Placeholders: `{profile}`, `{workspace}`, `{platform}`, `{user}`, `{session}`. Example: `hermes-{profile}` isolates memory per active Hermes profile. Empty placeholders collapse cleanly (e.g. `hermes-{user}` with no user becomes `hermes`). |
| `bank_mission` | — | Reflect mission (identity/framing for reflect reasoning). Applied via Banks API. |
| `bank_retain_mission` | — | Retain mission (steers what gets extracted). Applied via Banks API. |

### Recall

| Key | Default | Description |
|-----|---------|-------------|
| `recall_budget` | `mid` | Recall thoroughness: `low` / `mid` / `high` |
| `recall_prefetch_method` | `recall` | Auto-recall method: `recall` (raw facts) or `reflect` (LLM synthesis) |
| `recall_max_tokens` | `4096` | Maximum tokens for recall results |
| `recall_max_input_chars` | `800` | Maximum input query length for auto-recall |
| `recall_prompt_preamble` | — | Custom preamble for recalled memories in context |
| `recall_tags` | — | Tags to filter when searching memories |
| `recall_tags_match` | `any` | Tag matching mode: `any` / `all` / `any_strict` / `all_strict` |
| `recall_types` | `observation` | Fact types surfaced by recall (both auto-recall and the `hindsight_recall` tool). Comma-separated string or JSON list. **Default narrowed to `observation` only** (see "Behavior change" below). Set to `observation,world,experience` to also include raw facts. |
| `auto_recall` | `true` | Automatically recall memories before each turn |
| `recall_sync` | `false` | Recall synchronously against the *current* message each turn (higher relevance, adds recall latency). Default off: recall runs in the background and is injected on the next turn. |
| `recall_indicator` | `true` | Show a `👁️ Hindsight — recalled N memories` status line when auto-recall injects memory. Turn off for customer-facing agents. |
| `recall_min_reranker` | — | Auto-recall relevance floor (0–1), sent as `min_scores: {"reranker": X}`. Results scoring below it are dropped server-side, so an off-topic turn injects nothing instead of the top-N zero-score matches. Unset applies no floor. The explicit `hindsight_recall` tool is never filtered. |
| `recall_state_lines` | `off` | `off` / `shadow` / `on`. Reads the memory-system entity-state index (`data/memory-system/entity-state/index.sqlite` under the default Hermes root, read-only) for auto-recall, the Kanban first-turn recall and the `hindsight_recall` tool. `on` puts up to 3 latest-status lines above the hits and prefixes each older hit with `[older than <key> status YYYY-MM-DD] `. `shadow` serves the unchanged block and appends one row per block to `data/memory-system/state_lines.jsonl` (`on` logs too). A missing, locked, non-v1 or >6 h old index adds nothing. |
| `recall_prefer_observations` | `false` | When `recall_types` mixes `observation` with `world`/`experience`, drop raw facts that an included observation was consolidated from (backfilled with the next results). Applies to auto-recall and the tool. |

> **Behavior change — `recall_types` defaults to `observation` only.**
>
> Previously recall returned all three fact types. It now returns only observations.
>
> Per [Hindsight's docs](https://hindsight.vectorize.io/developer/observations), observations are the **consolidated** knowledge layer Hindsight builds on top of raw facts: deduplicated beliefs grounded in evidence, refined as new facts arrive, with proof counts and freshness signals. Raw `world` / `experience` facts are the individual supporting evidence that feeds them. For per-turn context injection, observations are denser per token and avoid feeding the model multiple raw facts that one observation already summarizes.
>
> Restore the broad recall with `"recall_types": "observation,world,experience"` (string or JSON list) in `~/.hermes/hindsight/config.json`. This applies to **both** auto-recall and the `hindsight_recall` tool — both read the same `recall_types` setting (the tool schema has no per-call `types` argument), so narrowing the default narrows both paths.

### Retain

| Key | Default | Description |
|-----|---------|-------------|
| `auto_retain` | `true` | Automatically retain conversation turns |
| `retain_contexts` | `["primary", "cron"]` | Agent contexts whose turns are auto-retained (`primary`, `cron`, `subagent`, `flush`); `[]` retains nothing automatically |
| `auto_retain_skip_sources` | `[]` | Session sources (`sessions.source`: `oneshot`, `tool`, `cli`, `tui`, `gui`, `desktop`, `acp`, a messaging platform name; list or comma-separated) whose turns are never auto-retained. `["oneshot", "tool"]` drops agent-run `hermes chat -q`/`-z` and `--source tool` sessions; an explicit `--source cli` still retains, and this key never gates the `hindsight_retain` tool |
| `auto_retain_foreign_speaker_patterns` | `[]` | Regexes matched against the user text of a session with no gateway `user_name`. The first match stops auto-retain for the rest of that session (later turns included). Empty disables the guard. Invalid regexes are dropped. Guillemets, curly double quotes, straight double quotes, fenced code and lines starting with `>` are stripped before matching, so a quoted line does not latch. A session that already has `user_name` is exempt. Does not gate the `hindsight_retain` tool |
| `auto_retain_foreign_speaker_action` | `stop` | `stop`: skip auto-retain after a match. `stop_and_delete`: also `DELETE` that session's document once retains already queued have landed; buffered turns not yet sent are dropped. A 404 (nothing stored yet) is success |
| `server_llm_provider` | — | Provider whose model reads retained and reflected content on the Hindsight server (e.g. `anthropic`; mirror the server's retain/reflect LLM). Checked per call against the turn's data class (`kanban.data_policies`): when the class's `providers` allowlist omits it, auto-retain, `hindsight_retain`, `hindsight_reflect` and reflect-method prefetch are refused. Unset fails closed under any allowlist class and passes only `providers: any`. Local recall uses no LLM and is never gated; `mode: cloud` checks provider `hindsight-cloud` for every call, recall included. Update it when the server's LLM changes: a stale name over-blocks after a move to a local model and checks the wrong vendor after a move to another cloud one |
| `retain_kanban_workers` | `true` | Auto-retain turns of Kanban worker sessions (`HERMES_KANBAN_TASK` set) |
| `retain_lineage_tags` | `true` | Tag auto-retained turns `session:<id>` / `parent:<id>`. Each tag set is its own consolidation scope; set `false` to let conversation facts consolidate together (ids stay in metadata) |
| `retain_async` | `true` | Process retain asynchronously on the Hindsight server |
| `retain_every_n_turns` | `1` | Retain every N turns (1 = every turn) |
| `retain_context` | `conversation between Hermes Agent and the User` | Context label for retained memories |
| `retain_tags` | — | Default tags applied to retained memories; merged with per-call tool tags |
| `retain_source` | — | Opt-in `metadata.source` attached to retained memories (identifies the storing client, e.g. `hermes`). Empty by default — no attribution tag ships unless you set it. |
| `tool_retain_strategy` | — | Bank retain-strategy name sent on `hindsight_retain` tool items, together with an agent-note source envelope (`source_kind: agent-note`, `trust: agent`, session title). Empty sends neither; auto-retained turns never carry a strategy |
| `project_registry` | — | Path to a project registry JSON (`{"projects": [{"slug", "aliases"}]}`). `hindsight_retain`, `hindsight_recall` and `hindsight_reflect` rewrite a `project:<alias>` tag to its slug, after `recall_project_aliases`. Only `hindsight_retain` also stores a registry slug the bank's `project` labels lack with a note instead of refusing it |
| `retain_indicator` | `true` | Show a `👁️ Hindsight — saving to memory…` status line when a turn is saved. Turn off for customer-facing agents. |
| `retain_user_prefix` | `User` | Label used before user turns in auto-retained transcripts |
| `retain_assistant_prefix` | `Assistant` | Label used before assistant turns in auto-retained transcripts |

Auto-retain also skips turns whose assistant text is empty or a `[stream error …]` placeholder,
and the environment variable `HINDSIGHT_AUTO_RETAIN=0` switches it off for one process (probe and
test launchers). Each skipped turn logs one debug line with the reason. Explicit
`hindsight_retain` tool calls are never gated by these rules.

`hindsight_retain` checks its `project:` tags instead: each is rewritten through
`recall_project_aliases` and `project_registry`, then a slug that is not a value of the bank's
`project` entity label is refused and nothing is stored. A miss re-fetches the labels once (a
label added within the one-hour cache), and an unreachable bank config stores the tag unchecked.
`hindsight_recall` and `hindsight_reflect` use the same rewrite but never refuse a tag.

### Integration

| Key | Default | Description |
|-----|---------|-------------|
| `memory_mode` | `hybrid` | How memories are integrated into the agent |

**memory_mode:**
- `hybrid` — automatic context injection + tools available to the LLM
- `context` — automatic injection only, no tools exposed
- `tools` — tools only, no automatic injection

### Local Embedded LLM

| Key | Default | Description |
|-----|---------|-------------|
| `llm_provider` | `openai` | `openai`, `anthropic`, `gemini`, `groq`, `openrouter`, `minimax`, `ollama`, `lmstudio`, `openai_compatible` |
| `llm_model` | per-provider | Model name (e.g. `gpt-4o-mini`, `qwen/qwen3.5-9b`) |
| `llm_base_url` | — | Endpoint URL for `openai_compatible` (e.g. `http://192.168.1.10:8080/v1`) |

The LLM API key is stored in `~/.hermes/.env` as `HINDSIGHT_LLM_API_KEY`.

The embedded daemon is a subprocess that cannot see the per-turn secret
scope, so it reads the key from `~/.hindsight/profiles/<profile>.env`
(materialized owner-only at setup and on config change). Key resolution
order is explicit config → secret scope → the on-disk profile env, and the
rewrite path is fail-closed: a build with no key never clobbers a profile
file that already holds one.

## Tools

Available in `hybrid` and `tools` memory modes:

| Tool | Description |
|------|-------------|
| `hindsight_retain` | Store information with auto entity extraction; supports optional per-call `tags` |
| `hindsight_recall` | Multi-strategy search (semantic + entity graph) |
| `hindsight_reflect` | Cross-memory synthesis (LLM-powered) |

## Environment Variables

| Variable | Description |
|----------|-------------|
| `HINDSIGHT_API_KEY` | API key for Hindsight Cloud |
| `HINDSIGHT_LLM_API_KEY` | LLM API key for local mode |
| `HINDSIGHT_API_LLM_BASE_URL` | LLM Base URL for local mode (e.g. OpenRouter) |
| `HINDSIGHT_API_URL` | Override API endpoint |
| `HINDSIGHT_BANK_ID` | Override bank name |
| `HINDSIGHT_BUDGET` | Override recall budget |
| `HINDSIGHT_MODE` | Override mode (`cloud`, `local_embedded`, `local_external`) |

## Client Version

Requires `hindsight-client >= 0.6.1`. The plugin auto-upgrades on session start if an older version is detected.
