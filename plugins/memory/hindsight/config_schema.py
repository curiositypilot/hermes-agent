"""Hindsight's declared config surface — rendered by the generic desktop panel."""

from plugins.memory.config_schema import (
    KIND_JSON, KIND_SECRET, KIND_SELECT, KIND_TEXT,
    ProviderConfigSchema, ProviderField, ProviderFieldOption,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="hindsight",
    label="Hindsight",
    fields=(
        ProviderField(
            key="mode", label="Mode", kind=KIND_SELECT, default="cloud",
            description="How Hermes connects to Hindsight.",
            options=(
                ProviderFieldOption("cloud", "Cloud", "Hindsight Cloud API (lightweight, just needs an API key)"),
                ProviderFieldOption("local_external", "Local External", "Connect to an existing Hindsight instance"),
            ),
            inline=True,
        ),
        ProviderField(
            key="api_key", label="API key", kind=KIND_SECRET, env_key="HINDSIGHT_API_KEY",
            description="Used to authenticate with the Hindsight API.",
            placeholder="Enter Hindsight API key", inline=True,
        ),
        ProviderField(
            key="api_url", label="API URL", kind=KIND_TEXT, default="https://api.hindsight.vectorize.io",
            aliases=("apiUrl",), env_fallbacks=("HINDSIGHT_API_URL",), inline=True,
        ),
        ProviderField(key="bank_id", label="Bank ID", kind=KIND_TEXT, default="hermes", aliases=("bankId",), inline=True),
        ProviderField(
            key="recall_budget", label="Recall budget", kind=KIND_SELECT, default="mid", aliases=("budget",),
            options=tuple(ProviderFieldOption(b, b) for b in ("low", "mid", "high")),
            inline=True,
        ),
        ProviderField(
            key="auto_retain_foreign_speaker_patterns",
            label="Foreign-speaker patterns",
            kind=KIND_JSON,
            description=(
                "Regexes matched against user text when the session has no "
                "gateway user name. The first match stops auto-retain for the "
                "rest of that session. Empty disables the guard. Quotes, code "
                "fences and lines starting with > are ignored."
            ),
            placeholder='["pattern"]',
        ),
        ProviderField(
            key="auto_retain_foreign_speaker_action",
            label="Foreign-speaker action",
            kind=KIND_SELECT,
            default="stop",
            description=(
                "stop skips auto-retain for the rest of the session. "
                "stop_and_delete also deletes that session's document after "
                "retains already queued have landed."
            ),
            options=(
                ProviderFieldOption("stop", "Stop"),
                ProviderFieldOption("stop_and_delete", "Stop and delete"),
            ),
        ),
    ),
)
