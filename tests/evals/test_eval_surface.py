"""The offline evals measure one pinned tool surface (Phase 18).

Phase 17 found planning at 1,521 tokens in the main tree and 968 in a
clean git worktree. The cause was the gitignored ``.env``: with
``DANA_CLOUD_PRIMARY`` set, ``tool_calling_provider()`` is ``openrouter``
and schemas keep their first-sentence descriptions; without it the
provider is ``ollama`` and ``strip_tool_schemas`` removes them. The eval
environment now pins the cloud surface, so CI, a worktree and a developer
box measure the same numbers."""

from __future__ import annotations

import eval_harness
import pytest

from dana.core import model_provider
from dana.tools.schema_minify import should_strip_tool_schemas


def test_the_eval_environment_pins_the_full_description_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in eval_harness._ENV.items():
        monkeypatch.setenv(key, value)
    assert model_provider.tool_calling_provider() == "openrouter"
    assert should_strip_tool_schemas(model_provider.tool_calling_provider()) is False


def test_without_the_pin_a_clean_checkout_strips_descriptions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other surface, for the record: what a bare checkout used to measure."""
    monkeypatch.delenv("DANA_CLOUD_PRIMARY", raising=False)
    monkeypatch.delenv("DANA_MINIFY_TOOL_SCHEMAS", raising=False)
    assert model_provider.tool_calling_provider() == "ollama"
    assert should_strip_tool_schemas("ollama") is True
