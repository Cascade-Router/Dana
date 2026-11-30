"""RC4: every local Ollama call requests a bounded context.

The Kobayashi Maru gauntlet scripts the ReAct model, but the context
distiller still ran after each turn through ``ModelProvider._complete_local``,
which used Ollama's OpenAI-compat ``/v1`` surface. That surface has no
``num_ctx``, so Ollama loaded qwen2.5-coder:14b at its own 32,768-token
default: 12.8 GB, half of it off the 8 GB GPU, and Ollama nearly fell over.
Now the plain local completion goes to the native ``/api/chat`` with
``ollama_num_ctx()`` like the tool-calling paths, and the gauntlet pins that
value (``--num-ctx``, default 8,192).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

import dana.core.model_provider as mp
from dana.core import context_distiller

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_kobayashi_maru  # noqa: E402


@pytest.fixture
def native_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_native(messages: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"content": "summary of the turn", "tool_calls": []}

    def no_openai(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise AssertionError("a local completion went to the OpenAI-compat /v1 surface, which has no num_ctx")

    monkeypatch.setattr(mp, "complete_ollama_native_with_tools", fake_native)
    monkeypatch.setattr(mp, "complete_openai_with_tools", no_openai)
    monkeypatch.delenv("DANA_OLLAMA_NUM_CTX", raising=False)
    return calls


def test_a_plain_local_completion_requests_8192_by_default(native_calls: list[dict[str, Any]]) -> None:
    out = mp.ModelProvider(local_model="qwen2.5-coder:14b").complete(
        [{"role": "user", "content": "hi"}], allow_cloud=False
    )
    assert out == "summary of the turn"
    assert native_calls[0]["num_ctx"] == 8192
    assert native_calls[0]["model"] == "qwen2.5-coder:14b"


def test_the_context_distiller_requests_the_configured_num_ctx(
    native_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DANA_CONTEXT_DISTILL", "1")  # conftest turns it off for every other test
    monkeypatch.setenv("DANA_OLLAMA_NUM_CTX", "4096")
    session: dict[str, Any] = {"turn_counter": 1}
    asyncio.run(context_distiller.distill_turn(session, "make a plate", "Built a 100 x 60 x 5 plate."))
    assert [c["num_ctx"] for c in native_calls] == [4096]
    assert session["working_memory"]["summary"] == "summary of the turn"


def test_the_native_bridge_never_defaults_to_32k() -> None:
    import inspect

    from dana.core.openai_tool_bridge import complete_ollama_native_with_tools

    assert inspect.signature(complete_ollama_native_with_tools).parameters["num_ctx"].default == 8192


def test_kobayashi_pins_num_ctx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DANA_OLLAMA_NUM_CTX", raising=False)
    assert run_kobayashi_maru.default_num_ctx() == 8192
    monkeypatch.setenv("DANA_OLLAMA_NUM_CTX", "32768x")  # unparseable: the safe default
    assert run_kobayashi_maru.default_num_ctx() == 8192
    monkeypatch.setenv("DANA_OLLAMA_NUM_CTX", "6144")
    assert run_kobayashi_maru.default_num_ctx() == 6144
    monkeypatch.delenv("DANA_OLLAMA_NUM_CTX")
    run_kobayashi_maru.apply_num_ctx(8192)
    assert mp.ollama_num_ctx() == 8192
    with pytest.raises(ValueError):
        run_kobayashi_maru.apply_num_ctx(0)
