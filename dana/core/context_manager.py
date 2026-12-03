"""Sliding context-window pruner for the ReAct loop's ``messages`` history.

Keeping every turn's Base64 image attachment (see ``dana.core.react_dispatch.
build_user_message``) verbatim in ``messages`` means a 10-turn conversation
re-sends every image it ever saw, in full, on every single subsequent LLM
call — burning tokens, adding latency, and eventually overflowing the
model's context window. ``prune_message_history`` strips the PIXEL DATA out
of older image attachments while leaving the surrounding conversation
(including the text the user attached them with) untouched.

``compact_history_to_ledger`` addresses the same problem for a different
payload: a multi-step ReAct chain's own ``(assistant, tool)`` exchanges.
Re-sending every one of them on every call grew RC1's long sessions to
11.8k prompt tokens. It keeps the most recent exchanges verbatim and turns
each older one into a one-line ledger entry (tool, scalar arguments,
outcome), fitting the whole prompt into a fixed token budget for local and
cloud models alike (RC2). ``compress_tool_result_payload`` is its
JSON-structure-aware shrinker for a verbatim result when even that is too
long; an unresolved error is never compressed, since the system prompt's
own "stop after the same error repeats" instruction depends on the model
still seeing it.

This module only ever touches the payload handed to ``ModelProvider`` for
one LLM call — never the actual ``messages`` list a session's ReAct loop is
built on (dana.api.server's ``react_state``/``visual_state``, or the
websocket history the frontend renders). Every function here is pure: it
returns a new list/dicts rather than mutating its input, so a caller that
prunes right before an LLM call can keep passing the SAME original
``messages`` list into the next loop iteration with its full tool outputs
intact.
"""

from __future__ import annotations

import json
from typing import Any

# What an older, pruned-away image attachment gets replaced with — kept as
# a text content part (not a broken/placeholder image_url) so the resulting
# message stays a valid OpenAI-wire content array with no dangling
# non-data-uri "url" a stricter upstream provider might reject.
OMITTED_IMAGE_PLACEHOLDER = "[Image omitted from history to save context]"


def _count_image_parts(messages: list[dict[str, Any]]) -> int:
    return sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    )


def prune_message_history(messages: list[dict[str, Any]], keep_recent_images: int = 2) -> list[dict[str, Any]]:
    """Returns a NEW ``messages`` list with older image attachments replaced
    by ``OMITTED_IMAGE_PLACEHOLDER`` — every content part that isn't an
    ``image_url`` (including the text part(s) in the same multimodal
    message) is passed through completely unchanged.

    ``keep_recent_images`` counts ``image_url`` parts across the WHOLE
    history, most-recent-first, not per-message or per-turn — a single
    message with 3 attachments only leaves budget for
    ``keep_recent_images - 3`` older images elsewhere in the conversation.
    Non-positive/zero prunes every image found.

    Never mutates ``messages`` or any message/content-part dict within it:
    unaffected messages are returned by the same reference, and only
    messages that actually contain a pruned image get a shallow-copied
    ``content`` list. Safe to call with the SAME ``messages`` object every
    turn — the caller's own conversation history is never altered, only the
    fresh list this function returns.
    """
    total_images = _count_image_parts(messages)
    to_prune = max(0, total_images - max(0, keep_recent_images))
    if to_prune == 0:
        return list(messages)

    pruned: list[dict[str, Any]] = []
    seen_images = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            pruned.append(message)
            continue

        new_content: list[dict[str, Any]] = []
        changed = False
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                if seen_images < to_prune:
                    new_content.append({"type": "text", "text": OMITTED_IMAGE_PLACEHOLDER})
                    changed = True
                else:
                    new_content.append(part)
                seen_images += 1
            else:
                new_content.append(part)

        pruned.append({**message, "content": new_content} if changed else message)

    return pruned


# The tail is kept alongside the head (not just "first N chars...") because
# a tool's own error/verdict is disproportionately likely to be at the END
# of its output (dana.plugins.coder_plugin.engine's own tail-biased error
# truncation documents the same observation for pytest/aider output) — a
# head-only truncation would silently discard exactly the line the model
# most needs to remember a stale tool call actually failed.
_PRUNED_TOOL_OUTPUT_PREFIX = "[Pruned to save context] "


_ALWAYS_PRESERVE_KEYS = frozenset(
    {
        # Identity / location — what the model needs to refer back to a
        # specific object or file in a LATER tool call.
        "name",
        "id",
        "tool_id",
        "path",
        "type",
        "domain",
        # Outcome — whether the step actually happened.
        "ok",
        "status",
        "error",
        "reason",
        "suggestion",
        "message",
        # Numeric geometric parameters — exactly the numbers a later step
        # (a boolean op, a mate, a bounding-box comparison) needs verbatim.
        "length",
        "width",
        "height",
        "radius",
        "diameter",
        "x",
        "y",
        "z",
        "placement",
        "position",
        "centroid",
        "normal",
        "bounding_box",
        "dimensions",
        "target_position",
        "target_normal",
        "mesh_url",
        "screenshot_path",
    }
)

# A scalar value under this length is cheap enough to keep even for a key
# NOT in _ALWAYS_PRESERVE_KEYS — only a large blob (a long description, a
# big list) actually costs meaningful tokens, so only those get dropped.
_CHEAP_SCALAR_CHARS = 60
# A dict/list nested under a non-preserved key deeper than this is
# almost always inspection metadata (tool catalogs, capability listings),
# not something a later step in THIS chain will reference by name — dropped
# rather than recursed into further.
_MAX_COMPRESS_DEPTH = 2


def _is_unresolved_error(payload: Any) -> bool:
    """True if a tool-result JSON payload reports a failure — see
    ``compress_tool_output_history``'s own docstring for why these are
    never compressed, only ever passed through untouched."""
    if not isinstance(payload, dict):
        return False
    if payload.get("ok") is False:
        return True
    status = payload.get("status")
    return isinstance(status, str) and status.strip().lower() == "error"


def _compress_json_value(value: Any, *, depth: int) -> Any:
    if isinstance(value, dict):
        if depth >= _MAX_COMPRESS_DEPTH:
            return "[omitted to save context]"
        out: dict[str, Any] = {}
        for key, sub in value.items():
            keep_key = str(key).lower() in _ALWAYS_PRESERVE_KEYS
            if keep_key:
                out[key] = _compress_json_value(sub, depth=depth + 1)
            elif isinstance(sub, (str, int, float, bool)) and len(str(sub)) <= _CHEAP_SCALAR_CHARS:
                out[key] = sub
            # else: a large/nested value under a non-preserved key — dropped.
        return out
    if isinstance(value, list):
        if depth >= _MAX_COMPRESS_DEPTH:
            return "[omitted to save context]"
        return [_compress_json_value(item, depth=depth + 1) for item in value]
    return value


def compress_tool_result_payload(content: str, *, max_chars: int, head_chars: int, tail_chars: int) -> str:
    """Structured compression for one ``tool``-role message's ``content``.

    Tries JSON-structure-aware filtering first (``_compress_json_value`` —
    keeps every ``_ALWAYS_PRESERVE_KEYS`` field verbatim, at any nesting
    depth, dropping only large/irrelevant fields), which also strictly
    preserves an unresolved error's ``reason``/``suggestion`` even though
    ``compress_tool_output_history`` never calls this for a FULLY unresolved
    error payload in the first place (see ``_is_unresolved_error``) — this
    still matters for a payload that is itself nested one level under a
    non-error key. Falls back to the same head+ellipsis+tail character slice
    ``prune_tool_output_history`` already uses whenever ``content`` isn't
    valid JSON, or the structured pass didn't shrink it enough.
    """
    if len(content) <= max_chars:
        return content
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        parsed = None
    if isinstance(parsed, (dict, list)):
        compressed = _compress_json_value(parsed, depth=0)
        rendered = json.dumps(compressed, separators=(",", ":"), default=str)
        if len(rendered) <= max_chars:
            return rendered
        content = rendered  # still too long — fall through to head/tail on the compressed form
    return f"{_PRUNED_TOOL_OUTPUT_PREFIX}{content[:head_chars]}...{content[-tail_chars:]}"




# --- RC2: rolling ledger compaction under a total-prompt budget ----------
#
# RC1's long sessions re-sent every earlier (assistant, tool) exchange: a
# cloud call reached 11.8k prompt tokens, and the local path dropped old
# exchanges outright, so the model lost what it had already tried. Here the
# most recent exchanges stay verbatim and each older one becomes one ledger
# line (tool, scalar arguments, outcome), so the model keeps the whole
# trajectory at a fixed cost. The CAD state itself is not in the history:
# the caller appends the live state block, which this never touches.

DEFAULT_KEEP_RECENT_EXCHANGES = 3
LEDGER_HEADER = "Earlier steps this turn (oldest first; results summarized, the live CAD state below is current):"
_LEDGER_ARGS_CHARS = 110
_LEDGER_RESULT_CHARS = 150
_LEDGER_SIGNATURE_CHARS = 450
_LEDGER_MAX_LINES = 24


def _scalar_args(arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (json.JSONDecodeError, ValueError):
            return arguments[:_LEDGER_ARGS_CHARS]
    if not isinstance(arguments, dict):
        return ""
    parts = []
    for key, value in arguments.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            text = str(value)
            parts.append(f"{key}={text[:30]}")
        elif isinstance(value, list) and all(isinstance(v, (int, float)) for v in value) and len(value) <= 4:
            parts.append(f"{key}={value}")
        else:
            parts.append(f"{key}=…")
    text = ", ".join(parts)
    return text if len(text) <= _LEDGER_ARGS_CHARS else text[: _LEDGER_ARGS_CHARS - 1] + "…"


def _outcome(content: Any) -> str:
    text = content if isinstance(content, str) else json.dumps(content, default=str)
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError, TypeError):
        payload = None
    if isinstance(payload, dict):
        failed = payload.get("ok") is False or str(payload.get("status", "")).lower() == "error"
        if failed:
            reason = payload.get("error") or payload.get("reason") or payload.get("message") or ""
            out = f"ERROR: {reason}"
        else:
            name = payload.get("name") or payload.get("object") or payload.get("result_name")
            note = payload.get("message") or ""
            out = "ok" + (f": {name}" if name else "") + (f" ({note})" if note and not name else "")
    else:
        out = (text or "").strip().replace("\n", " ")
    out = " ".join(str(out).split())
    # v1.1: a load_specific_tool result's message is the loaded tool's
    # signature; a ledger line keeps it whole, or a model that loaded a
    # tool steps earlier would be left with half its required arguments.
    limit = _LEDGER_SIGNATURE_CHARS if isinstance(payload, dict) and payload.get("schema") else _LEDGER_RESULT_CHARS
    return out if len(out) <= limit else out[: limit - 1] + "…"


def ledger_line(step: int, assistant: dict[str, Any], tool: dict[str, Any]) -> str:
    """One deterministic line for one earlier exchange, e.g.
    ``[step 2] create_freecad_box(name=Plate, length=80) -> ok: Plate``."""
    calls = assistant.get("tool_calls") or []
    call = calls[0] if calls else {}
    fn = call.get("function") or {}
    name = fn.get("name") or call.get("name") or "?"
    return f"[step {step}] {name}({_scalar_args(fn.get('arguments', call.get('arguments')))}) -> {_outcome(tool.get('content'))}"


def _exchanges(tail: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """(assistant index, tool index) pairs in ``tail``: an assistant message
    with tool calls immediately followed by its tool result (the loop's
    one-call-per-turn invariant; see compact_trajectory_to_recent_pairs)."""
    return [(i - 1, i) for i, m in enumerate(tail)
            if m.get("role") == "tool" and i > 0 and tail[i - 1].get("role") == "assistant"]


def compact_history_to_ledger(
    messages: list[dict[str, Any]],
    *,
    count_tokens: Any,
    budget_tokens: int,
    keep_recent: int = DEFAULT_KEEP_RECENT_EXCHANGES,
    reserved_tokens: int = 0,
) -> list[dict[str, Any]]:
    """A NEW message list for one LLM call: the leading system prompt and
    the turn's user request verbatim, one ledger message summarizing every
    exchange older than the last ``keep_recent``, then the recent exchanges
    (and anything after them) verbatim. When the result plus
    ``reserved_tokens`` (tool schemas, the state overlay) is still over
    ``budget_tokens``, the verbatim window shrinks to 2, then 1 exchange,
    then older tool payloads in it are compressed, then the oldest ledger
    lines collapse into a count. The newest exchange is never altered, and
    nothing before the first exchange (system prompt, user request) ever
    is. Deterministic: the same history always yields the same prompt."""
    if not messages:
        return list(messages)
    anchor_end = 1 if messages[0].get("role") == "system" else 0
    user_idx = next((i for i in range(anchor_end, len(messages)) if messages[i].get("role") == "user"), None)
    if user_idx is not None:
        anchor_end = user_idx + 1
    head, tail = messages[:anchor_end], messages[anchor_end:]
    pairs = _exchanges(tail)

    def build(keep: int, compress_window: bool, max_lines: int, prose_chars: int = 1200) -> list[dict[str, Any]]:
        keep = max(1, keep)
        if len(pairs) <= keep:
            window = list(tail)
            lines: list[str] = []
        else:
            start = pairs[-keep][0]
            window = list(tail[start:])
            lines = [ledger_line(n, tail[a], tail[t]) for n, (a, t) in enumerate(pairs[:-keep], start=1)]
        if compress_window:
            last_tool = max((i for i, m in enumerate(window) if m.get("role") == "tool"), default=-1)
            window = [
                {**m, "content": compress_tool_result_payload(m["content"], max_chars=400, head_chars=160,
                                                              tail_chars=160)}
                if m.get("role") == "tool" and i != last_tool and isinstance(m.get("content"), str)
                and not _is_unresolved_error(_json_or_none(m["content"])) else m
                for i, m in enumerate(window)
            ]
        # The model's own prose is not CAD state: RC2's first local run
        # carried a 4,096-token runaway reply (finish_reason "length") into
        # every later prompt. Its tool calls are kept; long text is cut.
        window = [_trim_prose(m, prose_chars) if m.get("role") == "assistant" and i < len(window) - 1 else m
                  for i, m in enumerate(window)]
        if len(lines) > max_lines:
            dropped = len(lines) - max_lines
            lines = [f"[steps 1-{dropped}] {dropped} earlier step(s), summarized away"] + lines[dropped:]
        ledger = [{"role": "system", "content": LEDGER_HEADER + "\n" + "\n".join(lines)}] if lines else []
        return [*head, *ledger, *window]

    def total(candidate: list[dict[str, Any]]) -> int:
        return reserved_tokens + sum(count_tokens(_message_text(m)) for m in candidate)

    attempts = [(keep_recent, False, _LEDGER_MAX_LINES)]
    attempts += [(k, False, _LEDGER_MAX_LINES) for k in (2, 1) if k < keep_recent]
    attempts += [(1, True, _LEDGER_MAX_LINES), (1, True, 12), (1, True, 6, 300)]
    candidate = build(*attempts[0])
    for attempt in attempts[1:]:
        if total(candidate) <= budget_tokens:
            break
        candidate = build(*attempt)
    return candidate


def _trim_prose(message: dict[str, Any], limit: int) -> dict[str, Any]:
    content = message.get("content")
    if not isinstance(content, str) or len(content) <= limit:
        return message
    return {**message, "content": f"{content[:limit]}… [{len(content) - limit} more characters of this reply omitted]"}


def _json_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    text = str(content or "")
    if message.get("tool_calls"):
        text += json.dumps(message["tool_calls"], default=str)
    return text


__all__ = (
    "DEFAULT_KEEP_RECENT_EXCHANGES",
    "LEDGER_HEADER",
    "OMITTED_IMAGE_PLACEHOLDER",
    "compact_history_to_ledger",
    "ledger_line",
    "prune_message_history",
    "compress_tool_result_payload",
)
