"""Unit tests for dana.core.context_manager's sliding-context-window
pruners: ``prune_message_history`` strips Base64 image attachments out of
older ReAct-loop turns; ``prune_tool_output_history`` truncates stale
``tool``-role result content the same way. Both run right before a
``messages`` history is handed to ``ModelProvider``. Pure-function tests: no
LLM, no websocket, no fixtures beyond plain dicts.
"""

from __future__ import annotations

import copy
import json

from dana.core.context_manager import (
    OMITTED_IMAGE_PLACEHOLDER,
    compress_tool_result_payload,
    prune_message_history,
)


def _text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def _image_part(data_uri: str) -> dict:
    return {"type": "image_url", "image_url": {"url": data_uri}}


def _user_with_image(text: str, data_uri: str) -> dict:
    return {"role": "user", "content": [_text_part(text), _image_part(data_uri)]}


def test_plain_string_content_messages_pass_through_unchanged() -> None:
    messages = [
        {"role": "system", "content": "You are Dana."},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]
    pruned = prune_message_history(messages, keep_recent_images=2)
    assert pruned == messages


def test_no_images_anywhere_is_a_no_op() -> None:
    messages = [
        {"role": "system", "content": "You are Dana."},
        {"role": "user", "content": [_text_part("just text, no image")]},
    ]
    pruned = prune_message_history(messages, keep_recent_images=2)
    assert pruned == messages


def test_images_within_the_keep_budget_are_left_intact() -> None:
    messages = [
        _user_with_image("turn 1", "data:image/png;base64,AAA"),
        _user_with_image("turn 2", "data:image/png;base64,BBB"),
    ]
    pruned = prune_message_history(messages, keep_recent_images=2)
    assert pruned == messages


def test_older_image_beyond_budget_is_replaced_text_preserved() -> None:
    """The core requirement: an image older than the threshold gets its
    base64 data URI replaced with the placeholder, while the text part in
    the SAME message (and every other message) is completely untouched."""
    messages = [
        _user_with_image("what is this part?", "data:image/png;base64,OLDEST"),
        _user_with_image("and this one?", "data:image/png;base64,NEWEST"),
    ]
    pruned = prune_message_history(messages, keep_recent_images=1)

    oldest_content = pruned[0]["content"]
    assert oldest_content[0] == _text_part("what is this part?")  # text untouched
    assert oldest_content[1] == _text_part(OMITTED_IMAGE_PLACEHOLDER)  # image -> placeholder
    assert "OLDEST" not in str(oldest_content)

    newest_content = pruned[1]["content"]
    assert newest_content[1] == _image_part("data:image/png;base64,NEWEST")  # kept verbatim


def test_keep_recent_images_zero_prunes_every_image() -> None:
    messages = [
        _user_with_image("a", "data:image/png;base64,AAA"),
        _user_with_image("b", "data:image/png;base64,BBB"),
    ]
    pruned = prune_message_history(messages, keep_recent_images=0)
    for m in pruned:
        image_parts = [p for p in m["content"] if p["type"] == "image_url"]
        assert image_parts == []


def test_multiple_images_in_one_message_count_individually_toward_budget() -> None:
    multi_image_message = {
        "role": "user",
        "content": [
            _text_part("compare these three views"),
            _image_part("data:image/png;base64,FRONT"),
            _image_part("data:image/png;base64,TOP"),
            _image_part("data:image/png;base64,SIDE"),
        ],
    }
    pruned = prune_message_history([multi_image_message], keep_recent_images=1)
    content = pruned[0]["content"]
    # Only the LAST image (most recent) among the three survives.
    assert content[1] == _text_part(OMITTED_IMAGE_PLACEHOLDER)
    assert content[2] == _text_part(OMITTED_IMAGE_PLACEHOLDER)
    assert content[3] == _image_part("data:image/png;base64,SIDE")


def test_does_not_mutate_the_input_messages_list_or_its_dicts() -> None:
    """Strict requirement: the pruner must only ever affect the payload sent
    to the LLM, never the session's real conversation history — verified
    here by deep-copying before pruning and asserting the original is
    byte-for-byte identical afterward."""
    messages = [
        {"role": "system", "content": "You are Dana."},
        _user_with_image("turn 1", "data:image/png;base64,OLDEST"),
        _user_with_image("turn 2", "data:image/png;base64,NEWEST"),
    ]
    before = copy.deepcopy(messages)

    result = prune_message_history(messages, keep_recent_images=1)

    assert messages == before  # untouched
    assert result != messages  # the returned list actually differs (pruning happened)


def test_tool_and_assistant_messages_are_passed_through_untouched() -> None:
    """Tool-result / assistant messages never carry image content parts in
    this codebase's message shapes (see build_tool_result_message,
    build_assistant_tool_call_message) — the pruner must leave their
    non-list ``content`` (and ``tool_calls``/``tool_call_id`` fields)
    completely alone."""
    messages = [
        _user_with_image("a", "data:image/png;base64,AAA"),
        _user_with_image("b", "data:image/png;base64,BBB"),
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'},
    ]
    pruned = prune_message_history(messages, keep_recent_images=1)
    assert pruned[2] == messages[2]
    assert pruned[3] == messages[3]


# --------------------------------------------------------------------------
# compress_tool_result_payload -- the ledger compaction's structured shrinker
# (the history-level compaction itself: tests/core/test_rc2_prompt_budget.py)
# --------------------------------------------------------------------------


def _box_payload(name: str) -> str:
    return json.dumps(
        {
            "ok": True,
            "name": name,
            "type": "Part::Box",
            "bounding_box": [0.0, 0.0, 0.0, 60.0, 40.0, 20.0],
            "dimensions": {"length": 60.0, "width": 40.0, "height": 20.0},
            "placement": [0.0, 0.0, 0.0],
            "path": "C:/example/freecad_output/sessions/abc/Session_Active.FCStd",
            "unlocked_tools": [f"tool_{i}_with_a_fairly_long_descriptive_name" for i in range(28)],
            "gui_shown": False,
        }
    )


def test_short_payload_is_returned_unchanged() -> None:
    assert compress_tool_result_payload('{"ok": true}', max_chars=300, head_chars=50, tail_chars=50) == '{"ok": true}'


def test_json_payload_keeps_preserved_fields_and_drops_large_ones() -> None:
    out = json.loads(compress_tool_result_payload(_box_payload("Box0"), max_chars=400, head_chars=100, tail_chars=100))
    assert out["name"] == "Box0"
    assert out["type"] == "Part::Box"
    assert out["bounding_box"] == [0.0, 0.0, 0.0, 60.0, 40.0, 20.0]
    assert out["dimensions"] == {"length": 60.0, "width": 40.0, "height": 20.0}
    assert "Session_Active.FCStd" in out["path"]
    assert "unlocked_tools" not in out


def test_non_json_payload_falls_back_to_head_and_tail() -> None:
    raw = ("gitgrep-" * 200)[:1000]
    out = compress_tool_result_payload(raw, max_chars=200, head_chars=50, tail_chars=50)
    assert out != raw and raw[:50] in out and raw[-50:] in out
