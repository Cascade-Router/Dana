"""Tests for dana.plugins.vision.image_analysis — the real "vision_tools"
capability domain (dana.core.react_dispatch's _VISION_TOOLS_TOOL_IDS):
analyze_workspace_image and analyze_reference_design. The LLM/VLM provider
is always mocked — these tests never touch a real model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dana.plugins.os import file_system
from dana.plugins.vision import image_analysis


@pytest.fixture(autouse=True)
def _sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "agent_workspace"
    # exist_ok=True: tests/conftest.py's global _isolate_os_tools_sandbox
    # autouse fixture already creates this same tmp_path/agent_workspace
    # directory first — tolerate it already existing rather than raising.
    root.mkdir(exist_ok=True)
    monkeypatch.setattr(file_system, "_SANDBOX_ROOT", root)
    return root


# A clean, unambiguous 10x20x30 box, spread across the standard 3-view
# triple with every number distinct -- analyze_reference_design cross-checks
# the resolved part's extents against it (_compute_deterministic_bbox).
#   FRONT ∩ TOP   = {10.0} -> x=10.0
#   FRONT ∩ RIGHT = {30.0} -> z=30.0
#   TOP   ∩ RIGHT = {20.0} -> y=20.0
_DEFAULT_OCR_MOCK = {"FRONT": ["10.0", "30.0"], "TOP": ["10.0", "20.0"], "RIGHT": ["20.0", "30.0"]}


@pytest.fixture(autouse=True)
def _mock_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let analyze_reference_design's tests hit a real
    easyocr.Reader() -- constructing one loads/downloads real detection +
    recognition models (confirmed live: slow, and network-dependent on a
    fresh machine/CI runner), which every VLM provider call in this file is
    already mocked specifically to avoid.

    Defaults to _DEFAULT_OCR_MOCK (real per-view dimensions) rather than {}
    -- the bounding box now comes entirely from this data, so a test that
    doesn't care about OCR specifically still needs SOME valid triple to
    reach ok: True, same as a real drawing with legible dimensions would.
    Tests that specifically exercise OCR behavior (threading, fallback,
    empty-view handling) override this again via their own
    monkeypatch.setattr(...).
    """
    monkeypatch.setattr(image_analysis, "extract_blueprint_dimensions", lambda file_paths: dict(_DEFAULT_OCR_MOCK))


class _FakeModelProvider:
    """Stands in for dana.core.model_provider.ModelProvider — records its
    constructor kwargs (to verify BYOK api_keys threading) and returns a
    canned description or raises per-candidate, exactly like the real
    complete_vision would on an unreachable/unsupported provider."""

    instances: list["_FakeModelProvider"] = []

    def __init__(self, description: str = "A bar chart with labeled axes.", fail_providers: tuple[str, ...] = (), **kwargs: Any) -> None:
        self.constructor_kwargs = kwargs
        self._description = description
        self._fail_providers = fail_providers
        self.calls: list[dict[str, Any]] = []
        _FakeModelProvider.instances.append(self)

    def complete_vision(self, prompt: str, image_b64: str, *, mime_type: str, provider: str) -> str:
        self.calls.append({"prompt": prompt, "mime_type": mime_type, "provider": provider})
        if provider in self._fail_providers:
            raise RuntimeError(f"{provider} unavailable")
        return self._description


def _mock_provider(
    monkeypatch: pytest.MonkeyPatch,
    *,
    description: str = "A bar chart with labeled axes.",
    fail_providers: tuple[str, ...] = (),
) -> None:
    """Patches image_analysis.ModelProvider so the REAL constructor call
    inside analyze_workspace_image is what populates
    _FakeModelProvider.instances — no throwaway instance created here that
    would shadow it at index 0.
    """
    _FakeModelProvider.instances = []
    monkeypatch.setattr(
        image_analysis,
        "ModelProvider",
        lambda **ctor_kwargs: _FakeModelProvider(description=description, fail_providers=fail_providers, **ctor_kwargs),
    )


def _write_png(sandbox: Path, name: str) -> None:
    (sandbox / name).write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)


class _FakeSequentialProvider:
    """Like _FakeModelProvider, but returns one canned response per call IN
    ORDER rather than the same description every time: analyze_reference_design
    makes a second, repair call when the schema rejects the first answer.
    """

    instances: list["_FakeSequentialProvider"] = []

    def __init__(self, responses: list[str], **kwargs: Any) -> None:
        self.constructor_kwargs = kwargs
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        _FakeSequentialProvider.instances.append(self)

    def complete_vision(self, prompt: str, image_b64: str, *, mime_type: str, provider: str) -> str:
        self.calls.append({"prompt": prompt, "mime_type": mime_type, "provider": provider})
        if not self._responses:
            raise RuntimeError("_FakeSequentialProvider ran out of canned responses")
        return self._responses.pop(0)


def _mock_sequential_provider(monkeypatch: pytest.MonkeyPatch, *, responses: list[str]) -> None:
    """Patches image_analysis.ModelProvider (and forces cloud fallback off,
    so _candidate_providers() is deterministically just ["ollama"] and each
    pass makes exactly one complete_vision call) the same way _mock_provider
    does for the single-response case above.
    """
    _FakeSequentialProvider.instances = []
    monkeypatch.setattr(image_analysis, "cloud_fallback_enabled", lambda: False)
    monkeypatch.setattr(
        image_analysis,
        "ModelProvider",
        lambda **ctor_kwargs: _FakeSequentialProvider(responses=list(responses), **ctor_kwargs),
    )


# --------------------------------------------------------------------------
# Path traversal rejection
# --------------------------------------------------------------------------


def test_rejects_parent_traversal(_sandbox: Path) -> None:
    result = image_analysis.analyze_workspace_image("../outside.png", "describe it")
    assert result["ok"] is False
    assert "outside the sandbox" in result["error"]


def test_rejects_absolute_path(_sandbox: Path, tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere.png"
    result = image_analysis.analyze_workspace_image(str(outside), "describe it")
    assert result["ok"] is False
    assert "outside the sandbox" in result["error"] or "absolute paths are not allowed" in result["error"]


# --------------------------------------------------------------------------
# Non-image / missing file rejection
# --------------------------------------------------------------------------


def test_rejects_non_image_extension(_sandbox: Path) -> None:
    (_sandbox / "notes.txt").write_text("not an image")
    result = image_analysis.analyze_workspace_image("notes.txt", "describe it")
    assert result["ok"] is False
    assert "images are supported" in result["error"]


def test_rejects_unsupported_image_extension(_sandbox: Path) -> None:
    (_sandbox / "anim.gif").write_bytes(b"GIF89a")
    result = image_analysis.analyze_workspace_image("anim.gif", "describe it")
    assert result["ok"] is False
    assert "images are supported" in result["error"]


def test_missing_file_reports_clean_error_not_crash(_sandbox: Path) -> None:
    result = image_analysis.analyze_workspace_image("missing.png", "describe it")
    assert result["ok"] is False
    assert "does not exist" in result["error"]


def test_directory_target_reports_clean_error(_sandbox: Path) -> None:
    (_sandbox / "adir.png").mkdir()
    result = image_analysis.analyze_workspace_image("adir.png", "describe it")
    assert result["ok"] is False
    assert "not a file" in result["error"]


# --------------------------------------------------------------------------
# Successful VLM handoff
# --------------------------------------------------------------------------


def test_successful_vlm_handoff_returns_description(_sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_png(_sandbox, "chart.png")
    _mock_provider(monkeypatch, description="A line chart showing revenue over time, axes labeled.")

    result = image_analysis.analyze_workspace_image("chart.png", "Are the axes labeled?")

    assert result["ok"] is True
    assert result["path"] == "chart.png"
    assert result["query"] == "Are the axes labeled?"
    assert result["description"] == "A line chart showing revenue over time, axes labeled."


def test_empty_query_defaults_to_generic_description_request(_sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_png(_sandbox, "chart.png")
    _mock_provider(monkeypatch)

    result = image_analysis.analyze_workspace_image("chart.png", "")

    assert result["ok"] is True
    assert result["query"] == "Describe what is shown in this image."


def test_correct_mime_type_is_passed_for_jpeg(_sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (_sandbox / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0")
    _mock_provider(monkeypatch)

    image_analysis.analyze_workspace_image("photo.jpg", "describe it")

    assert _FakeModelProvider.instances[0].calls[0]["mime_type"] == "image/jpeg"


def test_api_keys_are_threaded_into_model_provider_constructor(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(_sandbox, "chart.png")
    _mock_provider(monkeypatch)

    image_analysis.analyze_workspace_image("chart.png", "describe it", api_keys={"openai": "sk-session-key"})

    assert _FakeModelProvider.instances[0].constructor_kwargs == {"api_keys": {"openai": "sk-session-key"}}


def test_all_providers_failing_reports_clean_error_with_attempts(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Explicit, not ambient: this test's premise is "ollama is the ONLY
    # candidate and it fails" -- relying on cloud fallback happening to be
    # off in whatever .env the test runner's machine has would make this
    # fragile to that machine's own local config (confirmed live: this
    # machine's own .env sets DANA_ALLOW_CLOUD_FALLBACK=1 for real local
    # dev use, which silently turned this into a 2-candidate case where the
    # second one succeeds in the mock, flipping the assertion).
    monkeypatch.setattr(image_analysis, "cloud_fallback_enabled", lambda: False)
    _write_png(_sandbox, "chart.png")
    _mock_provider(monkeypatch, fail_providers=("ollama",))

    result = image_analysis.analyze_workspace_image("chart.png", "describe it")

    assert result["ok"] is False
    assert result["error"] == "all VLM providers failed"
    assert any("ollama" in attempt for attempt in result["attempts"])


def test_candidate_providers_defaults_to_ollama_only_when_cloud_fallback_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(image_analysis, "cloud_fallback_enabled", lambda: False)
    assert image_analysis._candidate_providers() == ["ollama"]


# --------------------------------------------------------------------------
# analyze_reference_design — two-pass CSG extraction + numerical-integrity gate
# --------------------------------------------------------------------------

# A sketch graph as a vision model would report it: topology, relations and
# the printed text of each dimension. No coordinate, no derived number.
_GRAPH = {
    "base": {"kind": "plate", "name": "Bracket"},
    "features": [{"id": "bore", "kind": "hole"}],
    "callouts": [
        {"target": "base.length", "text": "10"},
        {"target": "base.width", "text": "20"},
        {"target": "base.thickness", "text": "30"},
        {"target": "bore.diameter", "text": "Ø4"},
    ],
}
_GRAPH_OK = json.dumps(_GRAPH)


def test_analyze_reference_design_returns_the_graph_and_the_code_resolution(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=[_GRAPH_OK])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert result["ok"] is True
    assert result["sketch"]["base"]["kind"] == "plate"
    resolution = result["resolution"]
    assert resolution["ok"] is True and resolution["clarifications"] == []
    assert resolution["parameters"]["bore.diameter"] == 4.0
    assert resolution["positions"]["bore"] == [[5.0, 10.0, 30.0]]  # centred by code, not read
    assert "steps" not in resolution  # the model never sees tool calls to retype
    assert "build_part_from_sketch" in result["next"]
    # One extraction pass; the OCR cross-check agrees with 10 x 20 x 30.
    assert len(_FakeSequentialProvider.instances[0].calls) == 1
    assert not any("OCR" in n for n in resolution["notes"])


def test_analyze_reference_design_surfaces_clarifications_instead_of_guessing(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = {**_GRAPH, "callouts": [c for c in _GRAPH["callouts"] if c["target"] != "base.width"]}
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=[json.dumps(graph)])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert result["ok"] is True and result["resolution"]["ok"] is False
    assert result["resolution"]["clarifications"][0]["target"] == "base.width"
    assert "Ask the user" in result["next"]


def test_analyze_reference_design_flags_an_ocr_disagreement(_sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    graph = json.loads(_GRAPH_OK)
    graph["callouts"][0]["text"] = "12"  # OCR of the three views says 10
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=[json.dumps(graph)])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert any("OCR of the three views suggests 10 × 20 × 30" in n for n in result["resolution"]["notes"])


@pytest.mark.parametrize("bad", [
    {**_GRAPH, "features": [{"id": "bore", "kind": "hole", "x": 5, "y": 10}]},  # a coordinate
    {**_GRAPH, "script": "import FreeCAD"},
    {"primitives": [{"id": "p1", "type": "box"}]},  # the old CSG blueprint shape
])
def test_a_rejected_graph_gets_one_repair_pass_with_the_schema_errors(
    bad: dict[str, Any], _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=[json.dumps(bad), _GRAPH_OK])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert result["ok"] is True
    calls = _FakeSequentialProvider.instances[0].calls
    assert len(calls) == 2 and "rejected by the schema" in calls[1]["prompt"]


def test_a_graph_rejected_twice_fails_cleanly(_sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = json.dumps({**_GRAPH, "callouts": [{"target": "base.length", "text": "about ten"}]})
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=[bad, bad])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert result["ok"] is False
    assert "rejected twice" in result["error"] and "not a dimension callout" in result["error"]


def test_analyze_reference_design_json_decode_failure(_sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=["this is not json"])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert result["ok"] is False
    assert "no JSON" in result["error"]
    assert any("JSON decode failed" in attempt for attempt in result["attempts"])


def test_analyze_reference_design_strips_markdown_code_fence(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=["```json\n" + _GRAPH_OK + "\n```"])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert result["ok"] is True and result["resolution"]["ok"] is True


def test_analyze_reference_design_threads_ocr_text_and_the_field_guide_into_the_prompt(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(_sandbox, "front.png")
    monkeypatch.setattr(
        image_analysis, "extract_blueprint_dimensions", lambda file_paths: {"FRONT": ["60.0", "50.0"]}
    )
    _mock_sequential_provider(monkeypatch, responses=[_GRAPH_OK])

    image_analysis.analyze_reference_design(["front.png"])

    prompt = _FakeSequentialProvider.instances[0].calls[0]["prompt"]
    assert "HARD DIMENSIONAL CONSTRAINTS" in prompt and "FRONT VIEW" in prompt
    assert "60.0" in prompt and "50.0" in prompt
    assert "Never compute, convert, add or estimate a number" in prompt
    assert "flange diameter, thickness, bore_diameter" in prompt  # the field guide, from the schema


def test_analyze_reference_design_without_ocr_still_reads_the_sketch(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No legible printed text: the prompt says not to guess, and the
    resolution rests on the callouts the model transcribed."""
    monkeypatch.setattr(image_analysis, "extract_blueprint_dimensions", lambda file_paths: {})
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=[_GRAPH_OK])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert result["ok"] is True
    prompt = _FakeSequentialProvider.instances[0].calls[0]["prompt"]
    assert "HARD DIMENSIONAL CONSTRAINTS" not in prompt
    assert "do not attempt to guess exact millimeter tolerances" in prompt.lower()


def test_analyze_reference_design_ignores_view_with_no_dimensions_found(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A view whose OCR list came back empty must not produce an empty
    "- VIEW dimensions: " line in the prompt."""
    _write_png(_sandbox, "front.png")
    monkeypatch.setattr(
        image_analysis,
        "extract_blueprint_dimensions",
        lambda file_paths: {"FRONT": ["60.0"], "TOP": []},
    )
    _mock_sequential_provider(monkeypatch, responses=[_GRAPH_OK])

    image_analysis.analyze_reference_design(["front.png"])

    prompt = _FakeSequentialProvider.instances[0].calls[0]["prompt"]
    assert "FRONT VIEW" in prompt
    assert "TOP VIEW" not in prompt


def test_analyze_reference_design_reports_ocr_view_collision_as_clean_failure(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """extract_blueprint_dimensions raises ValueError on a cross-file view
    label collision (see ocr_grounding.py); analyze_reference_design returns
    it as an error instead of crashing the ReAct dispatch."""
    _write_png(_sandbox, "front_wide.png")
    _write_png(_sandbox, "front_closeup.png")

    def raise_collision(file_paths: list[str]) -> dict[str, list[str]]:
        raise ValueError("Multiple reference images resolved to the same view 'FRONT'")

    monkeypatch.setattr(image_analysis, "extract_blueprint_dimensions", raise_collision)
    # _stitch_images would choke on _write_png's fake PNG bytes first.
    monkeypatch.setattr(image_analysis, "_stitch_images", lambda paths: "STITCHED_COMPOSITE_B64")

    result = image_analysis.analyze_reference_design(["front_wide.png", "front_closeup.png"])

    assert result["ok"] is False
    assert "FRONT" in result["error"]


def test_analyze_reference_design_multi_view_uses_stitched_composite(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """3 file_paths go through _stitch_images, one composite image, not 3
    image_url blocks (see _stitch_images's docstring for why)."""
    _write_png(_sandbox, "front.png")
    _write_png(_sandbox, "top.png")
    _write_png(_sandbox, "right.png")
    monkeypatch.setattr(image_analysis, "_stitch_images", lambda paths: "STITCHED_COMPOSITE_B64")
    _mock_sequential_provider(monkeypatch, responses=[_GRAPH_OK])

    result = image_analysis.analyze_reference_design(["front.png", "top.png", "right.png"])

    assert result["ok"] is True
    calls = _FakeSequentialProvider.instances[0].calls
    assert len(calls) == 1 and calls[0]["mime_type"] == "image/png"


def test_analyze_reference_design_rejects_missing_file() -> None:
    result = image_analysis.analyze_reference_design(["missing.png"])
    assert result["ok"] is False
    assert "does not exist" in result["error"]


def test_analyze_reference_design_rejects_empty_file_paths() -> None:
    result = image_analysis.analyze_reference_design([])
    assert result["ok"] is False
    assert "at least one file_path is required" in result["error"]


# --------------------------------------------------------------------------
# Registry / routing wiring
# --------------------------------------------------------------------------


def test_analyze_workspace_image_is_not_mutating() -> None:
    import dana.core.react_dispatch as rd

    assert rd.is_mutating_tool("analyze_workspace_image") is False


def test_analyze_workspace_image_registered_in_vision_tools_domain() -> None:
    import dana.core.react_dispatch as rd

    assert "analyze_workspace_image" in rd.TOOL_HANDLERS
    assert "analyze_workspace_image" in rd._VISION_TOOLS_TOOL_IDS
    assert rd._CAPABILITY_TOOL_IDS["vision_tools"] == rd._VISION_TOOLS_TOOL_IDS


def test_execute_vision_analysis_is_reachable_through_vision_tools() -> None:
    """Regression: it had a handler but sat in no domain, so the agent could
    never see or call it."""
    import dana.core.react_dispatch as rd

    assert "execute_vision_analysis" in rd._tool_ids_for_plugins(frozenset({"vision_tools"}))
    assert "execute_vision_analysis" not in rd._tool_ids_for_plugins(frozenset())


def test_every_tools_json_entry_is_reachable_from_some_domain() -> None:
    import json
    from pathlib import Path

    import dana.core.react_dispatch as rd

    tools_json = Path(rd.__file__).resolve().parents[1] / "tools" / "tools.json"
    ids = {t["id"] for t in json.loads(tools_json.read_text(encoding="utf-8"))["tools"]}
    reachable = set(rd._CORE_TOOL_IDS).union(*rd._CAPABILITY_TOOL_IDS.values())
    assert ids - reachable == set()


def test_dispatch_tool_call_threads_api_keys_end_to_end(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one end-to-end proof that dana.core.react_dispatch.dispatch_tool_call
    actually threads api_keys through to this tool's handler (not just the
    module function tested directly above)."""
    import dana.core.react_dispatch as rd
    from dana.tools.schema import ToolCall

    _write_png(_sandbox, "chart.png")
    _mock_provider(monkeypatch)

    call = ToolCall(tool_id="analyze_workspace_image", arguments={"file_path": "chart.png", "query": "describe it"})
    result = rd.dispatch_tool_call(call, engine=None, control_plane=None, api_keys={"openai": "sk-dispatch-key"})

    assert result.ok is True
    assert _FakeModelProvider.instances[0].constructor_kwargs == {"api_keys": {"openai": "sk-dispatch-key"}}


def test_dispatch_tool_call_traversal_is_digested_not_crashed(monkeypatch: pytest.MonkeyPatch) -> None:
    import dana.core.react_dispatch as rd
    from dana.tools.schema import ToolCall

    call = ToolCall(
        tool_id="analyze_workspace_image", arguments={"file_path": "../escape.png", "query": "describe it"}
    )
    result = rd.dispatch_tool_call(call, engine=None, control_plane=None)

    assert result.ok is False
    assert "outside the sandbox" in result.payload.get("raw_error", "")


def test_other_tools_are_unaffected_by_api_keys_threading(monkeypatch: pytest.MonkeyPatch) -> None:
    """_TOOLS_NEEDING_API_KEYS must be a narrow allowlist — an ordinary
    3-argument handler (system_state) must keep working with no api_keys
    kwarg passed to it at all."""
    import dana.core.react_dispatch as rd
    from dana.tools.schema import ToolCall

    call = ToolCall(tool_id="system_state", arguments={})
    result = rd.dispatch_tool_call(call, engine=None, control_plane=None, api_keys={"openai": "sk-unused"})
    assert result.ok is True


# --- RC2: a worked example and targeted repair feedback for small local VLMs -----------


def test_the_prompt_example_is_a_valid_graph_of_a_part_no_fixture_is() -> None:
    from dana.plugins.vision.sketch_constraints import SketchGraph

    graph = SketchGraph.model_validate(json.loads(image_analysis._GRAPH_EXAMPLE))
    assert graph.base.kind == "plate" and {f.kind for f in graph.features} == {"slot", "hole"}
    assert image_analysis._GRAPH_EXAMPLE in image_analysis._SKETCH_GRAPH_PROMPT


# RC1's qwen2.5vl failures, reconstructed: numbers in base, a prose name,
# invented targets, and "t = 10" (now a valid thickness callout).
_RC1_LIKE = {
    "base": {"kind": "flange", "name": "flange 80 x 10", "diameter": 80},
    "features": [{"id": "bolts", "kind": "hole", "pattern": "bolt_circle", "count": 6}],
    "callouts": [
        {"target": "base.thickness", "text": "t = 10"},
        {"target": "bolt holes.diameter", "text": "6x Ø8"},
        {"target": "pcd.diameter", "text": "PCD 60"},
    ],
}


def test_repair_feedback_names_the_path_the_value_and_what_is_allowed(
    _sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=[json.dumps(_RC1_LIKE), json.dumps(_RC1_LIKE)])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert result["ok"] is False and "rejected twice" in result["error"]  # still a hard gate
    repair = _FakeSequentialProvider.instances[0].calls[1]["prompt"]
    assert ('base.diameter: Extra inputs are not permitted (got 80); base holds only kind and name: move it into a '
            'callout {"target": "base.diameter", "text": "80"}') in repair
    assert 'base.name: ' in repair and 'use a short identifier such as "Plate"' in repair
    assert "allowed targets: base.diameter, base.thickness, base.bore_diameter, bolts.diameter" in repair
    assert "bolts.bolt_circle_diameter" in repair
    assert "t = 10" not in repair.split("rejected by the schema")[1]  # no longer an error
    assert "allowed targets: base.diameter" in result["error"]  # the final error is as specific as the repair


def test_a_graph_the_repair_fixes_is_accepted_and_resolved(_sandbox: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixed = {
        "base": {"kind": "flange", "name": "Flange"},
        "features": [{"id": "bolts", "kind": "hole", "pattern": "bolt_circle", "count": 6}],
        "callouts": [
            {"target": "base.diameter", "text": "Ø80"}, {"target": "base.thickness", "text": "t = 10"},
            {"target": "base.bore_diameter", "text": "Ø30"}, {"target": "bolts.diameter", "text": "6x Ø8"},
            {"target": "bolts.bolt_circle_diameter", "text": "PCD 60"},
        ],
    }
    _write_png(_sandbox, "front.png")
    _mock_sequential_provider(monkeypatch, responses=[json.dumps(_RC1_LIKE), json.dumps(fixed)])

    result = image_analysis.analyze_reference_design(["front.png"])

    assert result["ok"] is True and result["resolution"]["ok"] is True
    assert result["resolution"]["parameters"]["base.thickness"] == 10.0
