"""Headless FastAPI server — the single backend for the Tauri/React frontend.

Replaces the Gradio UI's in-process callbacks with a ``/ws/chat`` WebSocket
that streams ReAct-style tool-dispatch events to any connected client.
Each user turn runs a genuine multi-step ReAct while-loop (see
``_run_react_loop`` below): the LLM can chain several tool calls within one
turn, each one's result appended back into the running conversation so the
NEXT LLM call actually sees it (e.g. read a bounding box, then use those
numbers to place a new object) — not just one tool_call -> tool_result ->
assistant_message per turn. All dispatch logic still lives in
``dana.core.react_dispatch`` and goes through
``dana.platform.get_control_plane()`` / ``get_cad_engine()`` exactly as the
legacy UI did — only the transport changed, not the drivers.

Boot locally with ``scripts/launchers/launch_api_server.py``. In production
(e.g. a Hugging Face Space Docker deploy) the built ``frontend/dist`` bundle
is mounted at ``/`` automatically if present, so this single process serves
both the API and the static React app.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Loaded here, before any dana.* import below — the one module every entry
# point (start_dana.py, app.py, scripts/launchers/launch_api_server.py,
# run_e2e_cad.py, pytest) already imports — so DANA_HEADLESS/TRIPO_API_KEY/
# etc. are guaranteed present in os.environ for the live web app too, not
# just the standalone E2E runner (which loads its own copy of .env for the
# same reason: several checks in this module and dana.plugins.freecad.engine
# read os.environ directly, not through
# dana.core.model_provider.ensure_dotenv_loaded(), so nothing upstream of
# them was guaranteed to have loaded .env first). Same explicit-path-then-
# default-search double call ensure_dotenv_loaded() itself uses, for the same
# reason: reliable regardless of this process's current working directory at
# launch. Must precede the dana.* imports just below, not merely follow the
# stdlib ones — several of those modules read os.environ at import time.
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")
load_dotenv()

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from dana.api import artifacts_registry  # noqa: E402
from dana.api.cad import router as _cad_router  # noqa: E402
from dana.api.manufacturing import router as _manufacturing_router  # noqa: E402
from dana.api.models import router as _models_router  # noqa: E402
from dana.api.sessions import (  # noqa: E402
    derive_title,
    is_deleted,
    is_valid_session_id,
    load_session,
    new_session_id,
    save_session,
)
from dana.api.session_state import capture_session_state, restore_session_state  # noqa: E402
from dana.api.sessions import router as _sessions_router  # noqa: E402
from dana.api.system import router as _system_router  # noqa: E402
from dana.api.workspace import load_mounted_directories  # noqa: E402
from dana.api.workspace import router as _workspace_router  # noqa: E402
from dana.config import LLM_MAX_OUTPUT_TOKENS  # noqa: E402
from dana.config import MAX_REACT_ITERATIONS as _MAX_REACT_ITERATIONS  # noqa: E402
from dana import logging as conversation_logger  # noqa: E402
from dana.core import telemetry  # noqa: E402
from dana.core.model_provider import (  # noqa: E402
    estimate_message_tokens,
    local_model_name,
    ollama_num_ctx,
    resolve_cloud_tool_provider,
    tool_calling_provider,
    unload_ollama_model,
)
from dana.plugins.planning.task_board import create_plan as _tb_create_plan  # noqa: E402
from dana.plugins.planning.task_board import get_active_plan as _tb_get_active_plan  # noqa: E402
from dana.core.routing_config import cloud_allowed  # noqa: E402
from dana.core.tool_profiles import minimal_profile_active  # noqa: E402
from dana.core.react_dispatch import (  # noqa: E402
    set_live_cad_state,
    TOOL_HANDLERS,
    ToolResult,
    build_assistant_tool_call_message,
    build_system_prompt,
    build_tool_result_message,
    build_user_message,
    build_visual_inspection_result,
    compact_resolved_introspection,
    describe_tool_call,
    dispatch_tool_call,
    domains_for_tool_id,
    driver_state,
    extract_user_text,
    get_topology_dag,
    is_mutating_tool,
    is_unattended,
    is_visual_inspection_tool,
    ALWAYS_PROMPT_TOOL_IDS,
    FAIL_SAFE_TOOL_IDS,
    next_react_turn,
    plugin_registry_view,
)
from dana.core.react_dispatch import _TOOL_TOKEN_BUDGET as _TOOL_SCHEMA_TOKEN_BUDGET  # noqa: E402
from dana.core.react_dispatch import PARAMETER_EDIT_TOOL_ID  # noqa: E402
from dana.core.context_distiller import schedule_distillation  # noqa: E402
from dana.paths import CAPTURES_DIR  # noqa: E402
from dana.session_context import set_session_id  # noqa: E402
from dana.core.openai_tool_bridge import interrupt_response  # noqa: E402
from dana.platform import get_cad_engine, get_control_plane  # noqa: E402
from dana.platform.factory import IS_HF_SPACE  # noqa: E402
from dana.plugins.freecad.call_log import CadCallLog  # noqa: E402
from dana.plugins.hardware import watchdog as printer_watchdog  # noqa: E402
from dana.plugins.freecad.py_export import write_macro_script  # noqa: E402
from dana.plugins.memory.core_memory import read_core_memory  # noqa: E402
from dana.security.dry_run import is_dry_run_enabled  # noqa: E402
from dana.plugins.os.desktop_vision import _capture_primary_monitor_jpeg_b64  # noqa: E402
from dana.services.voice_service import VoiceService, VoiceState  # noqa: E402

_FRONTEND_DIST = _REPO_ROOT / "frontend" / "dist"

# Dev origins for `npm run tauri dev` / `npm run dev` (Vite default 5173,
# Tauri's dev webview origin, and the packaged app's custom scheme).
_DEV_ORIGINS = (
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "tauri://localhost",
    "http://tauri.localhost",
)

# Geometry meshes are generated to arbitrary temp paths by the CAD engine;
# this registry maps opaque tokens to those paths so /api/mesh/{token} never
# has to accept (and validate) a raw filesystem path from a client.
_MESH_REGISTRY: dict[str, Path] = {}

# Same pattern, for synthesized TTS WAV files (see _speak_reply) — opaque
# token in, /api/audio/{token}.wav out, never a raw filesystem path.
_AUDIO_REGISTRY: dict[str, Path] = {}

# Capability routing (dana.core.react_dispatch's _tool_ids_for_plugins/
# build_system_prompt) keys off the underlying capability/tool DOMAIN name
# ("freecad", matching dana/plugins/freecad/*), not the frontend's UI-facing
# plugin id ("cad", see frontend/src/plugins/registry.ts) — this map bridges
# the two so react_dispatch never has to know what the frontend calls its
# own tabs, and the frontend is free to rename/add plugin ids later without
# this module's tool-routing logic changing at all. Unrecognized ids pass
# through unchanged (a future plugin's domain name might just BE its id).
_PLUGIN_ID_TO_CAPABILITY: dict[str, str] = {
    # "freecad_essential" (dana.core.react_dispatch._FREECAD_ESSENTIAL_TOOL_IDS,
    # 7 tools) instead of the full ~24-tool "freecad" domain: sending all of
    # "freecad" as `tools=` on every turn is what previously blew a free-tier
    # Groq model's 8000 TPM ceiling (observed live: HTTP 429, "Used 6895,
    # Requested 6842"). The agent's own autonomous load_capability("freecad")
    # call already redirects to this same essential set for the identical
    # reason — this just brings the frontend's CAD-tab activation path in
    # line with it instead of leaving it as the one unmitigated route to the
    # full schema. Nothing is walled off: the agent can still self-escalate
    # to domain="freecad_full" via load_capability whenever a task genuinely
    # needs a heavier tool (patterns, assembly mates, blueprints, standard
    # parts, engineering-standard lookup, camera control).
    "cad": "freecad_essential",
    "freecad": "freecad",
    "coder": "software_engineering",
    "software_engineering": "software_engineering",
}


def _normalize_active_plugins(raw: Any) -> frozenset[str]:
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(_PLUGIN_ID_TO_CAPABILITY.get(p, p) for p in raw if isinstance(p, str) and p)


# P1 of the local-agent rescue plan: agent_loaded_capabilities used to be a
# frozenset that only ever grew for the life of a session — every
# load_capability call permanently added another domain's tools to every
# subsequent turn's schema (dana/tools/tools.json is 113KB+ across ~44
# tools), so a long session's prompt-eval time (and therefore TTFT) crept
# up turn over turn even though the actual chat history doesn't accumulate
# in `messages` (each new user turn starts a fresh system+user pair — see
# _process_user_text). This is how many session TURNS (not ReAct-loop
# iterations within one turn — see _MAX_REACT_ITERATIONS) a domain stays in
# the effective set without being touched again before it's dropped back
# out of the schema. Not a permanent loss: the agent can always call
# load_capability again if it turns out to still need it.
_CAPABILITY_DECAY_TURNS = 4


def _effective_capabilities(session: dict[str, Any]) -> frozenset[str]:
    """The set actually passed to react_dispatch's tool/prompt routing —
    the union of the frontend's UI-driven ``active_plugins`` and whatever
    the agent has autonomously unlocked via the ``load_capability`` tool
    this session AND touched recently enough to still count.

    ``session["capability_unlocked_at_turn"]`` (a domain -> the
    ``session["turn_counter"]`` value it was last unlocked/used at) replaces
    the old ``agent_loaded_capabilities`` frozenset-that-only-grows: a
    domain whose last touch is more than ``_CAPABILITY_DECAY_TURNS`` turns
    ago is excluded from the return value AND pruned from the dict here —
    so it disappears from the tool schema, not just the returned set,
    instead of silently accumulating dead entries for the rest of the
    session. Refreshed in two places: ``_tool_load_capability`` succeeding
    (re-unlocking it), and ``_execute_and_continue`` dispatching any tool
    that belongs to it (``domains_for_tool_id``) — so a domain the agent is
    actively using never expires mid-task.

    Computed in exactly one place so a plugin the frontend just deactivated
    never retroactively strips a domain the agent loaded on its own
    initiative — "update_context" (see ws_chat) only ever writes
    ``active_plugins``, never touches ``capability_unlocked_at_turn``.
    """
    active_plugins = session.get("active_plugins") or frozenset()
    unlocked_at: dict[str, int] = session.setdefault("capability_unlocked_at_turn", {})
    turn = session.get("turn_counter", 0)
    fresh = {
        domain: last_turn
        for domain, last_turn in unlocked_at.items()
        if turn - last_turn <= _CAPABILITY_DECAY_TURNS
    }
    if len(fresh) != len(unlocked_at):
        session["capability_unlocked_at_turn"] = fresh
    return active_plugins | frozenset(fresh)


def _touch_capability_domains(session: dict[str, Any], domains: frozenset[str]) -> None:
    """Stamps ``domains`` as freshly used at the session's current turn —
    shared by a successful ``load_capability`` call and any tool dispatch
    belonging to an already-unlocked domain (see ``_execute_and_continue``),
    so either one resets that domain's decay clock.
    """
    if not domains:
        return
    turn = session.get("turn_counter", 0)
    unlocked_at: dict[str, int] = session.setdefault("capability_unlocked_at_turn", {})
    for domain in domains:
        unlocked_at[domain] = turn

# Every open /ws/chat connection's per-session context (currently just
# `active_selection`), keyed by the websocket itself — lets the headless
# VoiceService (running on its own thread, with no browser tab of its own)
# feed a finalized transcript through the same dispatch path each connected
# client's typed chat messages go through.
_active_sessions: dict[WebSocket, dict[str, Any]] = {}
_voice_service: VoiceService | None = None
_event_loop: asyncio.AbstractEventLoop | None = None
# Started in _lifespan only when DANA_PRINTER_IP names a LAN printer.
_printer_watchdog: printer_watchdog.PrinterWatchdog | None = None


def _flush_local_ollama_model() -> None:
    """Idle-Flush: fire-and-forget request to reclaim the local model's
    RAM/VRAM (dana.core.model_provider.unload_ollama_model) instead of
    waiting out Ollama's own 5-minute keep_alive.

    Deliberately NOT called from _finish_turn or any ReAct-loop terminal
    branch (final answer, error, max-iterations, HITL cancel, abort) —
    EVERY user turn ends at exactly one of those, so hooking there would
    unload the model after every single reply, not just when the app goes
    idle. This app's normal usage is many turns close together in the same
    session (a multi-step CAD build is the common case, not the
    exception); forcing a full model reload — tens of seconds for a 14B
    model — before the very next message would regress ordinary
    back-and-forth conversation for savings Ollama's own keep_alive
    already provides for free over that same short gap. The two call
    sites below (this websocket connection was the LAST one open, and
    process shutdown) are the actual "sitting idle after finishing its
    work" signal: no further turn is coming until a new connection
    arrives, which is exactly when reload latency is an acceptable,
    one-time cost instead of a tax on every message.

    Runs in a background thread, not ``asyncio.create_task`` — this is
    called from ``ws_chat``'s own ``finally`` (after the connection is
    already gone) and from ``_lifespan``'s shutdown ``finally`` (where the
    event loop may itself be tearing down), neither of which should have
    to wait on, or risk being kept alive by, a pending network call.
    """
    try:
        threading.Thread(target=unload_ollama_model, args=(local_model_name(),), daemon=True).start()
    except Exception:  # noqa: BLE001 — best-effort cleanup, never worth failing shutdown/teardown over
        pass


# Session-Specific Terminal History: caps one session's persisted log the
# same way the frontend's own live buffer already is (useChatSocket.ts's
# MAX_LOG_LINES) — mirrored server-side too so an on-disk session file
# can't grow unbounded over a very long-lived conversation.
_TERMINAL_LOG_MAX_ENTRIES = 500


def _log_terminal_event(session: dict[str, Any], event: dict[str, Any]) -> None:
    """Mirrors one ServerEvent (already sent over the websocket) onto this
    session's own persisted terminal log (dana.api.sessions' "terminal_log"
    field), so re-opening this session later — a fresh connection, or a
    fresh server process — can re-populate the frontend's Terminal History
    panel instead of showing it empty until new activity happens. Called
    from the same handful of choke points every one of these event TYPES
    already funnels through (_send_tool_dispatch_start/_end, _finish_turn,
    _process_user_text), so this never has to track every websocket.send_json
    call site in this module individually.
    """
    log: list[dict[str, Any]] = session.setdefault("terminal_log", [])
    log.append(event)
    if len(log) > _TERMINAL_LOG_MAX_ENTRIES:
        del log[: len(log) - _TERMINAL_LOG_MAX_ENTRIES]


async def _broadcast(message: dict[str, Any]) -> None:
    dead: list[WebSocket] = []
    for ws in list(_active_sessions):
        try:
            await ws.send_json(message)
        except Exception:  # noqa: BLE001 — connection already gone; reap it below
            dead.append(ws)
    for ws in dead:
        _active_sessions.pop(ws, None)


class _BroadcastStream:
    """Terminal History plumbing: tees every line written to ``stream``
    (stdout or stderr — every ``print()``/traceback in this process, from
    any thread) out to every connected ``/ws/chat`` client as a
    ``server_log`` event, so the frontend's floating Terminal History panel
    shows live backend output without a separate log-tailing mechanism.
    The original stream is always written first — this never replaces real
    console output, only mirrors it.

    Buffers partial lines (``write`` can be called with partial/multi-line
    chunks) and only emits complete lines. Broadcasting itself hops onto the
    asyncio event loop via ``run_coroutine_threadsafe`` since this can be
    called from a worker thread (e.g. VoiceService, a tool's background
    thread) with no running loop of its own.
    """

    def __init__(self, original: Any, stream_name: str) -> None:
        self._original = original
        self._stream_name = stream_name
        self._buffer = ""

    def write(self, s: str) -> int:
        self._original.write(s)
        self._buffer += s
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self._emit(line)
        return len(s)

    def flush(self) -> None:
        self._original.flush()

    def isatty(self) -> bool:
        return False

    def _emit(self, line: str) -> None:
        loop = _event_loop
        if loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(
                _broadcast({"type": "server_log", "stream": self._stream_name, "line": line}), loop
            )
        except RuntimeError:  # noqa: BLE001 — event loop already closed at shutdown
            pass


def _on_voice_state(state: VoiceState, transcript: str) -> None:
    """Runs on VoiceService's worker thread — hop back onto the event loop.

    VoiceService hands off a finalized transcript on the "processing"
    transition (state stays "processing" but now carries the transcript —
    see VoiceService's class docstring), not "speaking": "speaking" is
    reserved for dana.api.server's own TTS-playback state (_speak_reply),
    driven by the assistant's reply, not the user's STT input. Conflating
    the two used to mean the orb flashed "speaking" for the user's own
    transcript instead of the assistant's actual voice reply.
    """
    loop = _event_loop
    if loop is None:
        return

    async def _emit() -> None:
        await _broadcast({"type": "voice_state", "state": state, "transcript": transcript})
        if state == "processing" and transcript:
            for ws, session in list(_active_sessions.items()):
                await _start_user_turn(ws, session, transcript)

    asyncio.run_coroutine_threadsafe(_emit(), loop)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global _voice_service, _event_loop, _printer_watchdog
    # Conversation Logger: dana.logging.log_conversation()/reset_conversation_log()
    # predate this headless FastAPI backend (they're from the retired
    # CustomTkinter run.py UI) and were never wired into it during the
    # migration — logs/dana_conversation.log wrote its session header once,
    # here, but then recorded zero turns forever after, since nothing ever
    # called log_conversation() again. This starts a fresh conversation log
    # for THIS process (truncated per its own docstring), and
    # _process_user_text/_finish_turn/_run_react_loop below now actually
    # append to it.
    conversation_logger.enable_runtime_file_logging()
    _event_loop = asyncio.get_running_loop()
    _voice_service = VoiceService(on_state=_on_voice_state)
    _voice_service.start()
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = _BroadcastStream(original_stdout, "stdout")  # type: ignore[assignment]
    sys.stderr = _BroadcastStream(original_stderr, "stderr")  # type: ignore[assignment]
    sweep_task = asyncio.create_task(_sweep_stale_suspensions())
    # Hardware safety watchdog (dana.plugins.hardware.watchdog): a plain
    # thread polling the printer, independent of any chat session. Never on
    # the public Space, where a "LAN" address is the host's own network.
    if not IS_HF_SPACE:
        _printer_watchdog = printer_watchdog.start_from_env()
    try:
        yield
    finally:
        sweep_task.cancel()
        if _printer_watchdog is not None:
            _printer_watchdog.stop()
            _printer_watchdog = None
        sys.stdout, sys.stderr = original_stdout, original_stderr
        if _voice_service is not None:
            _voice_service.stop()
        # Idle Flush (graceful exit) — see _flush_local_ollama_model's own
        # docstring for why this, and the last-session-disconnect case in
        # ws_chat below, are the two points this is actually safe to fire
        # from.
        _flush_local_ollama_model()


_log = logging.getLogger(__name__)

app = FastAPI(title="Dana API", lifespan=_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_DEV_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(_workspace_router)
app.include_router(_sessions_router)
app.include_router(_system_router)
app.include_router(_cad_router)
app.include_router(_manufacturing_router)
app.include_router(_models_router)


class _DeltaStreamer:
    """Live token streaming for one parse step: receives content chunks on
    the LLM worker thread (``on_delta``) and forwards them to the client as
    ``assistant_delta`` events, batched (every ~50 ms or 64 chars) so a fast
    model doesn't send one WebSocket frame per token. ``reset()`` (provider
    fallback, self-correction retry, content turned into a tool call, abort)
    discards what was streamed with one ``assistant_delta_reset``. The final
    ``assistant_message`` stays authoritative: the client replaces the stream
    buffer with it, since the server may still rewrite the reply."""

    _FLUSH_INTERVAL_S = 0.05
    _FLUSH_CHARS = 64

    def __init__(self, websocket: WebSocket, node_id: str) -> None:
        self._websocket = websocket
        self._node_id = node_id
        self._loop = asyncio.get_running_loop()
        self._lock = threading.Lock()
        self._buffer: list[str] = []
        self._buffered_chars = 0
        self._last_flush = time.monotonic()
        self._streamed = False
        self._closed = False
        self._aborted = False
        self._response: Any = None
        # Sends scheduled on the loop and not yet awaited (see drain()).
        self._pending: list[Any] = []

    def should_abort(self) -> bool:
        """Polled by the bridge between stream lines (openai_tool_bridge)."""
        return self._aborted

    def bind_response(self, resp: Any) -> None:
        self._response = resp
        if self._aborted:
            interrupt_response(resp)

    def abort(self) -> None:
        """abort_turn: stop the generation itself, not just the display. The
        bridge sees should_abort() at its next line; interrupting the
        response also wakes a read blocked waiting for that line, so the
        worker thread (and a local model's llm_lock) is freed right away."""
        self._aborted = True
        self.close(discard=True)
        if self._response is not None:
            interrupt_response(self._response)

    def __call__(self, text: str) -> None:
        with self._lock:
            if self._closed or not text:
                return
            self._buffer.append(text)
            self._buffered_chars += len(text)
            if (
                self._buffered_chars < self._FLUSH_CHARS
                and time.monotonic() - self._last_flush < self._FLUSH_INTERVAL_S
            ):
                return
            chunk = self._take_buffer()
        self._send({"type": "assistant_delta", "node_id": self._node_id, "text": chunk})

    def reset(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._take_buffer()
            streamed, self._streamed = self._streamed, False
        if streamed:
            self._send({"type": "assistant_delta_reset", "node_id": self._node_id})

    def close(self, *, discard: bool) -> None:
        """Ends the stream. ``discard`` resets what was shown (the step did
        not end in a reply); otherwise any buffered tail is flushed."""
        if discard:
            self.reset()
        else:
            with self._lock:
                chunk = self._take_buffer() if not self._closed else ""
            if chunk:
                self._send({"type": "assistant_delta", "node_id": self._node_id, "text": chunk})
        with self._lock:
            self._closed = True

    def _take_buffer(self) -> str:
        chunk = "".join(self._buffer)
        self._buffer.clear()
        self._buffered_chars = 0
        self._last_flush = time.monotonic()
        if chunk:
            self._streamed = True
        return chunk

    def _send(self, event: dict[str, Any]) -> None:
        # Thread-safe from the LLM worker thread and from the event loop alike.
        future = asyncio.run_coroutine_threadsafe(self._websocket.send_json(event), self._loop)
        with self._lock:
            self._pending = [f for f in self._pending if not f.done()]
            self._pending.append(future)

    async def drain(self) -> None:
        """Waits until every delta/reset sent so far is on the socket. v1.1:
        close() only SCHEDULES the buffered tail, and the turn loop then sent
        the final assistant_message straight away, so the tail could arrive
        after it and the client opened a stray bubble holding the reply's
        last few characters (seen in the hard-object UI recording)."""
        with self._lock:
            pending, self._pending = self._pending, []
        for future in pending:
            try:
                await asyncio.wrap_future(future)
            except Exception:  # noqa: BLE001 - a closed socket; the turn handles that itself
                pass


# Tool id -> result payload keys naming a deliverable file it wrote.
_DELIVERABLE_PATH_KEYS: dict[str, tuple[str, ...]] = {
    "generate_2d_blueprint": ("path", "svg_path", "dxf_path"),
    "generate_assembly_bom": ("path",),
}


def _macro_provenance(session: dict[str, Any], call_log: CadCallLog) -> dict[str, Any]:
    """The header an exported macro carries: where it came from, its
    editable parameters, and how it was built (LLM calls vs. zero-token
    rebuilds)."""
    from datetime import datetime, timezone

    from dana.plugins.freecad.rebuild import parameter_table

    tracking = _cost_tracking(session)
    return {
        "title": session.get("session_title") or "Untitled session",
        "session_id": session["session_id"],
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "parameters": parameter_table(call_log.records, _REBUILD_GEOMETRY_TOOLS)["params"],
        "llm_calls": tracking["llm_calls"],
        "zero_token_rebuilds": tracking["zero_token_rebuilds"],
        "total_usd": tracking["total_usd"],
        "tokens": tracking["prompt_tokens"] + tracking["completion_tokens"],
    }


_NOTHING_TO_EXPORT = "Nothing to export yet — no FreeCAD tool calls have run this session."


def _export_session_macro(session: dict[str, Any], filename: str = "dana_session_macro") -> str | None:
    """Writes this session's replayable FreeCAD macro (with its provenance
    header) and registers it as a session artifact; returns its path, or
    None when no CAD call has run yet. Shared by the WebSocket
    ``export_python_script`` message and app.py's Gradio endpoint."""
    call_log = session.get("call_log")
    if not call_log:
        return None
    path = write_macro_script(
        call_log,
        filename=filename,
        session_id=session["session_id"],
        provenance=_macro_provenance(session, call_log),
    )
    artifacts_registry.register_artifact(path, format="py", source="exported", session_id=session["session_id"])
    return path


def _artifact_download_url(session_id: str, filename: str) -> str:
    """dana.api.cad's session-scoped download route for ``filename``."""
    return f"/api/cad/artifacts/{quote(filename)}/download?session_id={quote(session_id)}"


def _register_mesh(path: str) -> str:
    token = uuid.uuid4().hex
    _MESH_REGISTRY[token] = Path(path)
    return token


def _register_audio(path: str) -> str:
    token = uuid.uuid4().hex
    _AUDIO_REGISTRY[token] = Path(path)
    return token


@app.get("/api/health")
def health() -> dict[str, Any]:
    # "provider" reuses the exact same source of truth _call_llm_once
    # resolves its own ReAct-loop provider from (dana.core.model_provider.
    # tool_calling_provider) — this is a status read, never a second
    # decision, so the frontend's model-indicator badge can never disagree
    # with what a real turn is actually about to do. "local_model" is only
    # meaningful when provider=="ollama" — surfaced regardless so the
    # frontend's Slow Generation Warning banner can name the actual model
    # in flight without a second round-trip to /api/system/env.
    return {"ok": True, "provider": tool_calling_provider(), "local_model": local_model_name(), **driver_state()}


@app.get("/api/plugins")
def plugins() -> dict[str, Any]:
    return {"ok": True, **plugin_registry_view()}


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    """Read-only view of dana.config's runtime constants, for the
    frontend's Config viewer (App.tsx's "⚙️ Config" button). Deliberately
    narrow: only the two documented, non-secret tuning knobs dana.config
    exposes today — never API keys, Sentry DSNs, or anything else read
    from os.environ/session["api_keys"] directly.
    """
    return {
        "ok": True,
        "max_react_iterations": _MAX_REACT_ITERATIONS,
        "llm_max_output_tokens": LLM_MAX_OUTPUT_TOKENS,
    }


CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/api/vision", StaticFiles(directory=str(CAPTURES_DIR)), name="vision")


def _resolve_registered_mesh(token: str) -> Path:
    """Shared existence/non-empty check for every ``/api/mesh/{token}.*``
    route below — a missing token, a path no longer on disk, OR a 0-byte
    file (a registration that raced ahead of a still-in-progress write —
    should no longer be reachable now that export_mesh_stl's own atomic
    ``Path.replace()`` only registers a path once the file is complete, but
    cheap enough to guard here too) all raise the SAME plain 404. This
    matters specifically because a 500 here would otherwise hand the
    frontend's GLTFLoader/fetch a JSON error BODY at a URL it expects raw
    binary content from — parsing that as a binary GLB is exactly the kind
    of nonsense-length crash a loader throws on malformed input, not a
    diagnosable "mesh not found." A clean 404 lets Viewer3D's own
    MeshErrorBoundary handle it as an ordinary failed fetch instead.
    """
    path = _MESH_REGISTRY.get(token)
    if path is None or not path.is_file() or path.stat().st_size == 0:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail="mesh not found")
    return path


@app.get("/api/mesh/{token}.stl")
def get_mesh(token: str) -> FileResponse:
    path = _resolve_registered_mesh(token)
    return FileResponse(path, media_type="model/stl", filename=f"{token}.stl")


@app.get("/api/mesh/{token}.glb")
def get_mesh_glb(token: str) -> FileResponse:
    """Same opaque-token registry/route shape as ``get_mesh`` above, for a
    ``generate_3d_from_image`` result that came back as a ``.glb`` rather
    than a ``.stl`` — see that route's own reasoning for why the extension
    is baked into the path rather than a single ``{ext}`` route param."""
    path = _resolve_registered_mesh(token)
    return FileResponse(path, media_type="model/gltf-binary", filename=f"{token}.glb")


@app.get("/api/mesh/{token}.obj")
def get_mesh_obj(token: str) -> FileResponse:
    """Same as ``get_mesh_glb`` above, for a ``generate_3d_from_image``
    result that came back as a ``.obj`` instead."""
    path = _resolve_registered_mesh(token)
    return FileResponse(path, media_type="model/obj", filename=f"{token}.obj")


@app.get("/api/mesh/{token}.urdf")
def get_urdf(token: str) -> FileResponse:
    """Same opaque-token registry/route shape as ``get_mesh`` above, one
    extension over — reused so ``tool_result.mesh_url`` stays the single
    field Viewer3D watches regardless of whether a turn produced a plain
    mesh or a full URDF assembly; the frontend picks the loader by the
    URL's own file extension (see Viewer3D.tsx).
    """
    path = _MESH_REGISTRY.get(token)
    if path is None or not path.is_file():
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail="urdf not found")
    return FileResponse(path, media_type="application/xml", filename=f"{token}.urdf")


@app.get("/api/audio/{token}.wav")
def get_audio(token: str) -> FileResponse:
    path = _AUDIO_REGISTRY.get(token)
    if path is None or not path.is_file():
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail="audio not found")
    return FileResponse(path, media_type="audio/wav", filename=f"{token}.wav")


# Tools whose successful result is a solid FreeCAD/mock CAD document that
# should be tessellated and pushed to the 3D viewer as an STL mesh — kept
# as one constant since dag-node coloring and mesh export both key off it.
_CAD_CREATE_TOOLS = frozenset(
    {
        "create_freecad_box",
        "create_freecad_cylinder",
        "create_freecad_extrusion",
        "create_freecad_pyramid",
        "create_freecad_star_prism",
        "create_freecad_polygon",
        "create_freecad_helix",  # a coil sweep is a real, viewport-visible solid like
        # every other create_* primitive above — omitted here was a bug, not a deliberate
        # exclusion (unlike the read-only tools in the comment below): a session that
        # only ever calls create_freecad_helix (e.g. building several coils before any
        # boolean step) never pushed a mesh_url at all until this was added.
        "perform_freecad_boolean",
        "perform_freecad_edge_operation",
        "modify_freecad_parameter",
        "create_freecad_pipe",
        "align_freecad_objects",
        "create_assembly_mate",
        "create_freecad_sketch_extrude",
        "create_freecad_pad",  # PartDesign::Pad — a real, viewport-visible solid extruded
        # from a create_freecad_sketch profile, same "push a mesh the instant it exists"
        # treatment as every other create_* primitive above.
        "create_freecad_pocket",  # PartDesign::Pocket — cuts into the active Body's
        # existing solid; also produces/updates a real viewport-visible solid, so it
        # needs the same mesh_url push as create_freecad_pad above.
        "create_freecad_polar_pattern",  # PartDesign::PolarPattern — arrays an existing
        # Pad/Pocket into a new, real, viewport-visible solid; same mesh_url push as
        # every other create_*/perform_freecad_* primitive above.
        "create_freecad_linear_pattern",  # PartDesign::LinearPattern — same reasoning
        # as create_freecad_polar_pattern above, just along a straight axis instead of
        # around one.
        "create_freecad_sweep",  # PartDesign::AdditivePipe — a real, viewport-visible
        # solid swept from two existing sketches; same mesh_url push as every other
        # create_*/perform_freecad_* primitive above.
        "create_freecad_loft",  # PartDesign::AdditiveLoft — same reasoning as
        # create_freecad_sweep above, blended through 2+ cross-section sketches instead
        # of swept along a path.
        "create_freecad_assembly",  # App::Part — an empty container right after
        # creation, but still worth an immediate mesh_url push (an empty/zero-triangle
        # preview) so the DAG Monitor/viewport reflect its existence right away; once
        # add_parts_to_assembly populates it, the NEXT geometry-producing call on one of
        # its own parts re-pushes the combined tree. add_parts_to_assembly/
        # position_assembly_part are deliberately absent here — see this module's
        # own _RESTRICTED_GEOMETRY_TOOLS-adjacent reasoning in react_dispatch.py for why
        # they're excluded from geometry-creation bookkeeping generally.
        "create_freecad_feature_on_face",
        "batch_pattern_array",
        "insert_standard_part",
        "import_and_solidify_mesh",
        # create_freecad_sketch (Phase 1) is intentionally absent: a bare
        # Sketcher::SketchObject is a 2D wire/profile, not a solid — there's
        # nothing meaningful for export_mesh_stl to tessellate until it's
        # actually padded/pocketed into one of the two entries above.
        # get_freecad_bounding_box, inspect_spatial_properties,
        # analyze_bounding_box_collisions, export_freecad_model, and
        # take_canvas_screenshot are intentionally absent: those reads have
        # no new/changed geometry, and an export's own output (.stl/.step,
        # possibly multi-object) isn't a single FreeCAD document
        # export_mesh_stl can re-tessellate for the viewer the way every
        # other tool here produces.
    }
)


# Every tool that changes a session's geometry, for the parametric rebuild
# (dana.plugins.freecad.rebuild): one of these in the call log with no IR
# replay makes the model non-rebuildable rather than silently dropped.
_REBUILD_GEOMETRY_TOOLS = _CAD_CREATE_TOOLS | frozenset(
    {
        "delete_freecad_object",  # replayed (IR "delete_objects"), never skipped
        "execute_freecad_script",
        "modify_existing_freecad_document",
        "modify_placement",
        "add_parts_to_assembly",
        "position_assembly_part",
        "anchor_assembly_root",
        "apply_assembly_constraint",
        "define_kinematic_joint",
        "generate_3d_from_image",
    }
)

# A successful call to one of these is progress on a CAD request this turn
# (RC3 raw-text-plan nudge): geometry, a parameter edit, a sketch build, an export.
_CAD_PROGRESS_TOOLS = _REBUILD_GEOMETRY_TOOLS | frozenset(
    {PARAMETER_EDIT_TOOL_ID, "build_part_from_sketch", "export_freecad_model"}
)


def _parameters_event(session: dict[str, Any]) -> dict[str, Any]:
    from dana.plugins.freecad.rebuild import parameter_table

    call_log = session.get("call_log")
    table = parameter_table(call_log.records if call_log else [], _REBUILD_GEOMETRY_TOOLS)
    return {"type": "parameters", **table}


def _is_mock_engine(engine: Any) -> bool:
    from dana.platform.mock import MockFreeCADEngine

    return isinstance(engine, MockFreeCADEngine)


async def _perform_rebuild(
    session: dict[str, Any], overrides: dict[str, Any], *, zero_token: bool
) -> tuple[dict[str, Any], str | None]:
    """Rebuilds this session's model with ``overrides`` (parameter ids ->
    values) and refreshes its mesh/STEP artifacts: ``(result, mesh_url)``.
    Shared by the Parameters tab (``zero_token``: counted as a rebuild that
    cost no LLM call) and the agent's update_cad_parameters tool."""
    from dana.plugins.freecad import engine as freecad_engine
    from dana.plugins.freecad.rebuild import rebuild, rebuild_mock

    engine = get_cad_engine()
    call_log = session["call_log"]
    set_session_id(session["session_id"])
    if _is_mock_engine(engine):
        # Headless driver (HF Space, CI): replay the call log through it.
        result = await asyncio.to_thread(
            rebuild_mock,
            call_log,
            overrides,
            session_id=session["session_id"],
            engine=engine,
            handlers=TOOL_HANDLERS,
            geometry_tool_ids=_REBUILD_GEOMETRY_TOOLS,
        )
    else:
        result = await asyncio.to_thread(
            rebuild,
            call_log,
            overrides,
            session_path=freecad_engine._session_document_path(),
            geometry_tool_ids=_REBUILD_GEOMETRY_TOOLS,
            run_script=freecad_engine._run_freecad_script,
            ok_marker=freecad_engine._OK_MARKER,
            backup=freecad_engine._backup_session_document,
            timeout=freecad_engine._HEAVY_ANALYSIS_TIMEOUT_S,
        )
    mesh_url: str | None = None
    if result.get("ok"):
        name = result.get("name")
        try:
            mesh = await asyncio.to_thread(engine.export_mesh_stl, result["path"], name=name, target_object=name)
        except Exception as exc:  # noqa: BLE001 — the model is rebuilt; a preview failure must not hide that
            mesh = {"ok": False, "error": str(exc)}
        if mesh.get("ok"):
            mesh_ext = Path(mesh["path"]).suffix.lstrip(".").lower() or "glb"
            mesh_url = f"/api/mesh/{_register_mesh(mesh['path'])}.{mesh_ext}"
            artifacts_registry.register_artifact(
                mesh["path"], format=mesh_ext, source="generated", session_id=session["session_id"]
            )
        try:
            step = await asyncio.to_thread(engine.export_model, [result["path"]], "step", name or "model", target_objects=[name])
        except Exception:  # noqa: BLE001 — best-effort, same as the per-tool STEP sibling
            step = {"ok": False}
        if step.get("ok"):
            artifacts_registry.register_artifact(
                step["path"], format="step", source="generated", session_id=session["session_id"]
            )
            if isinstance(step.get("dfm"), dict):
                session["last_dfm"] = result["dfm"] = step["dfm"]  # Phase 18: the rebuilt part's DFM
        if zero_token:
            _cost_tracking(session)["zero_token_rebuilds"] += 1
        if session.get("session_title") is not None:
            await asyncio.to_thread(_save_session_record, session)  # the call log changed
    return result, mesh_url


async def _run_rebuild(websocket: WebSocket, session: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Zero-token parametric rebuild (no LLM call). Queued like a turn
    (_spawn_turn), so it never races a running ReAct turn's FreeCAD calls."""
    if session.get("call_log") is None:
        await websocket.send_json({"type": "rebuild_result", "ok": False, "error": "Nothing to rebuild yet."})
        return
    started = time.perf_counter()
    result, mesh_url = await _perform_rebuild(session, overrides, zero_token=True)
    event = {
        "type": "rebuild_result",
        "ok": bool(result.get("ok")),
        "error": result.get("error"),
        "applied": result.get("applied", {}),
        "mesh_url": mesh_url,
        "duration_ms": int((time.perf_counter() - started) * 1000),
        "zero_token_rebuilds": _cost_tracking(session)["zero_token_rebuilds"],
        "dfm": result.get("dfm"),
    }
    await websocket.send_json(event)
    _log_terminal_event(session, event)
    await websocket.send_json(_parameters_event(session))


# --- Hybrid parametric API (Phase 18): the parameter table and DFM report
# of a live session, and zero-LLM edits through the same rebuild the
# Parameters tab and update_cad_parameters use. --------------------------------


def _live_session(session_id: str) -> tuple[WebSocket | None, dict[str, Any] | None]:
    for websocket, session in list(_active_sessions.items()):
        if session.get("session_id") == session_id:
            return websocket, session
    return None, None


def _parametric_state(session: dict[str, Any]) -> dict[str, Any]:
    table = _parameters_event(session)
    table.pop("type", None)
    tracking = _cost_tracking(session)
    return {
        "session_id": session["session_id"],
        "parameters": table,
        "dfm": session.get("last_dfm"),
        "llm_calls": tracking["llm_calls"],
        "zero_token_rebuilds": tracking["zero_token_rebuilds"],
    }


@app.get("/api/parametric/{session_id}")
async def get_parametric(session_id: str) -> dict[str, Any]:
    """The live session's editable parameters (grouped per call, with
    baselines) and its latest DFM report."""
    _websocket, session = _live_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="no live session with that id")
    return _parametric_state(session)


@app.post("/api/parametric/{session_id}/rebuild")
async def post_parametric_rebuild(session_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Apply parameter edits with zero LLM calls: update the call log's
    values, rebuild in FreeCAD (or the mock), export, run the DFM gate, and
    return the new preview, DFM report and parameter state. Queued behind
    the session's running turn, like the WebSocket rebuild."""
    websocket, session = _live_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="no live session with that id")
    raw = body.get("overrides") if isinstance(body, dict) else None
    if not isinstance(raw, dict) or not raw:
        raise HTTPException(status_code=400, detail='send {"overrides": {"<id or label>": <number>}}')
    if session.get("call_log") is None:
        raise HTTPException(status_code=409, detail="Nothing to rebuild yet.")
    overrides, error = _resolve_parameter_overrides(session, {"overrides": raw})
    if error:
        raise HTTPException(status_code=400, detail=error)
    previous = session.get("turn_task")

    async def _run() -> tuple[dict[str, Any], str | None, int]:
        if previous is not None and not previous.done():
            await asyncio.wait({previous})
        started = time.perf_counter()
        result, mesh_url = await _perform_rebuild(session, overrides, zero_token=True)
        return result, mesh_url, int((time.perf_counter() - started) * 1000)

    task = asyncio.create_task(_run())
    session["turn_task"] = task  # a chat turn sent meanwhile queues behind this rebuild
    result, mesh_url, duration_ms = await task
    state = _parametric_state(session)
    if websocket is not None:  # keep the open UI in step with an API edit
        event = {"type": "rebuild_result", "ok": bool(result.get("ok")), "error": result.get("error"),
                 "applied": result.get("applied", {}), "mesh_url": mesh_url, "duration_ms": duration_ms,
                 "zero_token_rebuilds": state["zero_token_rebuilds"], "dfm": result.get("dfm")}
        try:
            await websocket.send_json(event)
            await websocket.send_json(_parameters_event(session))
            _log_terminal_event(session, event)
        except Exception:  # noqa: BLE001 — the socket may have closed; the edit itself succeeded
            pass
    return {"ok": bool(result.get("ok")), "error": result.get("error"), "applied": result.get("applied", {}),
            "mesh_url": mesh_url, "duration_ms": duration_ms, **state}


def _parameter_value(raw: Any) -> Any:
    """A number from "6", "6 mm" or 6; anything else is passed on for the
    rebuild to reject."""
    if isinstance(raw, str):
        text = raw.strip().lower()
        for unit in ("mm", "deg", "°"):
            text = text.removesuffix(unit).strip()
        try:
            return float(text)
        except ValueError:
            return raw
    return raw


def _resolve_parameter_overrides(session: dict[str, Any], arguments: Any) -> tuple[dict[str, float], str | None]:
    """``update_cad_parameters``' overrides keyed by parameter id
    ("0.length"), with labels ("Plate.length", any case) translated to ids
    and "6 mm" read as 6. Also takes the modify_freecad_parameter shape a
    live free-tier model sent ({"object_name", "parameter_name",
    "new_value"}). ``(overrides, error)``; every error shows the expected
    shape and what can be changed."""
    from dana.plugins.freecad.rebuild import parameter_table

    call_log = session.get("call_log")
    params = parameter_table(call_log.records if call_log else [], _REBUILD_GEOMETRY_TOOLS)["params"]
    if not params:
        return {}, "This session has no editable parameters yet; build the model first."
    known = ", ".join(f"{p['label']} [{p['id']}]" for p in params)
    arguments = arguments if isinstance(arguments, dict) else {}
    raw = arguments.get("overrides")
    target = arguments.get("object_name") or arguments.get("target_object")
    if raw is None and target and arguments.get("parameter_name") and "new_value" in arguments:
        raw = {f"{target}.{arguments['parameter_name']}": arguments["new_value"]}
    if not isinstance(raw, dict) or not raw:
        return {}, (
            'Call it as update_cad_parameters(overrides={"<id or label>": <number>}), '
            f'e.g. {{"{params[0]["id"]}": {params[0]["value"]:g}}}. Editable: {known}'
        )
    by_label = {str(p["label"]).lower(): p["id"] for p in params}
    ids = {p["id"] for p in params}
    resolved: dict[str, float] = {}
    for key, value in raw.items():
        param_id = key if key in ids else by_label.get(str(key).strip().lower())
        targets = [param_id] if param_id is not None else _grouped_ids(str(key), ids)
        if not targets:
            hint = _positions_edit_hint(str(key), value, params)
            return {}, hint or f"unknown parameter {key!r}; editable: {known}"
        for target in targets:
            resolved[target] = _parameter_value(value)
    return resolved, None


def _positions_edit_hint(key: str, value: Any, params: list[dict[str, Any]]) -> str | None:
    """The refusal for an edit of ``positions`` itself, or None for any
    other key. The live 14b run sent ``{"2.positions": [...]}`` in turn 2,
    got the whole editable list back and cut new holes instead; like the
    countersink refusal it self-corrected on, this one names the exact
    parameters, their current values and a call to copy. When the new
    positions are given, their spacing is worked out from them."""
    call, _, field = key.strip().rpartition(".")
    if (field or call).strip().lower() != "positions":
        return None
    spacing = [p for p in params if str(p["id"]).rpartition(".")[2] in ("spacing_u", "spacing_v")]
    if call.strip() and any(str(p["id"]).startswith(f"{call.strip()}.") for p in spacing):
        spacing = [p for p in spacing if str(p["id"]).startswith(f"{call.strip()}.")]
    if not spacing:
        return None
    current = ", ".join(f"{p['label']} [{p['id']}] = {p['value']:g} {p.get('unit') or 'mm'}".rstrip() for p in spacing)
    proposed: dict[str, float] = {}
    if isinstance(value, list) and len(value) >= 2:
        try:
            points = [(float(pt[0]), float(pt[1])) for pt in value]
        except (TypeError, ValueError, IndexError):
            points = []
        for axis, name in enumerate(("spacing_u", "spacing_v")):
            span = max(pt[axis] for pt in points) - min(pt[axis] for pt in points) if points else 0.0
            ids = [p["id"] for p in spacing if str(p["id"]).endswith(f".{name}")]
            if span > 0 and ids:
                proposed[ids[0]] = round(span, 3)
    example = proposed or {p["id"]: p["value"] for p in spacing}
    shown = ", ".join(f'"{k}": {v:g}' for k, v in example.items())
    return (
        "positions can't be edited directly: the hole centres are a pattern, edited through its spacing "
        f"(centre-to-centre distance in mm, the pattern stays centred). Current: {current}. "
        f"Call update_cad_parameters(overrides={{{shown}}})"
        + (" (worked out from the positions you sent)." if proposed else " with the new spacing.")
    )


def _grouped_ids(key: str, ids: set[str]) -> list[str]:
    """``"3,5,7.height"`` (or ``"[3,5,7].height"``), a grouped state-block
    line's id, as ``["3.height", "5.height", "7.height"]``; empty unless
    every one exists."""
    calls, _, field = key.strip().rpartition(".")
    calls = calls.strip("[] ")
    if "," not in calls or not field:
        return []
    out = [f"{c.strip()}.{field.strip()}" for c in calls.split(",") if c.strip()]
    return out if out and all(i in ids for i in out) else []


async def _agent_parameter_update(websocket: WebSocket, session: dict[str, Any], call: Any) -> ToolResult:
    """The agent's update_cad_parameters call, run through the same rebuild
    as the Parameters tab, so object names, the call log, the mesh and the
    UI's parameter list all stay in step. Never recorded in the call log
    itself: the rebuild rewrites the records it changed."""
    from dana.core import react_dispatch as rd

    started = time.perf_counter()
    if session.get("call_log") is None:
        overrides, error = {}, "Nothing to update yet: no CAD model has been built in this session."
    else:
        overrides, error = _resolve_parameter_overrides(session, call.arguments)
    mesh_url: str | None = None
    if error is None:
        result, mesh_url = await _perform_rebuild(session, overrides, zero_token=False)
        error = None if result.get("ok") else str(result.get("error") or "rebuild failed")
    duration_ms = int((time.perf_counter() - started) * 1000)
    if error is not None:
        # Verbatim, not digested: an unknown-id error lists the valid ids.
        payload = {"ok": False, "error": error}
        ok, message = False, error
    else:
        payload = {
            "ok": True,
            "name": result.get("name"),
            "bounding_box": result.get("bounding_box"),
            "applied": result.get("applied", {}),
            "message": "Rebuilt with the new values; every object kept its name.",
        }
        ok, message = True, "ok"
    note = rd._advance_fsm_on_dispatch(call.tool_id, ok=ok)
    if note:
        payload["message"] = f"{payload.get('message') or message} {note}".strip()
    session["_parameter_edit_mesh_url"] = mesh_url
    await websocket.send_json(_parameters_event(session))
    return ToolResult(call.tool_id, ok, payload, message, duration_ms)


# The live-model block of every CAD turn's system prompt (_cad_state_block).
_CAD_STATE_MAX_TOKENS = 200


def _bbox_text(bbox: Any) -> str:
    """"40×30×10 from (0, 0, 0) to (40, 30, 10)" from a [xmin, ymin, zmin,
    xmax, ymax, zmax] list (the mock) or a FreeCAD-style {"xmin", ...,
    "xlen", ...} dict. Both corners, not "at <min corner>": a live model
    read "a hole's box at (16, 11, 0)" as the hole's position."""

    def num(v: float) -> str:
        return f"{float(v):g}"

    if isinstance(bbox, (list, tuple)) and len(bbox) == 6:
        lo, hi = bbox[:3], bbox[3:]
        size = [b - a for a, b in zip(lo, hi)]
    elif isinstance(bbox, dict) and all(k in bbox for k in ("xmin", "ymin", "zmin", "xlen", "ylen", "zlen")):
        lo = [bbox["xmin"], bbox["ymin"], bbox["zmin"]]
        size = [bbox["xlen"], bbox["ylen"], bbox["zlen"]]
    else:
        return ""
    hi = [a + b for a, b in zip(lo, size)]
    return f"{'×'.join(num(v) for v in size)} from ({', '.join(num(v) for v in lo)}) to ({', '.join(num(v) for v in hi)})"


def _call_title(titles: list[str]) -> str:
    """"BoltHole1..6" for BoltHole1..BoltHole6, else "Rib +2 alike"."""
    if len(titles) == 1:
        return titles[0]
    parts = [re.fullmatch(r"(.*?)(\d+)", t) for t in titles]
    if all(parts) and len({m.group(1) for m in parts}) == 1:
        nums = [int(m.group(2)) for m in parts]
        if nums == list(range(nums[0], nums[0] + len(nums))):
            return f"{parts[0].group(1)}{nums[0]}..{nums[-1]}"
        return f"{parts[0].group(1)}{{{','.join(map(str, nums))}}}"
    return f"{titles[0]} +{len(titles) - 1} alike"


def _parameter_groups(params: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """One line per call, keyed by the id prefix
    (``[3] hole_cylinder_1: radius=4 height=10 placement_x=20``), so every
    editable value fits the block. Calls that differ only in placement share
    a line: ``[3,5,7] BoltHole1..3: radius=4 height=10 at x,y=(30,0) (15,26)
    (-15,26)``, and ``"3,5,7.height"`` edits all of them. A live flange's
    six bolt holes used to take six lines; the last four were cut and an
    edit to "every hole" missed them. The shown names are the id's field
    names, so "<call>.<field>" is always a valid id. A zero placement is
    left out; the header says boxes and cylinders take it. Each entry is
    ``(line, short)``: ``short`` says "at 6 spots" instead of listing them,
    for a block that would not fit otherwise."""
    from dana.plugins.freecad.rebuild import PLACEMENT_FIELDS

    fields: dict[str, dict[str, str]] = {}
    titles: dict[str, str] = {}
    for p in params:
        call, _, field = str(p["id"]).partition(".")
        title, _, label_field = str(p["label"]).rpartition(".")
        titles.setdefault(call, f"{title} {label_field}" if label_field and label_field != field else title)
        unit = "" if p["unit"] in ("", "mm") else f" {p['unit']}"
        fields.setdefault(call, {})[field] = f"{float(p['value']):g}{unit}"

    # Calls whose values are identical except where they sit (a placement,
    # a face feature's u/v) share a line, in first-call order. The title is
    # part of the key: a face feature's title names its face ("Disc top
    # feature"), so features on different faces never merge.
    position_fields = (*PLACEMENT_FIELDS, "u", "v")
    groups: dict[tuple, list[str]] = {}
    for call, values in fields.items():
        shape = tuple(sorted(values))
        shared = tuple((f, v) for f, v in sorted(values.items()) if f not in position_fields)
        kind = " ".join(titles[call].split()[-2:]) if titles[call].endswith(" feature") else ""
        groups.setdefault((shape, shared, kind), []).append(call)

    lines = []
    for calls in groups.values():
        first = fields[calls[0]]
        varying = [f for f in position_fields if f in first and len({fields[c][f] for c in calls}) > 1]
        items = [
            f"{f}={v}" for f, v in first.items()
            if f not in varying and not (f in PLACEMENT_FIELDS and float(v.split()[0]) == 0.0)
        ]
        short = list(items)
        if varying:
            axes = ",".join(f.rsplit("_", 1)[-1] for f in varying)
            spots = " ".join(
                "(" + ",".join(fields[c][f] for f in varying) + ")" if len(varying) > 1 else fields[c][varying[0]]
                for c in calls
            )
            items.append(f"at {axes}={spots}")
            short.append(f"at {len(calls)} {axes} spots")
        if items:
            head = f"[{','.join(calls)}] {_call_title([titles[c] for c in calls])}: "
            lines.append((head + " ".join(items), head + " ".join(short)))
    return lines


def _cad_state_block(session: dict[str, Any]) -> str:
    """What this session's model is right now, for the system prompt: the
    standing solids with their bounding boxes, and every editable parameter
    with its CURRENT value (after any Parameters-tab rebuild between turns),
    grouped by call. A new turn starts from [system, user] only, so without
    this turn 2 can't see what turn 1 built. Kept within
    _CAD_STATE_MAX_TOKENS: the oldest solids, then the oldest parameter
    lines after the first (the base stock), give way first, summarized as
    "+N". The newest features are the likeliest to be edited next; a live
    flange edit missed the bolt holes the old newest-first trim hid."""
    from dana.core.react_dispatch import _count_tokens
    from dana.plugins.freecad.call_log import loose_solids
    from dana.plugins.freecad.rebuild import parameter_table

    call_log = session.get("call_log")
    records = call_log.records if call_log else []
    if not records:
        return ""
    # Only the solids still standing: a consumed helper (a hole's cylinder)
    # is no longer a part, and listing every one crowded parameters out.
    solids = [f"{s['name']} {_bbox_text(s['bounding_box'])}".rstrip() for s in loose_solids(records)]
    table = parameter_table(records, _REBUILD_GEOMETRY_TOOLS)
    groups = _parameter_groups(table["params"])
    if not solids and not groups:
        return ""

    def render(sols: list[str], hidden_sols: int, grps: list[str], hidden_grps: int) -> str:
        lines = ["## Current CAD model (live; trust this over earlier turns)"]
        if sols or hidden_sols:
            lines.append("Solids: " + "; ".join(([f"+{hidden_sols} older"] if hidden_sols else []) + sols))
        if table["reason"]:
            lines.append("Parameters can't be edited: some steps have no replay.")
        elif grps or hidden_grps:
            lines.append(
                f'Edit with {PARAMETER_EDIT_TOOL_ID}(overrides={{"<id>": value}}), not a new build. '
                'id = <call>.<field>, or "3,5.<field>" for a [3,5] line; '
                "boxes/cylinders take placement_x/y/z, 0 if unlisted:"
            )
            if hidden_grps and len(grps) > 1:
                # The base stock stays first; the cut lines sat right after it.
                lines.append(grps[0])
                lines.append(f"+{hidden_grps} older calls (an unknown id's error lists every parameter)")
                lines.extend(grps[1:])
            else:
                if hidden_grps:
                    lines.append(f"+{hidden_grps} older calls (an unknown id's error lists every parameter)")
                lines.extend(grps)
        return "\n".join(lines)

    full = [line for line, _ in groups]
    sols, grps = list(solids), list(full)
    text = render(sols, 0, grps, 0)
    while _count_tokens(text) > _CAD_STATE_MAX_TOKENS and (sols or grps):
        shortened = next((i for i, g in enumerate(grps) if g in full and groups[full.index(g)][1] != g), None)
        if len(sols) > 1:
            sols.pop(0)
        elif shortened is not None:
            grps[shortened] = groups[full.index(grps[shortened])][1]  # oldest spot list first
        elif len(grps) > 2:
            grps.pop(1)  # the oldest line after the base stock
        elif grps:
            grps.pop(0)
        else:
            sols.pop(0)
        text = render(sols, len(solids) - len(sols), grps, len(groups) - len(grps))
    return text


# Loose-solid guard: a turn may not end with several separate solids unless
# separate bodies were asked for. Live runs ended with uncut countersink
# cylinders sitting on a plate, a second plate padded from a sketch and stray
# helper primitives, and the final reply never mentioned them.
_MULTI_BODY_REQUEST = re.compile(
    r"\b(assembl\w*|separate (parts|bodies|pieces)|multi-?body|two parts|several parts|kit of parts)\b",
    re.IGNORECASE,
)
_SEPARATE_BODIES_REPLY = re.compile(
    r"\bseparate\b.{0,40}\b(solids?|bod(y|ies)|parts?|pieces?|objects?)\b", re.IGNORECASE
)
_MAX_LOOSE_SOLID_NUDGES = 2

# RC3 raw-text-plan nudge. A reply with no tool call that leaves this turn's
# CAD request untouched (a described plan, an intention, a claim of "done")
# is sent back with _PROSE_NUDGE, at most _MAX_PROSE_NUDGES times per turn;
# the unacknowledged-failure override shares that cap. RC2's local models
# ended turns on such replies, and the 7b answered a failed boolean with 19
# prose replies in a row, each re-sent with the uncapped override, until the
# 30-step limit.
_MAX_PROSE_NUDGES = 2
_CAD_DOMAINS = frozenset({"freecad", "freecad_essential", "freecad_full"})
_CAD_WORK_REQUEST = re.compile(
    r"\b(make|create|build|model|design|add|cut|drill|bore|put|change|set|move|resize|increase|decrease|"
    r"reduce|enlarge|widen|narrow|shorten|lengthen|extend|fillet|chamfer|round|countersink|re-?space|shift|"
    r"delete|remove|thicken|export)\b",
    re.IGNORECASE,
)
_PROSE_NUDGE = (
    "You replied with text, but no CAD tool call has succeeded this turn, so the part is not built or "
    "changed yet. Do not describe a plan: call the next CAD tool now. If a dimension the part needs is "
    "truly missing from the request, ask for it in one short question instead."
)


def _unfinished_cad_request(session: dict[str, Any], content: str) -> bool:
    """RC3: ``content``, a reply with no tool call, leaves this turn's CAD
    request untouched: the CAD domain is active, the user asked for CAD
    work, no CAD tool call has succeeded this turn, and the reply is neither
    a question for the user nor an admission that something failed or
    cannot be done (those end the turn as before)."""
    if session.get("turn_cad_progress"):
        return False
    if not (_effective_capabilities(session) & _CAD_DOMAINS):
        return False
    if not _CAD_WORK_REQUEST.search(str(session.get("turn_user_text") or "")):
        return False
    text = (content or "").strip()
    return bool(text) and not text.endswith("?") and not _acknowledges_failure(text)


def _loose_solids_report(session: dict[str, Any]) -> list[dict[str, Any]]:
    """The session's standing solids when there is more than one and the
    user didn't ask for several bodies; otherwise empty."""
    from dana.plugins.freecad.call_log import has_assembly, loose_solids

    call_log = session.get("call_log")
    records = call_log.records if call_log else []
    if not records or has_assembly(records) or _MULTI_BODY_REQUEST.search(str(session.get("turn_user_text") or "")):
        return []
    solids = loose_solids(records)
    # Phase 17: count the disconnected pieces inside each object too.
    return solids if _piece_count(solids) > 1 else []


def _piece_count(solids: list[dict[str, Any]]) -> int:
    return sum(s.get("solids", 1) for s in solids)


def _loose_solids_text(solids: list[dict[str, Any]]) -> str:
    return "; ".join(
        f"'{s['name']}' ({s['type']}, {_bbox_text(s['bounding_box']) or 'no box'}"
        + (f", {s['solids']} disconnected pieces" if s.get("solids", 1) > 1 else "") + ")"
        for s in solids
    )


def _node_type_for(tool_id: str) -> str:
    if tool_id in ("execute_vision_analysis", "take_canvas_screenshot"):
        return "vision"
    if tool_id in _CAD_CREATE_TOOLS or tool_id == "generate_urdf_assembly":
        return "tool"
    return "agent"


async def _dag_start(websocket: WebSocket, node_id: str, label: str, node_type: str, inputs: dict[str, Any]) -> None:
    await websocket.send_json(
        {"type": "dag_node_start", "node_id": node_id, "label": label, "node_type": node_type, "inputs": inputs}
    )


async def _dag_complete(
    websocket: WebSocket, node_id: str, status: str, output: dict[str, Any], duration_ms: int
) -> None:
    await websocket.send_json(
        {"type": "dag_node_complete", "node_id": node_id, "status": status, "output": output, "duration_ms": duration_ms}
    )


async def _send_tool_dispatch_start(websocket: WebSocket, session: dict[str, Any], node_id: str, call: Any) -> None:
    """Consolidated replacement for the old dag_node_start(dispatch) +
    "tool_call" + "tool_start" trio — ONE event per tool dispatch instead of
    three (WebSocket Consolidation). Carries everything either consumer used
    to read off two separate messages: DAG Monitor's node_id/label/node_type
    (same shape _dag_start already sent for a "dispatch-N" node) and
    ChatPanel's Agent Activity feed's tool_name/args_summary (previously
    "tool_start"'s own fields) — plus the dispatch arguments themselves
    (previously the standalone "tool_call" event).

    Deliberately NOT used for a "parse-N" node (the LLM's own reasoning
    step, still `_dag_start`/`_dag_complete` — see _run_react_loop) — this
    is only for an actual tool dispatch, exactly the three call sites
    `_dag_start`+"tool_call" used to cover: _run_react_loop's immediate
    non-mutating dispatch, _resolve_react_hitl's post-approval dispatch, and
    _resolve_visual_capture's take_canvas_screenshot resolution.
    """
    event = {
        "type": "tool_dispatch_start",
        "node_id": node_id,
        "label": call.tool_id,
        "node_type": _node_type_for(call.tool_id),
        "tool_name": call.tool_id,
        "arguments": call.arguments,
        "args_summary": _summarize_tool_args(call.tool_id, call.arguments),
    }
    await websocket.send_json(event)
    _log_terminal_event(session, event)


async def _send_tool_dispatch_end(
    websocket: WebSocket, session: dict[str, Any], node_id: str, call: Any, result: ToolResult, mesh_url: str | None
) -> None:
    """Consolidated replacement for the old "tool_complete" +
    dag_node_complete(dispatch) + "tool_result" trio — the result payload is
    now serialized on the wire exactly ONCE (`output`), where it used to go
    out twice (dag_node_complete.output and tool_result.payload were always
    byte-identical). `status`/`output`/`duration_ms`/`mesh_url` together
    cover every field either consumer (DAG Monitor, Agent Activity, the
    mesh-viewer's meshUrl state) used to read off the three separate events.

    Also carries `message` — NOT in this consolidation's original field
    list, added back deliberately: CoderPlugin.tsx's error banner falls back
    to it (`payload.error ?? message`) when a tool's own failure payload
    doesn't use the "error" key (many use ``digest_error``'s "reason" key
    instead, or something else entirely) — `result.message` is the one
    field `dispatch_tool_call` unconditionally populates with a meaningful
    failure summary regardless of which shape the tool's own payload used,
    so dropping it would have silently degraded that fallback.

    Timing note: the old "tool_complete" fired immediately after
    ``dispatch_tool_call`` returned, before mesh/STEP export and visual
    verification ran — Agent Activity's spinner-to-checkmark flip was
    therefore slightly faster than DAG Monitor's own status update, which
    already waited for all of that (same call site as this function). This
    consolidation makes both consumers wait for the same single event, so
    Agent Activity's status now resolves at DAG Monitor's (later) pace
    instead of its own faster one — a deliberate, minor trade-off of this
    consolidation, not an oversight.
    """
    event = {
        "type": "tool_dispatch_end",
        "node_id": node_id,
        "tool_id": call.tool_id,
        "status": "success" if result.ok else "error",
        "output": result.payload,
        "message": result.message,
        "duration_ms": result.duration_ms,
        "mesh_url": mesh_url,
    }
    # Phase 18: the DFM verdict on what this call left, for the Deliverables
    # bar's chip and drawer; a separate field, so the model's tool result
    # does not grow.
    if result.ok and isinstance(result.payload, dict) and isinstance(result.payload.get("dfm"), dict):
        session["last_dfm"] = result.payload["dfm"]
        event["dfm"] = result.payload["dfm"]
    elif result.ok and call.tool_id in _CAD_CREATE_TOOLS and session.get("last_dfm"):
        event["dfm"] = session["last_dfm"]
    await websocket.send_json(event)
    _log_terminal_event(session, event)


async def _broadcast_usage_update(
    websocket: WebSocket, session: dict[str, Any], usage_info: dict[str, Any]
) -> None:
    """Cost Tracking: accumulates one ``next_react_turn`` iteration's LLM
    cost (``dana.core.react_dispatch.ReactTurn.usage_info``, ultimately from
    ``ModelProvider.complete_with_tool_calls`` -> ``dana.core.pricing``) onto
    this SESSION's running total, then pushes a ``usage_update`` event to
    the frontend's CostBar. Called once per ``_run_react_loop`` iteration
    (right after ``next_react_turn`` returns), so a long multi-tool-call
    turn reports cost incrementally rather than only once the whole turn
    finishes.

    ``cost_usd`` is ``None`` whenever the model isn't in ``dana.core.
    pricing``'s table (every local Ollama model, by construction) — the
    running total only ever accumulates a KNOWN cost, never silently
    treats an unpriced model as free.
    """
    model = usage_info.get("model") or "unknown"
    cost_usd = usage_info.get("cost_usd")
    tracking = _cost_tracking(session)
    if cost_usd is not None:
        tracking["total_usd"] += cost_usd
        tracking["by_model"][model] = tracking["by_model"].get(model, 0.0) + cost_usd
    tracking["llm_calls"] += 1
    tracking["prompt_tokens"] += int(usage_info.get("prompt_tokens") or 0)
    tracking["completion_tokens"] += int(usage_info.get("completion_tokens") or 0)
    tracking["last_model"] = model
    tracking["last_provider"] = usage_info.get("provider")
    await websocket.send_json(
        {
            "type": "usage_update",
            "model": model,
            # Local Mode indicator (frontend CostBar): ModelProvider.
            # last_provider — "cloud:<provider>" normally, or
            # "ollama-fallback (was <provider>)" the instant a cloud call
            # failed and this turn actually ran against local Ollama
            # instead (see complete_with_tool_calls's own docstring). The
            # one field that tells the frontend WHY this turn was slow,
            # not just which model answered.
            "provider": usage_info.get("provider"),
            "tokens": {
                "prompt": usage_info.get("prompt_tokens", 0),
                "completion": usage_info.get("completion_tokens", 0),
            },
            "cost_usd": cost_usd,
            **_usage_totals(tracking),
        }
    )


def _cost_tracking(session: dict[str, Any]) -> dict[str, Any]:
    """This session's running LLM usage. Persisted with the session
    (dana.api.session_state), so the totals survive a restart; missing keys
    (a state saved by an older build) start at zero."""
    tracking = session.setdefault("cost_tracking", {})
    for key, default in (
        ("total_usd", 0.0),
        ("by_model", {}),
        ("llm_calls", 0),
        ("prompt_tokens", 0),
        ("completion_tokens", 0),
        ("zero_token_rebuilds", 0),
        ("last_model", None),
        ("last_provider", None),
    ):
        tracking.setdefault(key, default)
    return tracking


def _usage_totals(tracking: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_total_usd": tracking["total_usd"],
        "by_model": dict(tracking["by_model"]),
        "session_tokens": {"prompt": tracking["prompt_tokens"], "completion": tracking["completion_tokens"]},
        "llm_calls": tracking["llm_calls"],
        "zero_token_rebuilds": tracking["zero_token_rebuilds"],
    }


def _restored_usage_event(session: dict[str, Any]) -> dict[str, Any] | None:
    """A usage_update re-seeding the CostBar for a resumed session (no new
    LLM call happened, so tokens/cost of "this call" are zero)."""
    tracking = session.get("cost_tracking")
    if not tracking:
        return None
    tracking = _cost_tracking(session)
    if not (tracking["llm_calls"] or tracking["zero_token_rebuilds"] or tracking["total_usd"]):
        return None
    return {
        "type": "usage_update",
        "model": tracking["last_model"] or "unknown",
        "provider": tracking["last_provider"],
        "tokens": {"prompt": 0, "completion": 0},
        "cost_usd": None,
        **_usage_totals(tracking),
    }


async def _broadcast_plan_update(websocket: WebSocket, plan: dict[str, Any] | None) -> None:
    """Pushes the Task Planner's current state (dana.plugins.planning.
    task_board's global plan — the exact ``{"objective", "tasks",
    "current_task_id"}`` shape ``get_active_plan``/``create_plan``/
    ``mark_task_completed`` all already share, same as the "## Current
    Active Plan" system-prompt block reads) to the frontend's
    PlanChecklist, as a ``plan_update`` event.

    Two call sites, both guarded on ``result.ok``/``plan_result.get("ok")``
    before ever reaching here: ``_execute_and_continue`` (the MODEL calling
    create_plan/mark_task_completed as an ordinary tool dispatch) and
    ``_process_user_text`` (the structural create_plan override that
    bypasses the model entirely — see its own docstring). ``plan=None``
    (a caller passing one through unconditionally) is a no-op here too, so
    a stray call after a FAILED mutation never broadcasts a missing plan.
    """
    if not plan:
        return
    await websocket.send_json({"type": "plan_update", "plan": plan})


async def _broadcast_topology_update(websocket: WebSocket) -> None:
    """Pushes this session's current Topological Lineage Graph
    (dana.core.react_dispatch's session-scoped ``{"nodes", "edges"}`` —
    populated as a side effect of every successful CAD-mutating dispatch,
    see ``_record_topology_node``) to the frontend's DAG Monitor, as a
    ``topology_update`` event — same one-event-per-mutation shape
    ``_broadcast_plan_update``/``_broadcast_memory_update`` already use for
    their own global state.

    Reads via ``get_topology_dag()`` with NO explicit session_id — this is
    only ever called from within ``_execute_and_continue``, downstream of
    that function's own ``set_session_id(session["session_id"])``, so the
    ambient contextvar already resolves to the right session's graph.
    """
    await websocket.send_json({"type": "topology_update", "graph": get_topology_dag()})


async def _broadcast_memory_update(websocket: WebSocket, memory: dict[str, str] | None) -> None:
    """Pushes the Core Memory's current state (dana.plugins.memory.
    core_memory's read_core_memory() dict — the exact ``{section: content}``
    shape write_core_memory/replace_core_memory both produce and
    format_core_memory_for_prompt reads) to the frontend's MemoryViewer,
    as a ``memory_update`` event.

    Called from ``_execute_and_continue`` whenever the MODEL successfully
    calls update_core_memory as an ordinary tool dispatch. ``memory=None``
    (a caller passing one through unconditionally) is a no-op here, so
    a stray call after a FAILED mutation never broadcasts missing memory.
    """
    if memory is None:
        return
    await websocket.send_json({"type": "memory_update", "core_memory": memory})


async def _speak_reply(websocket: WebSocket, text: str) -> None:
    """Synthesizes ``text`` through the existing Piper/pyttsx3 pipeline
    (dana.audio.multi_voice_tts, unchanged — same module the legacy
    desktop-assistant loop already used) and hands the resulting WAV to
    this one connected client as a fetchable URL, exactly like a CAD tool's
    mesh_url. Drives the AssistiveOrb into "speaking" for every connected
    window (all windows should show the same assistant is-talking state);
    the actual audio itself only goes to the client whose turn this is —
    every open window hearing the same reply simultaneously would be a
    cacophony, not "in sync".

    Synthesis is a blocking call (loads/uses the ONNX model) so it's pushed
    to a worker thread — this coroutine must not block the event loop the
    way every other websocket session on this server shares.

    The import is deliberately deferred (not a top-level import) and
    wrapped in the same broad except as the rest of this function: speech
    is optional, so a missing or broken TTS dependency (Piper, pyttsx3)
    must cost this one reply its audio, never the server its boot, the
    same way VoiceService guards its own lazy STT imports (see
    start_whisper_background_load).
    """
    try:
        from dana.audio.multi_voice_tts import synthesize_speech

        path = await asyncio.to_thread(synthesize_speech, text, voice_id="dana")
    except Exception:  # noqa: BLE001 — TTS is best-effort; never fail the turn over a synth error
        return
    token = _register_audio(str(path))
    await _broadcast({"type": "voice_state", "state": "speaking", "transcript": text})
    await websocket.send_json({"type": "assistant_audio", "audio_url": f"/api/audio/{token}.wav"})


# Safety counter for _run_react_loop — forcefully stops the loop after this
# many tool-executing iterations within one user turn, so a model stuck
# re-deciding to call tools (a hallucination loop) can't run forever. Value
# itself now lives in dana.config.MAX_REACT_ITERATIONS (imported above as
# _MAX_REACT_ITERATIONS to keep every existing use site here unchanged) —
# raised from 13 to 30 by a prior commit: a complex multi-part CAD assembly
# (several primitives, a mesh import, multiple booleans, edge ops,
# verification) can legitimately need more turns than a simple "build one
# box" scenario ever did.

# Consecutive empty LLM replies _run_react_loop retries before ending the
# turn — see its "Empty Completion Auto-Recovery" branch.
_MAX_EMPTY_COMPLETION_RETRIES = 3

# Permanently HITL-exempt, every session, no prior approval needed —
# narrow parametric FreeCAD geometry CRUD (create/modify/boolean/pattern/
# align a primitive, insert a standard part) that only ever touches its own
# generated .FCStd output. Explicit tool_id list, NOT a tool_id substring
# match: a "contains freecad" check would also silently exempt
# execute_freecad_script and modify_existing_freecad_document — both run an
# ARBITRARY caller-supplied Python/FreeCAD script, not a parametric
# geometry op, so both stay behind is_mutating_tool's normal HITL gate
# (session-allowlist-eligible, but never permanently pre-approved) no
# matter how this set changes.
def _default_auto_approve() -> bool:
    """Seeds a brand-new connection's ``session["auto_approve"]`` — see
    that field's own comment in ``ws_chat`` for what it bypasses (EVERY
    mutating tool's HITL prompt, no carve-out, arbitrary-script tools
    included). Opt-in, env-only, off unless explicitly set: this exists
    for unattended end-to-end test runs (a human isn't there to click
    Approve), not as a way to change the default for real usage. Set
    ``DANA_AUTO_APPROVE=1`` in ``.env`` for a local/test run only — the
    runtime toggle real users see (Settings -> auto-approve,
    "set_auto_approve" below) is untouched by this and still works
    per-session exactly as before either way.
    """
    return (os.environ.get("DANA_AUTO_APPROVE") or "").strip().lower() in {"1", "true", "yes", "on"}


_HITL_ALWAYS_APPROVED_TOOLS: frozenset[str] = frozenset(
    {
        "create_freecad_box",
        "create_freecad_cylinder",
        "create_freecad_pyramid",
        "create_freecad_star_prism",
        "create_freecad_extrusion",
        "create_freecad_pipe",
        "create_freecad_sketch_extrude",
        "create_freecad_feature_on_face",
        "create_freecad_helix",  # narrow parametric geometry CRUD, same as every
        # other entry here (sweeps a profile along a coil spine) — omitted here was
        # a bug, not a deliberate gate: it was pausing an otherwise fully-autonomous
        # multi-coil build for a HITL approval no sibling create_freecad_* tool ever
        # needs, exactly the "CAD tools shouldn't need a human in the loop" case
        # this set exists for.
        "perform_freecad_boolean",
        "perform_freecad_edge_operation",
        "modify_freecad_parameter",
        "update_cad_parameters",  # the same in-place dimension edit, through the rebuild
        "align_freecad_objects",
        "insert_standard_part",
        # Local-only geometry CRUD, same as every other entry here — imports
        # an already-downloaded mesh FILE (never a network call of its own)
        # into the shared .FCStd session doc. Unlike generate_3d_from_image
        # (which DOES reach a third-party service and is deliberately NOT
        # here), there's nothing about this specific step for a human to
        # gate on beyond what create_freecad_box's own presence here already
        # implies is fine.
        "import_and_solidify_mesh",
    }
)

# P3 of the local-agent rescue plan — a suspended react_state/visual_state
# (a mutating tool awaiting HITL approval, or take_canvas_screenshot
# awaiting the frontend's R3F capture) normally resumes the instant the
# matching hitl_response/visual_capture_response arrives. If the frontend
# never replies — a dropped message, a closed plugin tab, a crashed
# renderer — the turn would otherwise stay parked forever with no path back
# for the user short of reconnecting. _sweep_stale_suspensions is the
# wall-clock backstop: any suspension older than this is auto-cancelled
# with a synthetic failure reply instead of hanging indefinitely.
#
# Raised 60s -> 300s: 60s was killing real CAD-review HITL turns outright
# (auto-"Cancelled" mid-review) whenever a user actually paused to read a
# non-trivial approval card instead of clicking immediately — this is a
# dead-frontend backstop, not meant to rush a genuinely-present user.
_SUSPENDED_TURN_TIMEOUT_SEC = 300.0

# How often the sweep checks every connected session — cheap (a dict scan
# over at most a handful of local sessions), so this can run often without
# it costing anything meaningful.
_SUSPENSION_SWEEP_INTERVAL_SEC = 15.0

# Hard cap on "tool_dispatch_start"'s args_summary — a human-glance label
# for the ChatPanel's inline Agent Activity feed (see
# _send_tool_dispatch_start), NOT a payload dump. The full arguments already
# go out in that same event's own "arguments" field for the DAG-Monitor/
# HITL-facing consumers, so a single oversized value here (write_file's full
# "content", run_python_script's script text, ...) is hard-truncated rather
# than blowing up this lightweight status line.
_ARGS_SUMMARY_MAX_CHARS = 80

# Which argument best identifies a given tool_id's call at a glance, for
# args_summary — falls back to the first argument present (in insertion
# order) for any tool_id not listed here, so this never has to be updated
# in lockstep with every new tool added to react_dispatch.TOOL_HANDLERS.
_ARGS_SUMMARY_KEY: dict[str, str] = {
    "search_web": "query",
    "read_webpage": "url",
    "read_file": "path",
    "write_file": "path",
    "list_directory": "path",
    "run_python_script": "script_path",
    "update_core_memory": "section",
    "analyze_workspace_image": "query",
    "query_engineering_standard": "query",
    "load_capability": "domain",
}


def _summarize_tool_args(tool_id: str, arguments: dict[str, Any]) -> str:
    """One short, human-glance string for the ChatPanel's inline Agent
    Activity feed's ``tool_start`` event — never the full arguments dict.
    """
    key = _ARGS_SUMMARY_KEY.get(tool_id)
    value = arguments.get(key) if key else None
    if value is None and arguments:
        value = next(iter(arguments.values()), None)
    text = "" if value is None else str(value)
    if len(text) > _ARGS_SUMMARY_MAX_CHARS:
        text = text[: _ARGS_SUMMARY_MAX_CHARS - 1] + "…"
    return text


def _generate_code_diff(call: Any) -> str | None:
    """Best-effort unified diff for the HITL approval card's optional code
    preview — covers write_file/edit_file only; every other mutating tool_id
    (FreeCAD geometry ops, etc.) has no "before/after text" to diff, so this
    returns None rather than guessing.
    """
    import difflib

    path = str(call.arguments.get("path") or "")
    if not path:
        return None

    try:
        old_content = Path(path).read_text(encoding="utf-8")
    except OSError:
        old_content = ""

    if call.tool_id == "write_file":
        new_content = str(call.arguments.get("content") or "")
    elif call.tool_id == "edit_file":
        search_block = str(call.arguments.get("search_block") or "")
        replace_block = str(call.arguments.get("replace_block") or "")
        if search_block not in old_content:
            return None
        new_content = old_content.replace(search_block, replace_block, 1)
    else:
        return None

    diff = "".join(
        difflib.unified_diff(
            old_content.splitlines(keepends=True),
            new_content.splitlines(keepends=True),
            fromfile=path,
            tofile=path,
        )
    )
    return diff or None


def _capped_for_conversation_log(text: str, *, limit: int = 500) -> str:
    """Caps (and flattens) a tool-result string before it reaches
    ``dana_conversation.log``. A raw geometry/topology payload or an
    embedded stack trace (``digest_error``'s own ``raw_error`` field) can
    run to several KB and span many lines — this log is for a human
    scanning turn-by-turn call/response pairs, not a full unslimmed replay
    (``dana.core.telemetry``'s own ``TOOL_RESULT`` event already carries
    that, if needed). ``extra``, unlike ``log_conversation``'s own ``text``
    argument, isn't run through ``sanitize_log_message`` at all — this is
    the one guard against an unbounded dump for it, matching the same
    length-cap convention this call site's own tool-CALL logging already
    uses (see ``_run_react_loop``'s ``[tool_call]`` line) just with the
    longer ~500-char budget a tool's actual result payload warrants.
    """
    flat = text.replace("\n", " ").replace("\r", "")
    if len(flat) <= limit:
        return flat
    return f"{flat[:limit]}...<{len(flat)} chars total>"


# Substrings of the two corrective nudges _execute_and_continue itself
# appends right after a FAILED dispatch (see the "role": "system" branches
# below) — used only to recognize, structurally, that the triple this retry
# is about to supersede really was a failure-then-nudge, not any other
# system message that might otherwise happen to sit there.
_FAILURE_NUDGE_MARKERS = ("SYSTEM OVERRIDE: The last tool call failed", "ABORT this exact approach")


def _collapse_resolved_retry(messages: list[dict[str, Any]], tool_id: str) -> None:
    """Ephemeral Introspection & Compaction, retry half (Phase 2 of the
    context-footprint plan): a dispatch that just SUCCEEDED, when the three
    entries immediately before its own already-appended assistant message
    are exactly [a FAILED assistant call for this SAME tool_id, that failed
    call's tool-result reply, the corrective nudge _execute_and_continue
    appends right after a failure], means those three were pure scaffolding
    for reaching THIS successful call — stripped so a long boolean-chain
    build doesn't re-send every syntax-error/nudge triple it took to get
    there.

    Deliberately narrow: only an EXACT, contiguous triple directly beneath
    the new call is ever removed — never a different tool_id's failure,
    never a failure further back with something else in between, never more
    than one triple. A shape that doesn't match exactly is left untouched.
    Never called for a failed dispatch (see the caller) — a failure's own
    record must survive, both for the model to actually see what went wrong
    and for `_run_react_loop`'s repeated-failure counters, which are tracked
    independently of `messages` and are never affected either way.
    """
    if len(messages) < 4:
        return
    new_call = messages[-1]
    nudge, old_result, old_assistant = messages[-2], messages[-3], messages[-4]
    if nudge.get("role") != "system" or not any(m in str(nudge.get("content", "")) for m in _FAILURE_NUDGE_MARKERS):
        return
    if old_result.get("role") != "tool" or old_assistant.get("role") != "assistant":
        return
    old_calls = old_assistant.get("tool_calls") or []
    new_calls = new_call.get("tool_calls") or []
    if (
        len(old_calls) != 1
        or len(new_calls) != 1
        or (old_calls[0].get("function") or {}).get("name") != tool_id
        or (new_calls[0].get("function") or {}).get("name") != tool_id
        or old_result.get("tool_call_id") != old_calls[0].get("id")
    ):
        return
    len_before = len(messages)
    del messages[-4:-1]
    # Compaction Proof (Phase 2 ground truth): DEBUG tier, not INFO —
    # dana.core.telemetry's own module docstring reserves INFO exclusively
    # for its seven fixed event kinds (REQUEST/PLAN_CREATED/TOOL_CALL/
    # TOOL_RESULT/TASK_STATE_CHANGE/PROVIDER_HANDOFF/ERROR); this is exactly
    # the "internal diagnostic a developer investigating a turn wants to
    # see" DEBUG is for, same tier that module already lists "retries"
    # under. Set DANA_LOG_LEVEL=DEBUG to see these.
    telemetry.debug(
        f"Context compacted (retry collapse): tool_id={tool_id!r} reduced messages array from "
        f"{len_before} to {len(messages)}"
    )


async def _execute_and_continue(
    websocket: WebSocket,
    session: dict[str, Any],
    messages: list[dict[str, Any]],
    loop_count: int,
    call: Any,
    tool_call_id: str,
    node_id: str,
    last_failure: tuple[str, str, int] | None = None,
    last_call: tuple[str, str, int] | None = None,
) -> None:
    """Runs an already-approved (or never-gated) tool call, streams its
    dispatch/DAG/mesh/camera events, appends its result back into
    ``messages`` as a ``tool`` role reply, then loops back into
    ``_run_react_loop`` for the NEXT iteration — this loop-back, not just
    the dispatch itself, is what lets the LLM actually see the result and
    decide whether to chain another tool call.

    This is also the ONE choke point every actual tool dispatch passes
    through regardless of path (immediate for a non-mutating tool, or
    post-approval for a HITL-gated one — see _run_react_loop/
    _resolve_react_hitl), so it's the single place to emit
    "tool_dispatch_end" (WebSocket Consolidation — see _send_tool_dispatch_end),
    read by BOTH the frontend's ChatPanel Agent Activity feed (status/
    args_summary-adjacent fields) and the CadPlugin's DAG Monitor
    (node_id/output/duration_ms) off the same one event, rather than two
    separate ones each consumer used to get.

    ``last_failure`` is ``(tool_id, error_message, consecutive_count)`` from
    the PREVIOUS iteration's dispatch, if it failed — the deterministic
    backstop for the "insane retry loop" bug (a model blindly re-issuing the
    exact same failing non-mutating call, e.g. generate_2d_blueprint hitting
    a file-lock error, over and over until _MAX_REACT_ITERATIONS). A
    same-tool, same-message failure is tracked across consecutive turns: the
    2nd occurrence forces an explicit "ABORT this exact approach" system
    message instead of the normal fix-and-retry nudge (giving the model one
    real chance to change strategy), and the 3rd occurrence stops the turn
    immediately with a clear explanation instead of looping a fourth time —
    this is a runtime guarantee, not just the system prompt's own "don't
    retry a repeated identical error" instruction, since a quirky local
    model can't be trusted to reliably follow that on its own (see this same
    session's earlier live findings on tool-name hallucination). Only
    threaded through the auto-dispatched (non-mutating, or permanently
    HITL-exempt — see _HITL_ALWAYS_APPROVED_TOOLS) path — a HITL-gated
    mutating tool already has a human in the loop re-approving each retry,
    which is its own safety valve.

    ``last_call`` is ``(tool_id, args_signature, repeat_count)`` from the
    PREVIOUS iteration — a broader backstop than ``last_failure``: a live
    FreeCAD run had the local-Ollama fallback call
    ``load_capability({"domain": "freecad_full"})`` over 20 times in a row
    without ever acting on an unlocked tool. That call SUCCEEDS every time
    (``_tool_load_capability`` is stateless and always returns ``ok: True``
    for a valid domain), so ``last_failure`` — which only tracks identical
    FAILURES — never catches it; the loop would otherwise burn through every
    remaining iteration up to ``_MAX_REACT_ITERATIONS`` making zero progress.
    The same tool_id with the same arguments three times in a row (success
    or failure) stops the turn immediately instead.
    """
    # Ambient session_id for the whole synchronous dispatch_tool_call ->
    # _tool_* handler -> dana.plugins.freecad.engine.* call chain below —
    # see dana.session_context's own module docstring for why a
    # contextvar, not a new parameter threaded through ~40 handler/~20
    # engine function signatures, is what actually makes CAD workspace
    # isolation (one Session_Active.FCStd, one object-name registry per
    # chat session) work. This is the ONE production call site of
    # dispatch_tool_call (see this function's own docstring), so setting
    # it here covers every dispatch path — immediate and post-HITL-
    # approval alike.
    set_session_id(session["session_id"])
    engine = get_cad_engine()
    control_plane = get_control_plane()

    # Worker thread, not the event loop: a FreeCADCmd call can block for up
    # to its 60 s subprocess timeout, which used to freeze every session's
    # receive loop, broadcasts and the suspension sweeper. asyncio.to_thread
    # copies the current context, so set_session_id above still applies
    # inside the handler chain.
    session.pop("_parameter_edit_mesh_url", None)
    if call.tool_id == PARAMETER_EDIT_TOOL_ID:
        # Needs the session's call log and the server's rebuild/mesh path.
        result = await _agent_parameter_update(websocket, session, call)
    else:
        result = await asyncio.to_thread(
            dispatch_tool_call,
            call,
            engine,
            control_plane,
            call_log=session.get("call_log"),
            api_keys=session.get("api_keys"),
            allowed_mounts=load_mounted_directories(),
            # Zero-Trust Monolith Ban (dispatch_tool_call's own docstring): the
            # ONLY thing that can authorize execute_freecad_script — THIS
            # turn's actual original user message, never anything the model
            # itself declares (a plan, an argument, a prior tool result).
            raw_user_text=_first_user_text(messages),
        )
    # Stop clicked while the tool ran: the tool itself already happened, so
    # its result is still recorded below, but the best-effort mesh/STEP/
    # visual-verification follow-ups (more FreeCAD subprocesses) are skipped
    # and the turn ends right after the result is appended.
    aborted_during_dispatch = bool(session.get("abort_requested"))

    if result.ok:
        _collapse_resolved_retry(messages, call.tool_id)
        if call.tool_id in _CAD_PROGRESS_TOOLS:
            session["turn_cad_progress"] = True  # RC3: see _unfinished_cad_request

    if call.tool_id == "load_capability" and result.ok:
        # Autonomous semantic routing: the domain _tool_load_capability just
        # reported as unlocked (result.payload["domain"]) becomes visible to
        # every later turn THIS session via _effective_capabilities — the
        # very next next_react_turn()/build_system_prompt() call already
        # sees it, since both are computed fresh per turn, never cached
        # across turns (only the tool-schema-per-combination step is
        # @lru_cache'd, keyed on the resulting frozenset's value). Stamped
        # via _touch_capability_domains (not a permanent union) so it also
        # starts its P1 decay clock at THIS turn, not turn 0.
        # Dynamic Domain Locking: load_capability(tool_id=...) un-hides one
        # specific tool a prior unload_capability(tool_id=...) hid — the
        # inverse of the hidden_tool_id branch below, same session-scoped
        # set (never persisted, never touching active_plugins/domains).
        unhidden = result.payload.get("unhidden_tool_id")
        if isinstance(unhidden, str) and unhidden:
            session.setdefault("hidden_tool_ids", set()).discard(unhidden)
        domain = result.payload.get("domain")
        if isinstance(domain, str) and domain:
            _touch_capability_domains(session, frozenset({domain}))
    elif call.tool_id == "unload_capability" and result.ok:
        # Mirror of the load_capability branch above: immediate eviction
        # instead of stamping a fresh decay-clock turn. Only ever pops from
        # capability_unlocked_at_turn (the agent's own autonomously-loaded
        # domains) — session["active_plugins"] (the frontend's own tab
        # state) is a completely separate dict this never touches, same
        # boundary _effective_capabilities already draws.
        #
        # Dynamic Domain Locking: unload_capability(tool_id=...) hides one
        # SPECIFIC tool_id from this session's tool schema, independent of
        # any domain — session["hidden_tool_ids"] is subtracted from the
        # effective tool set every turn (see _run_react_loop's
        # next_react_turn call), regardless of which domain(s) are active.
        # Unlike capability_unlocked_at_turn this has no decay clock: a hide
        # only lifts via an explicit load_capability(tool_id=...) call.
        hidden = result.payload.get("hidden_tool_id")
        if isinstance(hidden, str) and hidden:
            session.setdefault("hidden_tool_ids", set()).add(hidden)
        domain = result.payload.get("domain")
        if isinstance(domain, str) and domain:
            session.get("capability_unlocked_at_turn", {}).pop(domain, None)
    elif result.ok:
        # Any OTHER successful dispatch belonging to an already-unlocked
        # capability domain (e.g. list_directory while "os_tools" is
        # active) resets that domain's decay clock too — a domain the
        # agent is actively working with must never expire mid-task just
        # because the turns are ticking by; only genuine disuse decays.
        _touch_capability_domains(session, domains_for_tool_id(call.tool_id))

    if (
        call.tool_id
        in ("create_plan", "mark_task_completed", "insert_task", "cancel_pending_task", "cancel_active_task")
        and result.ok
    ):
        # Closes the loop on Cost Tracking's sibling event: the MODEL just
        # mutated the Task Planner's global plan itself (as opposed to
        # _process_user_text's own structural override, a separate call
        # site) — push it to PlanChecklist right away rather than waiting
        # for this tool's own tool_result (which ChatPanel never renders).
        # insert_task/cancel_pending_task (Dynamic FSM Replanning) were
        # missing from this tuple entirely until now — their own plan
        # mutation landed correctly in both backend stores (task_board +
        # react_dispatch's FSM mirror), but the frontend was never told, so
        # PlanChecklist/PlanTab silently went stale the moment either fired.
        # cancel_active_task (FSM Recovery) joins them for the same reason —
        # it mutates task_board's plan exactly like its two siblings above.
        await _broadcast_plan_update(websocket, result.payload.get("plan"))

    if call.tool_id == "update_core_memory" and result.ok:
        # Core Memory UI: the MODEL just mutated the agent's persistent
        # memory via update_core_memory — push the updated state to
        # MemoryViewer right away rather than waiting for this tool's own
        # tool_result (which ChatPanel never renders). Uses the same
        # result.payload["memory"] shape write_core_memory already produces.
        await _broadcast_memory_update(websocket, result.payload.get("memory"))

    mesh_url = session.pop("_parameter_edit_mesh_url", None)  # an update_cad_parameters rebuild's
    if result.ok and call.tool_id in _CAD_CREATE_TOOLS:
        # Topological Lineage Graph: this is exactly the tool_id set whose
        # payload carries both "name" and "path" (the read-only inspection
        # tools like get_freecad_bounding_box/inspect_spatial_properties/
        # export_freecad_model are deliberately excluded from it) — the same
        # condition dispatch_tool_call itself used to decide whether this
        # call just added a node to session["topology_dag"]. Push the
        # freshly updated graph to the frontend's DAG Monitor right away,
        # same "broadcast immediately after a successful mutation" pattern
        # _broadcast_plan_update/_broadcast_memory_update already use.
        await _broadcast_topology_update(websocket)

        # target_object scopes both exports to the ONE object this call
        # actually produced — result.payload["name"] — rather than every
        # object in result.payload["path"]'s document. Necessary now that
        # path can be the shared Session_Active.FCStd (create_box/
        # create_cylinder/apply_boolean/modify_parameter/align_objects/
        # create_assembly_mate all write there): without a name, both
        # export_mesh_stl and export_model previously grabbed every
        # sibling object (or, pre-fix, the WRONG single object) in that
        # document, not just the one this tool call was about.
        result_name = result.payload.get("name")
        # export_mesh_stl now writes .glb (GLTF Binary), not .stl — the
        # live-preview bandwidth format switch (smaller payload for
        # concurrent-user hosting); see that function's own docstring in
        # dana.plugins.freecad.engine / dana.platform.mock. Its own return
        # `path` already carries the real extension, so this reads that
        # rather than re-hardcoding one here.
        #
        # Silent Viewport Failure fix: this call previously had NO logging
        # at all on either outcome — a driver-level exception (e.g. a
        # tessellation failure on an unusual compound shape) propagated
        # with nothing recorded anywhere but a bare traceback wherever this
        # coroutine's own caller happens to catch it, and a graceful
        # `{"ok": False, ...}` from the FreeCAD script itself was silently
        # swallowed by the `if mesh.get("ok"):` below having no `else` —
        # either way, `mesh_url` just stayed `None` and the viewport stayed
        # blank with zero trace of why. Both outcomes are now logged with
        # the exact tool_id/target_object this call was for.
        # Skip Tessellation on Groups: an App::Part (create_freecad_assembly's
        # own container type) is a pure organizational grouping object with no
        # Shape of its own — confirmed live (dana_runtime.log, two independent
        # rover-assembly runs) that export_mesh_stl fails on it EVERY time
        # ("has no tessellatable geometry"), pure noise on every single
        # create_freecad_assembly call, never a real failure to investigate.
        # mesh_url simply stays None here, same as any other best-effort
        # mesh-preview miss below.
        is_geometryless_container = result.payload.get("type") == "App::Part"
        if is_geometryless_container:
            mesh: dict[str, Any] = {"ok": False, "error": "skipped: App::Part has no tessellatable geometry"}
        elif aborted_during_dispatch:
            mesh = {"ok": False, "error": "skipped: turn aborted"}
        else:
            try:
                mesh = await asyncio.to_thread(
                    engine.export_mesh_stl, result.payload["path"], name=result_name, target_object=result_name
                )
            except Exception as exc:  # noqa: BLE001 — best-effort mesh preview; must never fail the whole turn
                telemetry.log_error(
                    stage="export_mesh_stl_exception",
                    tool_id=call.tool_id,
                    target_object=result_name,
                    exc_type=type(exc).__name__,
                    detail=str(exc),
                )
                mesh = {"ok": False, "error": str(exc)}
        if mesh.get("ok"):
            mesh_ext = Path(mesh["path"]).suffix.lstrip(".").lower() or "glb"
            token = _register_mesh(mesh["path"])
            mesh_url = f"/api/mesh/{token}.{mesh_ext}"
            artifacts_registry.register_artifact(
                mesh["path"], format=mesh_ext, source="generated", session_id=session["session_id"]
            )
        elif not is_geometryless_container and not aborted_during_dispatch:
            telemetry.log_error(
                stage="export_mesh_stl_failed",
                tool_id=call.tool_id,
                target_object=result_name,
                error=mesh.get("error"),
            )
        # Best-effort STEP sibling — rule 6 of _FREECAD_SYSTEM_PROMPT asks
        # the LLM to keep geometry recomputed for "the mesh pipeline"; this
        # is that pipeline's other half, run automatically instead of
        # waiting on the LLM to call export_freecad_model itself. Silently
        # skipped (never surfaced as a tool error) when unsupported — the
        # mock (trimesh) engine always reports ok=False here by design (no
        # B-rep/STEP writer; see MockFreeCADEngine.export_model), which is
        # an expected, honest limitation of that driver, not a failure of
        # this turn's actual tool call.
        try:
            step = (
                {"ok": False}
                if aborted_during_dispatch
                else await asyncio.to_thread(
                    engine.export_model,
                    [result.payload["path"]],
                    "step",
                    result_name or "model",
                    target_objects=[result_name],
                )
            )
        except Exception:  # noqa: BLE001 — best-effort; a driver-level failure here must never fail the turn
            step = {"ok": False}
        if step.get("ok"):
            artifacts_registry.register_artifact(
                step["path"], format="step", source="generated", session_id=session["session_id"]
            )
            if isinstance(step.get("dfm"), dict):
                session["last_dfm"] = step["dfm"]  # Phase 18: live DFM after every geometry call

        # Automatic Visual Verification — headless, no live R3F/Tauri canvas
        # needed (unlike take_canvas_screenshot, which requires that
        # frontend round-trip and so cannot be silently auto-triggered
        # mid-dispatch of an unrelated tool call). Screenshots the actual
        # FreeCAD GUI window (already on-screen via _auto_show) and reads it
        # back with a VLM, merged directly into THIS tool's own result
        # payload — the next turn's next_react_turn call sees it as part of
        # the same observation, no separate message/multimodal plumbing
        # needed. Uses verify_visual_operation (direct cloud VLM call via
        # OpenRouter), NOT analyze_cad_blueprint — this hook fires after
        # EVERY geometry tool call, and analyze_cad_blueprint's own
        # local-Ollama-first policy was the actual VRAM/latency cost this
        # was rewritten to eliminate; analyze_cad_blueprint itself is
        # untouched and still used by the separate, on-demand
        # verify_cad_rendering tool. Best-effort in both stages (capture,
        # then VLM read): a missing/failed screenshot or an unreachable
        # cloud VLM must never fail the geometry operation itself — same
        # "convenience miss, not a tool failure" philosophy
        # dana.plugins.freecad.engine._auto_show and
        # build_visual_inspection_result already use. Skipped entirely in
        # dry-run mode (tests, CI) — same flag every other OS/FreeCAD-touching
        # operation in this codebase already respects, so a test suite never
        # triggers a real OS screen capture or a live vision-model HTTP call.
        #
        # call.tool_id/result_name (the SAME object name already resolved
        # above for the export step) are passed through as the prompt's
        # tool/object context — a live E2E run had this hook's VLM
        # confidently describing a "CutResult" object that no longer even
        # existed in the document, because the old prompt asked a fully
        # generic "does this look successful?" question with nothing for
        # the model to actually check the screenshot against.
        try:
            if aborted_during_dispatch:
                pass
            elif os.getenv("DANA_HEADLESS", "false").lower() == "true":
                # Headless mode: show_in_freecad_gui's own fix (always
                # terminate + relaunch the GUI fresh, so a stale document
                # can never taint a screenshot — see engine.py's
                # _terminate_freecad_gui) means every geometry-mutating
                # call now visibly closes/reopens the FreeCAD window. That
                # flashing is fine for a supervised interactive session but
                # unacceptable for an unattended/CI run — this skips the
                # GUI relaunch, screenshot, and VLM call entirely rather
                # than just suppressing the visible symptom, since
                # _auto_show (which triggers the relaunch) runs earlier,
                # inside each create/modify tool itself, not here.
                result.payload["visual_verification"] = "Visual verification skipped (Headless Mode active)."
            elif not is_dry_run_enabled():
                from dana.tools.cad_vision import capture_cad_viewport, verify_visual_operation

                capture = await asyncio.to_thread(capture_cad_viewport)
                if capture.get("ok") and capture.get("path"):
                    result.payload["screenshot_path"] = capture["path"]
                    result.payload["visual_verification"] = await asyncio.to_thread(
                        verify_visual_operation, capture["path"], call.tool_id, result_name or ""
                    )
        except Exception:  # noqa: BLE001 — best-effort; a vision-pipeline failure here must never fail the turn
            pass
    elif result.ok and call.tool_id == "export_freecad_model":
        # An explicit LLM-invoked export — same registry, so the Export
        # dropdown/Gradio "artifacts" endpoint see it alongside the
        # automatic entries above regardless of which path produced it.
        path = result.payload.get("path")
        if isinstance(path, str) and path:
            artifacts_registry.register_artifact(
                path,
                format=str(result.payload.get("format") or "").lower(),
                source="exported",
                session_id=session["session_id"],
            )
    elif result.ok and call.tool_id == "generate_urdf_assembly":
        # The .urdf IS the artifact here (unlike _CAD_CREATE_TOOLS, there's
        # no separate FreeCAD document to tessellate) — register it and
        # push it straight to the live viewer the same way, reusing the
        # mesh_url field/get_urdf route above; Viewer3D picks URDFLoader vs
        # STLLoader off the URL's own file extension.
        path = result.payload.get("path")
        if isinstance(path, str) and path:
            artifacts_registry.register_artifact(
                path, format="urdf", source="generated", session_id=session["session_id"]
            )
            token = _register_mesh(path)
            mesh_url = f"/api/mesh/{token}.urdf"
    elif result.ok and call.tool_id == "execute_freecad_script":
        # Not in _CAD_CREATE_TOOLS: unlike those tools' payload["path"] (a
        # .FCStd document that still needs export_mesh_stl to tessellate
        # it), engine.execute_freecad_script's own auto-result fallback
        # (see that function's docstring) has ALREADY exported an already-
        # tessellated .glb by the time this runs — re-running
        # export_mesh_stl on it would be wrong (wrong input format) and
        # redundant. "path" is only present at all when that fallback
        # found something to export (an explicit __result__, or a
        # non-empty ActiveDocument) — a pure query/calculation script (the
        # tool's actual documented use) leaves it absent and mesh_url stays
        # None below, same as if this elif branch didn't exist. Same
        # "it's already the artifact, just register+serve it" pattern as
        # generate_urdf_assembly/generate_3d_from_image.
        path = result.payload.get("path")
        if isinstance(path, str) and path:
            mesh_format = Path(path).suffix.lstrip(".").lower() or "glb"
            artifacts_registry.register_artifact(
                path, format=mesh_format, source="generated", session_id=session["session_id"]
            )
            token = _register_mesh(path)
            mesh_url = f"/api/mesh/{token}.{mesh_format}"
    elif result.ok and call.tool_id == "generate_3d_from_image":
        # Deliberately NOT in _CAD_CREATE_TOOLS: its payload key is
        # "mesh_path" (not "path"), and the file it names is already a raw
        # .obj/.glb mesh — not a FreeCAD .FCStd document, which is what
        # export_mesh_stl/export_model both require (they open their source
        # via FreeCAD's own App.openDocument, which only reads FreeCAD's
        # native document format). Same "it's already the artifact, just
        # register+serve it" pattern as generate_urdf_assembly right above.
        path = result.payload.get("mesh_path")
        if isinstance(path, str) and path:
            mesh_format = Path(path).suffix.lstrip(".").lower()
            artifacts_registry.register_artifact(
                path, format=mesh_format, source="generated", session_id=session["session_id"]
            )
            token = _register_mesh(path)
            mesh_url = f"/api/mesh/{token}.{mesh_format}"

    if result.ok and call.tool_id in _DELIVERABLE_PATH_KEYS:
        # Deliverables (blueprint PDF/SVG, BOM CSV) — registered so the
        # Deliverables bar can list and download them like any CAD artifact.
        for key in _DELIVERABLE_PATH_KEYS[call.tool_id]:
            path = result.payload.get(key)
            if isinstance(path, str) and path:
                artifacts_registry.register_artifact(
                    path,
                    format=Path(path).suffix.lstrip(".").lower(),
                    source="exported",
                    session_id=session["session_id"],
                )

    await _send_tool_dispatch_end(websocket, session, node_id, call, result, mesh_url)

    if result.ok and call.tool_id in _REBUILD_GEOMETRY_TOOLS:
        # Keep the Parameters tab in step with the model it would rebuild.
        await websocket.send_json(_parameters_event(session))

    if call.tool_id == "manipulate_camera" and result.ok:
        await websocket.send_json(
            {"type": "camera_animate", "position": result.payload["position"], "target": result.payload["target"]}
        )

    tool_result_message = build_tool_result_message(tool_call_id, result)
    messages.append(tool_result_message)
    # Call-and-response pairing: the [tool_call] line _run_react_loop logs
    # for this same dispatch only carries the REQUEST — this is the other
    # half, the exact `content` string the LLM's next turn actually reads
    # back as the tool's observation (success payload, digest_error's
    # structured failure shape, or a validation rejection), not a
    # separately-derived summary that could drift from what the model saw.
    conversation_logger.log_conversation(
        "Tool",
        f"[tool_result] {call.tool_id} ok={result.ok}",
        extra=_capped_for_conversation_log(tool_result_message["content"]),
    )

    if session.get("abort_requested"):
        session["abort_requested"] = False
        await _finish_turn(websocket, session, messages, "Generation aborted by user.")
        return

    current_failure_key = None if result.ok else (call.tool_id, result.message)
    failure_repeat_count = (
        last_failure[2] + 1
        if current_failure_key is not None
        and last_failure is not None
        and (last_failure[0], last_failure[1]) == current_failure_key
        else (1 if current_failure_key is not None else 0)
    )
    invented = result.payload.get("unexpected_arguments") if not result.ok and isinstance(result.payload, dict) else None
    if invented and failure_repeat_count >= 2:
        # The same invented argument key(s) twice in a row: the rejection
        # already listed the allowed names, so a third try will not differ
        # (Phase 14 live runs repeated target/new_name until all 30
        # iterations were spent). The message depends only on the tool and
        # the keys, so an identical message means identical keys.
        await _finish_turn(
            websocket,
            session,
            messages,
            f"'{call.tool_id}' was called twice in a row with the unknown argument(s) {', '.join(invented)}, so "
            f"I stopped instead of retrying again: {result.message}",
        )
        return
    if failure_repeat_count >= 3:
        # Same tool, same exact error message, three turns in a row — the
        # ABORT-this-approach nudge below already gave the model one extra
        # turn (after occurrence #2) to change strategy, and it produced the
        # exact same failure anyway. Stop here rather than trusting a fourth
        # attempt to do anything different.
        await _finish_turn(
            websocket,
            session,
            messages,
            f"'{call.tool_id}' failed with the same error {failure_repeat_count} times in a row, so I "
            f"stopped instead of retrying again: {result.message}",
        )
        return
    current_failure = (
        (call.tool_id, result.message, failure_repeat_count) if current_failure_key is not None else None
    )

    # Broader backstop than the failure check above: catches a call that
    # keeps SUCCEEDING with zero progress (see this function's own
    # docstring -- load_capability(domain="freecad_full") is exactly this
    # shape, always ok:True). Same tool_id + same arguments three times in
    # a row, success or failure, stops the turn instead of burning through
    # every remaining iteration up to _MAX_REACT_ITERATIONS.
    args_signature = json.dumps(call.arguments, sort_keys=True, default=str)
    current_call = (call.tool_id, args_signature)
    repeat_count = (
        last_call[2] + 1
        if last_call is not None and last_call[0] == current_call[0] and last_call[1] == current_call[1]
        else 1
    )
    if repeat_count >= 3:
        await _finish_turn(
            websocket,
            session,
            messages,
            f"Called '{call.tool_id}' with the same arguments {repeat_count} times in a row without "
            "making progress, so I stopped instead of continuing.",
        )
        return

    if not result.ok and failure_repeat_count >= 2:
        # Same exact error twice in a row and the plain "fix and retry"
        # nudge below already isn't landing — force an explicit
        # abort-this-approach directive before the hard-stop above gets one
        # more identical failure to trigger on (occurrence #3).
        messages.append(
            {
                "role": "system",
                "content": (
                    f"[SYSTEM: Tool '{call.tool_id}' failed {failure_repeat_count} times with "
                    "identical error. ABORT this exact approach. You must switch to an "
                    "alternative method or halt and ask for clarification.]"
                ),
            }
        )
    elif not result.ok:
        # A blunt, turn-specific reinforcement on top of the standing
        # "SELF-CORRECT ON ERROR" system-prompt rule (dana.core.react_dispatch's
        # _CORE_SYSTEM_PROMPT/_FREECAD_SYSTEM_PROMPT) — this fires only on an
        # ACTUAL failure the loop is about to hand back to the model (never on
        # the repeated-failure branch above, which already ends the turn
        # instead of asking the model to act on anything), so the very next
        # next_react_turn call opens with an unmissable directive instead of
        # relying solely on a general rule stated once, several messages back.
        messages.append(
            {
                "role": "system",
                "content": (
                    "SYSTEM OVERRIDE: The last tool call failed. You must fix the error "
                    "and retry. Do not move on to the next step."
                ),
            }
        )
    else:
        # Success path reinforcement, now tied to structural planning
        messages.append(
            {
                "role": "system",
                "content": (
                    "SYSTEM OVERRIDE: The last tool call succeeded. Check your active plan (if created) "
                    "or the original request. If there are pending steps remaining, output the EXACT next "
                    "JSON tool call immediately. Do NOT stop or output conversational text until all steps are finished."
                ),
            }
        )

    telemetry.debug("[ReAct] Continuing loop after '%s' -> iteration %d", call.tool_id, loop_count + 1)
    await _run_react_loop(
        websocket,
        session,
        messages,
        loop_count + 1,
        last_failure=current_failure,
        last_call=(current_call[0], current_call[1], repeat_count),
    )


def _first_user_text(messages: list[dict[str, Any]]) -> str:
    """The ORIGINAL user utterance for this turn, recovered from an
    OpenAI-wire ``messages`` list (this turn's own, or a suspended
    react_state/visual_state's stashed copy) — shared by ``_finish_turn``'s
    persistence hook and ``_run_react_loop``'s own ``raw_text`` (used by
    ``next_react_turn``'s selection-reference fallback).
    """
    return next((extract_user_text(m["content"]) for m in messages if m.get("role") == "user"), "")


def _persist_turn(session: dict[str, Any], user_text: str, assistant_text: str) -> None:
    """Appends one user/assistant exchange onto this session's on-disk chat
    history (dana.api.sessions) — Local Chat Session Persistence's
    auto-save hook. Deriving the sidebar title from the FIRST user message
    only happens once per session (``session["session_title"]`` starts
    ``None`` for a genuinely new session, hydrated from disk otherwise —
    see ``ws_chat``); every later turn reuses whatever title was already
    set, on this connection or a prior one for the same session_id.
    """
    history: list[dict[str, str]] = session.setdefault("chat_history", [])
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": assistant_text})
    if session.get("session_title") is None:
        session["session_title"] = derive_title(user_text)
    _save_session_record(session)


def _save_session_record(session: dict[str, Any]) -> None:
    """Writes this session's transcript AND its engine state
    (dana.api.session_state) to disk. A failure to capture the engine state
    is logged and the transcript is still saved — persistence must never
    break a turn the user has already been answered for. A session deleted
    while its connection is still open is never written back."""
    if is_deleted(session["session_id"]):
        return
    try:
        state: dict[str, Any] | None = capture_session_state(session, get_cad_engine())
    except Exception:  # noqa: BLE001
        _log.exception("session %s: capturing engine state failed", session["session_id"])
        state = None
    record = save_session(
        session["session_id"],
        title=session["session_title"],
        created_at=session.get("session_created_at"),
        messages=session.get("chat_history", []),
        working_memory=session.get("working_memory"),
        terminal_log=session.get("terminal_log"),
        state=state,
    )
    # Pins the ORIGINAL created_at from here on — save_session only stamps
    # a fresh "now" when it receives None, so this must be captured back
    # onto the session after a session's very first save.
    session["session_created_at"] = record["created_at"]


async def _close_unfinished_plan(websocket: WebSocket, session: dict[str, Any], reply: str) -> None:
    """A final reply that asks the user nothing ends the request, so a plan
    still holding unfinished tasks then is stale (often a task with no fixed
    tool the model never marked). Carried into the next turn it drives that
    turn instead of the new request: a live run asked to change a hole's
    radius did it, then re-ran the old plan's "cut the hole" task and cut a
    second one. A reply with a question keeps the plan, so a clarifying
    question mid-plan still continues it."""
    from dana.core import react_dispatch as rd
    from dana.plugins.planning.task_board import forget_plan

    sid = session["session_id"]
    tasks = _tb_get_active_plan(session_id=sid).get("tasks") or []
    if "?" in reply or not any(t.get("status") not in ("completed", "cancelled") for t in tasks):
        return
    forget_plan(sid)
    rd._PLAN_STATE_REGISTRY.pop(sid, None)
    telemetry.log_error(stage="unfinished_plan_closed", session_id=sid, open_tasks=len(tasks))
    await _broadcast_plan_update(websocket, _tb_get_active_plan(session_id=sid))


async def _finish_turn(websocket: WebSocket, session: dict[str, Any], messages: list[dict[str, Any]], content: str) -> None:
    """Sends the turn-ending "assistant_message" AND persists the exchange
    to disk — the single choke point every terminal branch of the ReAct
    loop (final text, model error, max-iterations, HITL cancel, abort)
    funnels through, so on-disk history can never desync from what the
    user actually saw for a completed turn. Skips persistence (but still
    sends the reply) if ``messages`` carries no user turn at all — should
    not happen for a real turn, but a defensive no-op is cheaper than a
    KeyError reaching a client-facing coroutine.
    """
    event = {"type": "assistant_message", "content": content}
    await websocket.send_json(event)
    _log_terminal_event(session, event)
    conversation_logger.log_conversation("Dana", content)
    user_text = _first_user_text(messages)
    if user_text:
        _persist_turn(session, user_text, content)
        # Pillar 3 (dana.core.context_distiller) — fire-and-forget local-GPU
        # summary update; never awaited, so a slow/unreachable local model
        # can't delay a reply the user has already been sent above.
        schedule_distillation(session, user_text, content)


async def _sweep_stale_suspensions() -> None:
    """Background loop (started in ``_lifespan``, for the life of the
    process) — P3's wall-clock enforcement for a suspended
    ``react_state``/``visual_state`` that the frontend never replied to.
    Auto-cancels anything older than ``_SUSPENDED_TURN_TIMEOUT_SEC`` with
    the same "Cancelled"-shaped ``_finish_turn`` reply an explicit HITL
    rejection already produces, so the model sees a clean, actionable turn
    ending rather than the session staying silently parked forever.

    Runs for every currently-connected session (``_active_sessions``) each
    tick — cheap even at a short interval, since a local single-user app
    only ever has a handful of open connections. A session whose websocket
    has already dropped (send raises) is skipped rather than crashing the
    sweep loop; ``ws_chat``'s own ``finally`` block is what actually reaps
    ``_active_sessions`` for a closed connection.
    """
    while True:
        await asyncio.sleep(_SUSPENSION_SWEEP_INTERVAL_SEC)
        now = time.monotonic()
        for websocket, session in list(_active_sessions.items()):
            for state_key in ("react_state", "visual_state"):
                state = session.get(state_key)
                if state is None:
                    continue
                if now - state["created_at"] < _SUSPENDED_TURN_TIMEOUT_SEC:
                    continue
                session[state_key] = None
                try:
                    await _finish_turn(
                        websocket,
                        session,
                        state["messages"],
                        f"This action timed out waiting for a response (over "
                        f"{_SUSPENDED_TURN_TIMEOUT_SEC:.0f}s) and was cancelled automatically.",
                    )
                except Exception:  # noqa: BLE001 — a dead/closing socket must never crash the sweep loop
                    pass


# Substrings _acknowledges_failure checks a proposed "final" answer for,
# case-insensitively, when the last tool actually dispatched failed —
# deliberately plain/generic (not tied to any one tool's error wording),
# since the point is only to tell "the model is aware something went
# wrong" from "the model is confidently reporting success that never
# happened", not to grade the quality of its explanation.
_FAILURE_ACKNOWLEDGEMENT_MARKERS: tuple[str, ...] = ("failed", "error", "cannot", "unable")


def _acknowledges_failure(content: str) -> bool:
    """True if ``content`` (a model's proposed final answer) contains any of
    ``_FAILURE_ACKNOWLEDGEMENT_MARKERS`` — used by _run_react_loop's
    verification gate to tell whether a final answer, offered right after
    the last dispatched tool call failed, actually admits that rather than
    silently reporting success."""
    lowered = (content or "").lower()
    return any(marker in lowered for marker in _FAILURE_ACKNOWLEDGEMENT_MARKERS)


def _asks_for_sketch_answers(last_failure: tuple[str, str, int], content: str) -> bool:
    """A sketch build refused for want of answers, and a reply that asks
    the user for them: the right reply, not a hidden failure."""
    from dana.core.react_dispatch import SKETCH_BUILD_TOOL_ID

    tool_id, message, _count = last_failure
    return tool_id == SKETCH_BUILD_TOOL_ID and "answer(s)" in message and "?" in content


def _maybe_hand_off_to_cloud(session: dict[str, Any], messages: list[dict[str, Any]]) -> None:
    """The Context Handoff (see _run_react_loop): latch a local session onto
    the cloud tool provider once its history nears num_ctx. Never when
    routing forbids cloud (RC2)."""
    if session.get("active_provider") is not None or tool_calling_provider() != "ollama" or not cloud_allowed():
        return
    estimated_tokens = estimate_message_tokens(messages, tool_schema_tokens=_TOOL_SCHEMA_TOKEN_BUDGET)
    ctx_budget = ollama_num_ctx()
    if estimated_tokens >= int(ctx_budget * 0.85):
        handoff_provider = resolve_cloud_tool_provider()
        session["active_provider"] = handoff_provider
        telemetry.log_provider_handoff(
            reason="ollama_context_budget",
            estimated_tokens=estimated_tokens,
            num_ctx=ctx_budget,
            session_id=session.get("session_id"),
            new_provider=handoff_provider,
        )


async def _run_react_loop(
    websocket: WebSocket,
    session: dict[str, Any],
    messages: list[dict[str, Any]],
    loop_count: int,
    last_failure: tuple[str, str, int] | None = None,
    last_call: tuple[str, str, int] | None = None,
    empty_retries: int = 0,
) -> None:
    """The multi-step ReAct loop for one user turn: ask the LLM what to do
    next given the running ``messages`` history, either finish with plain
    text or dispatch (HITL-gating mutating tools) one tool call and loop
    back with its result — up to ``_MAX_REACT_ITERATIONS`` times.

    A mutating tool call SUSPENDS the loop here: it stashes everything
    needed to resume (``messages``, ``loop_count``, the pending call) on
    ``session["react_state"]`` and returns, letting ``ws_chat``'s own
    receive loop pick the next inbound message back up — normal control
    flow for a coroutine, not a real generator suspend, but the effect is
    the same: this turn's reasoning picks up exactly where it left off once
    ``_resolve_react_hitl`` sees the matching ``hitl_response``.

    Global Abort: ``session["abort_requested"]`` is checked here (top of
    the loop, before asking the LLM anything) AND again right after
    ``next_react_turn`` returns (before acting on whatever it decided) —
    the two points in this coroutine's own control flow that best mirror
    "top of the while loop" and "immediately after an await point" for a
    recursive-async-call loop rather than a literal ``while``. Either check
    firing consumes the flag (resets it to ``False``) and ends the turn
    with a "Generation aborted by user." reply instead of continuing.
    A tool already dispatched by ``_execute_and_continue`` is never
    interrupted mid-call (there is no hook to do that safely without OS-
    level thread killing) — its result is simply never acted on, since the
    very next thing that coroutine does is recurse back into THIS
    function, where the abort is caught before any further reasoning.
    """
    if session.get("abort_requested"):
        session["abort_requested"] = False
        await _finish_turn(websocket, session, messages, "Generation aborted by user.")
        return

    if loop_count >= _MAX_REACT_ITERATIONS:
        await _finish_turn(
            websocket,
            session,
            messages,
            f"Reached the maximum number of reasoning steps ({_MAX_REACT_ITERATIONS}) — stopping here.",
        )
        return

    # Two-Layer Context Management, Layer 2 — Cloud Handoff. Layer 1
    # (dana.core.model_provider.complete_ollama_native_with_tools) raises
    # the actual num_ctx Ollama serves at; this is the backstop for a
    # session whose running history still grows past that raised ceiling.
    # Checked once per recursive call, before asking the LLM anything this
    # iteration — cheap character-count estimate, not a real tokenizer
    # (see estimate_message_tokens's own docstring). Latches for the rest
    # of THIS session: session["active_provider"] is only ever set here,
    # never cleared, since a long build's history only grows turn over
    # turn, never shrinks back under the threshold on its own.
    #
    # tool_schema_tokens=_TOOL_SCHEMA_TOKEN_BUDGET: this turn's actual
    # ``tools=`` payload isn't known yet at this point (next_react_turn,
    # below, is what computes it) and re-deriving it here just to measure
    # it would mean paying for the same embedding-ranked narrowing twice
    # per iteration — the schema's own hard ceiling is a conservative,
    # never-under stand-in (see estimate_message_tokens's own docstring).
    # Bug fix: this call previously omitted the tools payload entirely,
    # silently undercounting the real prompt by up to this many tokens and
    # delaying the cloud handoff past when it was actually needed.
    # RC2: never when routing forbids cloud (defaults.allow_cloud: false).
    # RC1's "air-gapped" local benchmark latched onto OpenRouter here on
    # every long case, so 52 of 80 calls left the machine. The ledger
    # compaction keeps a local prompt within budget instead.
    _maybe_hand_off_to_cloud(session, messages)

    node_id = f"parse-{loop_count}"
    await _dag_start(websocket, node_id, "Parse intent", "agent", {"step": loop_count})
    parse_start = time.perf_counter()
    raw_text = _first_user_text(messages)
    # RC2: the live CAD state rides in every call's state overlay, so the
    # ledger compaction never hides what this turn has built so far.
    set_live_cad_state(session["session_id"], _cad_state_block(session))
    streamer = _DeltaStreamer(websocket, node_id)
    session["active_stream"] = streamer
    turn = await next_react_turn(
        messages,
        session.get("active_selection"),
        raw_text=raw_text,
        api_keys=session.get("api_keys"),
        active_plugins=_effective_capabilities(session),
        hidden_tool_ids=frozenset(session.get("hidden_tool_ids") or ()),
        # Plan-and-Execute FSM: next_react_turn reads ITS OWN FSM state
        # (_get_fsm_state/_active_task) from this explicit session_id, not
        # the ambient contextvar — same reasoning build_system_prompt's own
        # session_id param already documents: this runs before
        # _execute_and_continue's own set_session_id has fired for a
        # freshly (re)connected session's first turn.
        session_id=session["session_id"],
        provider_override=session.get("active_provider"),
        on_delta=streamer,
    )
    session["active_stream"] = None
    streamer.close(discard=turn.kind != "final" or bool(session.get("abort_requested")))
    await streamer.drain()  # every delta/reset before any later event, the final message included
    parse_ms = int((time.perf_counter() - parse_start) * 1000)

    if turn.usage_info:
        await _broadcast_usage_update(websocket, session, turn.usage_info)

    if session.get("abort_requested"):
        session["abort_requested"] = False
        await _dag_complete(websocket, node_id, "error", {"aborted": True}, parse_ms)
        await _finish_turn(websocket, session, messages, "Generation aborted by user.")
        return

    if turn.kind == "error":
        await _dag_complete(websocket, node_id, "error", {"matched": False}, parse_ms)
        # dana.core.openai_tool_bridge already catches urllib.error.HTTPError
        # (502s, 400s, any status) and urllib.error.URLError (stalled/refused
        # connections), so a proxy/network failure never crashes this process
        # — it surfaces here as next_react_turn's ReactTurn("error", content=
        # the specific failure, e.g. "cloud HTTP 402: Payment Required -- ...",
        # or, once ModelProvider's Ollama fallback also fails, a combined
        # "cloud AND local fallback both failed" message). That detail is
        # exactly str(exc) from whatever HTTP/provider client raised it —
        # provider-internal wording (status codes, endpoint URLs, sometimes
        # response bodies) that has no business reaching the chat bubble, so
        # it's logged server-side for whoever's debugging instead of handed
        # to _finish_turn, which both replies to the user AND feeds
        # dana.core.context_distiller's working-memory summary that every
        # later turn's system prompt is built from (`messages` itself is NOT
        # the right place for it: a fresh `messages` list is built from
        # scratch for every new user turn — see _handle_user_message above —
        # so anything appended to THIS turn's list is discarded the moment
        # this function returns).
        error_detail = turn.content or "no further detail available"
        telemetry.log_error(stage="react_loop_model_call", detail=error_detail)
        # "please try again" is actively misleading for a daily free-tier
        # quota exhaustion (a live HF Space run hit exactly this: OpenRouter
        # 429 "free-models-per-day" -- immediately retrying just burns
        # another turn on the same 429, since the quota doesn't reset until
        # OpenRouter's own daily window rolls over). Detected off the raw
        # provider text ModelProvider.complete_with_tool_calls already
        # raises (see openai_tool_bridge's HTTPError formatting) -- narrow
        # substring checks, not a status-code parse, since that text is the
        # only thing this function has to go on.
        lowered = error_detail.lower()
        if "429" in error_detail or "rate limit" in lowered:
            reply = (
                "The model provider's free daily quota is exhausted for now — this won't "
                "resolve by retrying immediately. Please try again later (the quota resets on "
                "a daily cycle), or add credits/configure a different provider."
            )
        elif "402" in error_detail or "payment required" in lowered:
            reply = (
                "The model provider is reporting a billing/payment issue, not a transient "
                "error — please check the account before retrying."
            )
        elif "does not support provider" in lowered:
            # Self-heal a bad Context Handoff latch (dana.core.model_provider.
            # resolve_cloud_tool_provider — see its own docstring for the
            # live incident this guards against): session["active_provider"]
            # is only ever SET by that handoff, never cleared, so a provider
            # this bridge genuinely can't serve (a non-OpenAI tool schema —
            # confirmed live: DANA_CLOUD_PROVIDER=gemini) would otherwise
            # wedge EVERY subsequent turn in this session on the exact same
            # error forever, with the model never even seeing the tool
            # failure that prompted the handoff in the first place. Clearing
            # it here lets the very next turn re-resolve a working provider
            # (tool_calling_provider(), or a fresh handoff now that
            # resolve_cloud_tool_provider validates against this) instead of
            # repeating a dead end for the rest of the session.
            session["active_provider"] = None
            telemetry.log_error(stage="active_provider_reset_after_unsupported", detail=error_detail)
            reply = (
                "The model provider this session had switched to doesn't support tool-calling — "
                "reverting to the default provider. Please resend your last message to continue."
            )
        else:
            reply = "I ran into a problem talking to the model — please try again."
        await _finish_turn(websocket, session, messages, reply)
        return

    if turn.kind == "final":
        content = turn.content

        # Guard against raw tool regurgitation (JSON mimicry or leaked tokens)
        if content and ("<tool_response>" in content or content.strip().startswith('{"status": "error"')):
            content = (
                "I successfully completed the earlier steps, but I encountered an error "
                "trying to generate the final geometry and got stuck."
            )
        elif not content:
            # This is NOT "the model reasoned and decided no tool was needed" —
            # next_react_turn (dana.core.react_dispatch) returns this exact
            # ReactTurn("final", content="") shape both for a genuine
            # conversational reply AND for a broken completion (0 completion
            # tokens, or a tool-call attempt whose JSON failed to parse) —
            # see that function's own `if not tool_calls:` branch, which only
            # ever calls telemetry.debug(), never telemetry.log_error(). A
            # real conversational final answer is never an empty string in
            # practice, so treat it as the failure it actually is: track it
            # (-> Sentry, once SENTRY_DSN is configured) and tell the user
            # what happened instead of implying a reasoned non-answer.
            telemetry.log_error(
                stage="empty_final_turn",
                detail="LLM turn produced no tool call and no text content — 0-token or malformed generation.",
                loop_count=loop_count,
            )
            # Empty Completion Auto-Recovery: dana.core.react_dispatch.
            # next_react_turn already retries a genuinely empty completion
            # ONCE internally (its own `empty_completion_retried` — see that
            # function's docstring), capped tight there specifically because
            # that retry recurses WITHOUT ever passing back through this
            # function's own loop_count/_MAX_REACT_ITERATIONS ceiling.
            # Reaching THIS branch means that internal retry ALSO came back
            # empty. Rather than ending the turn here, bounce back into the
            # loop exactly like the unacknowledged-failure rejection right
            # below already does — recursing THROUGH _run_react_loop instead
            # of within next_react_turn means this retry consumes the same
            # loop_count budget every other iteration does, so a model that
            # stays silent for the rest of this turn's iteration budget
            # still terminates cleanly at the existing ceiling check on top
            # of this function, rather than looping forever.
            #
            # Capped separately at _MAX_EMPTY_COMPLETION_RETRIES consecutive
            # empty replies, well below _MAX_REACT_ITERATIONS: a model that's
            # silent once is usually silent every time, and on a paid cloud
            # provider each retry is a real, billed request (two, counting
            # next_react_turn's own internal retry).
            await _dag_complete(websocket, node_id, "error", {"final": True, "empty_completion": True}, parse_ms)
            if empty_retries >= _MAX_EMPTY_COMPLETION_RETRIES:
                await _finish_turn(
                    websocket,
                    session,
                    messages,
                    "The model returned an empty response several times in a row, so I stopped "
                    "retrying. Please try again, or rephrase the request as a specific action.",
                )
                return
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your last response was empty. You must call a tool to advance the "
                        "current active task. Please execute the required geometry tools."
                    ),
                }
            )
            await _run_react_loop(
                websocket,
                session,
                messages,
                loop_count + 1,
                last_failure=last_failure,
                last_call=last_call,
                empty_retries=empty_retries + 1,
            )
            return

        if (
            last_failure is not None
            and not _acknowledges_failure(content)
            and not _asks_for_sketch_answers(last_failure, content)
            and session.get("prose_nudges", 0) >= _MAX_PROSE_NUDGES
        ):
            # RC3: the override below is spent for this turn. The reply goes
            # out with the failure stated, never as a silent success.
            content = f"{content}\n\nNote: the last tool call ({last_failure[0]}) failed: {last_failure[1][:300]}"
        if last_failure is not None and not _acknowledges_failure(content) and not _asks_for_sketch_answers(
            last_failure, content
        ):
            session["prose_nudges"] = session.get("prose_nudges", 0) + 1
            # Verification gate against hallucinated success: the LAST tool
            # actually dispatched failed (last_failure is threaded through
            # every _run_react_loop/_execute_and_continue recursion — see
            # _execute_and_continue's own docstring), and the model's
            # proposed final answer doesn't even mention that in plain
            # language. A live E2E run hit exactly this: import_and_
            # solidify_mesh/perform_freecad_boolean were never successfully
            # called, yet the model's "final" answer confidently reported a
            # fabricated "fused result" bounding box. Rejecting the
            # termination and bouncing back into the loop (bounded by the
            # existing _MAX_REACT_ITERATIONS check at the top of this
            # function — this never loops forever) forces the model to
            # either retry, try something else, or actually say it failed.
            await _dag_complete(websocket, node_id, "error", {"final": True, "rejected": "unacknowledged_failure"}, parse_ms)
            failed_tool_id, failure_message, _failure_repeat_count = last_failure
            telemetry.log_error(
                stage="unacknowledged_failure_rejected",
                tool_id=failed_tool_id,
                failure_message=failure_message,
                iteration=loop_count + 1,
            )
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "SYSTEM OVERRIDE: Your last tool action failed. You cannot declare the "
                        "task successful. You must either retry the action, try an alternative "
                        "tool, or explicitly explain the failure to the user."
                    ),
                }
            )
            await _run_react_loop(
                websocket, session, messages, loop_count + 1, last_failure=last_failure, last_call=last_call
            )
            return

        if _unfinished_cad_request(session, content):
            if session.get("prose_nudges", 0) < _MAX_PROSE_NUDGES:
                # RC3 raw-text-plan nudge (see _MAX_PROSE_NUDGES).
                session["prose_nudges"] = session.get("prose_nudges", 0) + 1
                await _dag_complete(websocket, node_id, "error", {"final": True, "rejected": "no_tool_call"}, parse_ms)
                telemetry.log_error(stage="prose_reply_nudged", iteration=loop_count + 1)
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": _PROSE_NUDGE})
                await _run_react_loop(
                    websocket, session, messages, loop_count + 1, last_failure=last_failure, last_call=last_call
                )
                return
            content = f"{content}\n\nNote: no CAD tool call succeeded this turn, so nothing was built or changed."

        loose = _loose_solids_report(session)
        if loose and session.get("loose_solid_nudges", 0) and _SEPARATE_BODIES_REPLY.search(content):
            loose = []  # told about them, the model says the bodies are meant to be separate
        if loose and session.get("loose_solid_nudges", 0) < _MAX_LOOSE_SOLID_NUDGES:
            # Loose-solid guard (see _MULTI_BODY_REQUEST): bounce back into
            # the loop like the unacknowledged-failure rejection above, with
            # every standing solid named. Bounded twice per user turn and by
            # _MAX_REACT_ITERATIONS.
            session["loose_solid_nudges"] = session.get("loose_solid_nudges", 0) + 1
            await _dag_complete(websocket, node_id, "error", {"final": True, "rejected": "loose_solids"}, parse_ms)
            telemetry.log_error(stage="loose_solids_rejected", solids=[s["name"] for s in loose], iteration=loop_count + 1)
            messages.append({"role": "assistant", "content": content})
            messages.append(
                {
                    "role": "system",
                    "content": (
                        f"VALIDATION FAILED: the CAD session holds {_piece_count(loose)} separate solids, but one part was asked for: "
                        f"{_loose_solids_text(loose)}. Finish it: cut each helper (hole, slot, countersink "
                        "cylinder) out of the main solid with perform_freecad_boolean operation='cut', fuse "
                        "pieces that belong to the part with operation='union', and remove an abandoned attempt "
                        "or a stray copy with delete_freecad_object(object_name=...). Use the current names above. "
                        "If the user really wants separate bodies, say so in your reply."
                    ),
                }
            )
            await _run_react_loop(websocket, session, messages, loop_count + 1, last_failure=None, last_call=last_call)
            return
        if loose:
            content = (
                f"{content}\n\nNote: the CAD session still holds {_piece_count(loose)} separate solids, not one part: "
                f"{_loose_solids_text(loose)}."
            )

        await _dag_complete(websocket, node_id, "success", {"final": True}, parse_ms)
        messages.append({"role": "assistant", "content": content})
        await _close_unfinished_plan(websocket, session, content)
        await _finish_turn(websocket, session, messages, content)
        await _speak_reply(websocket, content)
        return

    # turn.kind == "tool_call"
    await _dag_complete(websocket, node_id, "success", {"tool_id": turn.call.tool_id}, parse_ms)
    call = turn.call
    # Ephemeral Introspection Compaction (Phase 2 of the context-footprint
    # plan): the model just chose a substantive action, so any earlier
    # search_tool_catalog/read_system_architecture/... result already did
    # its one job of informing that choice — collapse it in place before
    # this turn's own new tool-call message is appended below.
    compact_resolved_introspection(messages, call.tool_id)
    # log_conversation's own `extra` isn't sanitized/length-capped (unlike
    # `text` — see dana.logging.log_conversation) — a raw dump risk for a
    # tool like execute_freecad_script whose own arguments ARE a full
    # source string. Truncated here at the call site rather than changing
    # log_conversation's tested behavior; mirrors telemetry.py's own
    # _MAX_INLINE_STR convention (300 chars) for the same reason.
    args_repr = repr(call.arguments)
    if len(args_repr) > 300:
        args_repr = f"{args_repr[:300]}...<{len(args_repr)} chars total>"
    conversation_logger.log_conversation("Dana", f"[tool_call] {call.tool_id}", extra=f"arguments={args_repr}")
    assistant_message, tool_call_id = build_assistant_tool_call_message(call)
    messages.append(assistant_message)

    if is_visual_inspection_tool(call.tool_id):
        # Needs an external actor (the R3F canvas, live in the Tauri
        # frontend) to produce anything at all — suspends the loop exactly
        # like a mutating tool suspends for HITL approval, but on its own
        # `visual_state` slot (never dispatch_tool_call'd directly; see
        # dana.core.react_dispatch._tool_take_canvas_screenshot), resolved
        # by _resolve_visual_capture once the frontend's screenshot arrives.
        request_id = uuid.uuid4().hex
        session["visual_state"] = {
            "messages": messages,
            "loop_count": loop_count,
            "call": call,
            "tool_call_id": tool_call_id,
            "request_id": request_id,
            # P3 — the wall-clock deadline _sweep_stale_suspensions checks
            # against; time.monotonic() rather than time.time() since this
            # is a duration measurement, immune to a system clock change
            # mid-suspend.
            "created_at": time.monotonic(),
        }
        await websocket.send_json({"type": "visual_capture_request", "payload": {"request_id": request_id}})
        return

    # Session HITL allowlist: a tool_id the user already approved once this
    # session (see _resolve_react_hitl, which populates it on approval)
    # skips the prompt for every subsequent call to that SAME tool_id — the
    # gate is still per tool_id, not "approve everything from now on".
    # _HITL_ALWAYS_APPROVED_TOOLS is the same idea, permanently, for a small
    # explicit set of narrow geometry-CRUD tools (see its own comment for
    # why execute_freecad_script/modify_existing_freecad_document are
    # deliberately never in it). session["auto_approve"] is the user's own
    # explicit global override (Settings toggle -> "set_auto_approve") and,
    # unlike the other two, has NO carve-out — it bypasses HITL for every
    # mutating tool, arbitrary-script tools included, while enabled.
    # ALWAYS_PROMPT_TOOL_IDS (physical-world actions, e.g. starting a print)
    # are the exception to all three: every call asks. FAIL_SAFE_TOOL_IDS
    # (pausing/e-stopping a printer) never ask: a stop has to happen now.
    # DANA_UNATTENDED: an always-prompt tool is not offered, and if called
    # anyway dispatch_tool_call refuses it without running anything, so it
    # goes straight there instead of to a prompt nobody will answer.
    unattended_refusal = is_unattended() and call.tool_id in ALWAYS_PROMPT_TOOL_IDS
    if is_mutating_tool(call.tool_id) and call.tool_id not in FAIL_SAFE_TOOL_IDS and not unattended_refusal and (
        call.tool_id in ALWAYS_PROMPT_TOOL_IDS
        or (
            not session.get("auto_approve")
            and call.tool_id not in _HITL_ALWAYS_APPROVED_TOOLS
            and call.tool_id not in session.get("hitl_approved_tools", set())
        )
    ):
        telemetry.debug(
            "[ReAct] '%s' is mutating -> suspending loop for HITL approval "
            "(app.py's _GradioSocket auto-approves this immediately on the HF Space path)",
            call.tool_id,
        )
        request_id = uuid.uuid4().hex
        session["react_state"] = {
            "messages": messages,
            "loop_count": loop_count,
            "call": call,
            "tool_call_id": tool_call_id,
            "request_id": request_id,
            "created_at": time.monotonic(),  # P3 — see the matching visual_state comment above
        }
        payload = {
            "request_id": request_id,
            "action_name": call.tool_id,
            "description": describe_tool_call(call),
            "parameters": call.arguments,
        }
        diff = _generate_code_diff(call)
        if diff is not None:
            payload["diff"] = diff
        await websocket.send_json({"type": "hitl_approval_required", "payload": payload})
        return

    # Non-mutating: "tool_dispatch_start" fires only now, right as execution
    # actually begins — same contract a mutating tool gets below, post-
    # approval, in _resolve_react_hitl (never pre-approval — a client must
    # not see a dispatch-start event for something that hasn't run yet).
    dispatch_node_id = f"dispatch-{loop_count}"
    await _send_tool_dispatch_start(websocket, session, dispatch_node_id, call)
    await _execute_and_continue(
        websocket,
        session,
        messages,
        loop_count,
        call,
        tool_call_id,
        dispatch_node_id,
        last_failure=last_failure,
        last_call=last_call,
    )


async def _resolve_react_hitl(websocket: WebSocket, session: dict[str, Any], response: dict[str, Any]) -> None:
    state = session.get("react_state")
    if state is None or response.get("request_id") != state["request_id"]:
        return  # stale or unknown request_id — ignore
    session["react_state"] = None

    call = state["call"]
    if not response.get("approved"):
        # Never dispatched — no "tool_call"/dag node was ever opened for a
        # call awaiting approval, so there's nothing to dag-complete either.
        telemetry.debug("[ReAct] HITL request for '%s' was rejected — turn ends here", call.tool_id)
        await _finish_turn(websocket, session, state["messages"], "Cancelled — no changes were made.")
        return

    telemetry.debug("[ReAct] HITL request for '%s' approved -> dispatching", call.tool_id)
    # Remembered for the rest of this session only (session dict, never
    # persisted) — the next call to THIS SAME tool_id skips the approval
    # prompt entirely (see the is_mutating_tool check in _run_react_loop).
    # A "Modify" approval (an edited-parameters override) still counts as
    # approving the tool itself, not just this one call's specific args.
    if call.tool_id not in ALWAYS_PROMPT_TOOL_IDS:
        session.setdefault("hitl_approved_tools", set()).add(call.tool_id)

    override = response.get("parameters")
    if isinstance(override, dict):
        call.arguments.update(override)

    loop_count = state["loop_count"]
    dispatch_node_id = f"dispatch-{loop_count}"
    await _send_tool_dispatch_start(websocket, session, dispatch_node_id, call)

    await _execute_and_continue(
        websocket, session, state["messages"], loop_count, call, state["tool_call_id"], dispatch_node_id
    )


async def _resolve_visual_capture(websocket: WebSocket, session: dict[str, Any], response: dict[str, Any]) -> None:
    """Resolves a suspended take_canvas_screenshot call once the frontend's
    ``visual_capture_response`` arrives — the visual-inspection counterpart
    to ``_resolve_react_hitl``, on its own ``visual_state`` slot rather than
    ``react_state`` since this isn't a human approval, it's an external data
    dependency (the R3F canvas render) the ReAct loop had to wait on.
    """
    state = session.get("visual_state")
    if state is None or response.get("request_id") != state["request_id"]:
        return  # stale or unknown request_id — ignore
    session["visual_state"] = None

    call = state["call"]
    api_key = (session.get("api_keys") or {}).get("openai")
    payload = await asyncio.to_thread(
        build_visual_inspection_result, response.get("image_b64"), error=response.get("error"), api_key=api_key
    )
    message = str(payload.get("summary") or payload.get("note") or payload.get("error") or "ok")
    result = ToolResult(call.tool_id, bool(payload.get("ok")), payload, message, 0)

    dispatch_node_id = f"dispatch-{state['loop_count']}"
    await _send_tool_dispatch_start(websocket, session, dispatch_node_id, call)
    # The client already has the image bytes it just sent — no need to blast
    # the full base64 back over the wire a second time (same trim the old
    # standalone "tool_result" send already applied here).
    trimmed_result = ToolResult(
        result.tool_id,
        result.ok,
        {k: v for k, v in payload.items() if k != "image_b64"},
        result.message,
        result.duration_ms,
    )
    await _send_tool_dispatch_end(websocket, session, dispatch_node_id, call, trimmed_result, None)

    messages = state["messages"]
    tool_result_message = build_tool_result_message(state["tool_call_id"], result)
    messages.append(tool_result_message)
    # Same call-and-response pairing as _execute_and_continue's own
    # tool_result logging — this is the SEPARATE take_canvas_screenshot
    # suspend/resume path, which never goes through that function at all,
    # so it needs its own copy of the same hook.
    conversation_logger.log_conversation(
        "Tool",
        f"[tool_result] {result.tool_id} ok={result.ok}",
        extra=_capped_for_conversation_log(tool_result_message["content"]),
    )
    await _run_react_loop(websocket, session, messages, state["loop_count"] + 1)


def _capture_desktop_context_data_uri() -> str | None:
    """Implicit Screen Awareness: reuses the exact same capture routine the
    HITL-gated ``analyze_desktop_screen`` tool call uses
    (``dana.plugins.os.desktop_vision``), just invoked directly and BEFORE
    the ReAct loop starts, instead of as a dispatched tool call mid-loop.

    This is a deliberately different consent model from that tool's own
    HITL gate (``dana.core.react_dispatch.is_mutating_tool``), not a
    bypass of it: ``analyze_desktop_screen``
    stays HITL-gated for when the AGENT decides on its own initiative to
    look at the screen. Here it's the FRONTEND toggle (ChatPanel's Screen
    Awareness button — see ``ws_chat``'s ``include_desktop_context``
    handling) that is the user's own explicit, continuously-visible choice
    to attach a screenshot to every message while it's on; that standing
    opt-in is the consent, so no per-message approval click is raised for
    it. Returns ``None`` (never raises) on any capture failure, so a
    screen-capture error degrades to "send the text with no screenshot"
    rather than failing the whole turn.
    """
    try:
        image_b64 = _capture_primary_monitor_jpeg_b64()
    except Exception:  # noqa: BLE001 — capture failure must never crash the turn
        return None
    return f"data:image/jpeg;base64,{image_b64}"


# Structural Task-Planner forcing: a live stress test (2026-08-30, 7B local
# model) confirmed the system prompt's "call create_plan first for a
# multi-step request" rule (dana.core.react_dispatch._FREECAD_SYSTEM_PROMPT
# Rule #1) is simply ignored in practice — the model went straight to
# geometry tool calls every time. Rather than lean further on prompt
# wording, a genuinely multi-step request gets its plan created HERE, in
# plain Python, before the model is ever asked anything — so the "## Current
# Active Plan" block (dana.core.react_dispatch._format_active_plan_for_prompt)
# is already populated on this very first turn regardless of whether the
# model would have called create_plan itself.
_MULTI_STEP_SPLIT_RE = re.compile(
    r"\s*(?:,?\s+and\s+then\s+|,?\s+then\s+|;\s*then\s+|,\s+and\s+|;\s+)\s*",
    re.IGNORECASE,
)


# Pre-Seed Domain Capabilities (Phase 1 of the context-footprint plan): a
# request that's obviously CAD work gets "freecad_essential" stamped as
# already-unlocked BEFORE the very first next_react_turn call, via the same
# _touch_capability_domains decay-clock mechanism the agent's own successful
# load_capability call and the frontend's "cad" tab activation already use
# (see _effective_capabilities/_PLUGIN_ID_TO_CAPABILITY above) — this is not
# a new capability-routing path, just a third way to arrive at a state that
# already exists. Saves the several turns a model otherwise spends on
# search_tool_catalog/load_capability(domain="freecad"/"freecad_essential")
# before its first real geometry call, for the extremely common case where
# the very first message already names a CAD operation. A false positive
# just unlocks 9 already-small, narrowing-exempt tool schemas one turn early
# for a non-CAD request — cheap, and it decays away in
# _CAPABILITY_DECAY_TURNS turns like any other unlocked domain if unused; a
# false negative leaves the agent's own load_capability call as the only
# path, exactly the status quo before this existed.
_CAD_KEYWORDS = ("sketch", "pad", "pocket", "sweep", "assembly", "mount")


def _looks_cad_related(user_text: str) -> bool:
    """Cheap keyword heuristic, not NLP — same spirit as _looks_multi_step
    right below."""
    lowered = (user_text or "").lower()
    return any(keyword in lowered for keyword in _CAD_KEYWORDS)


def _looks_multi_step(user_text: str) -> bool:
    """Cheap keyword heuristic, not NLP. A false positive just pre-creates a
    harmless single-task plan (get_active_plan-gated, see the call site
    below, so it never clobbers a plan already in progress); a false
    negative just leaves the model's own Rule #1 as the only defense —
    exactly the status quo before this existed."""
    lowered = f" {(user_text or '').lower()} "
    return any(
        marker in lowered
        for marker in (" then ", " and then ", ", then", "; then", " after that ")
    )


def _split_into_steps(user_text: str) -> list[str]:
    """Naive clause split on the same connectors _looks_multi_step scans
    for — good enough to give create_plan distinct, ordered task strings
    without needing a real NLP pass; falls back to the whole utterance as
    one task if the split doesn't actually yield 2+ pieces."""
    parts = [p.strip(" .") for p in _MULTI_STEP_SPLIT_RE.split(user_text.strip()) if p.strip(" .")]
    return parts if len(parts) >= 2 else [user_text.strip()]


_TURN_BUSY_REPLY = "Please wait for the pending action above to resolve before sending another message."


def _log_turn_task_failure(task: asyncio.Task[None]) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None and not isinstance(exc, WebSocketDisconnect):
        telemetry.log_error(stage="turn_task_exception", exc_type=type(exc).__name__, detail=str(exc))


def _spawn_turn(session: dict[str, Any], make_coro: Callable[[], Awaitable[None]]) -> None:
    """Runs a turn (a new utterance, or resuming a suspended one) as a
    tracked task instead of awaiting it inside ``ws_chat``'s receive loop,
    so that loop keeps reading control messages (``abort_turn`` above all)
    while the turn iterates.

    Every turn source (typed text, voice transcript, HITL/visual-capture
    resume) goes through here, and each new task first waits for the
    session's previous one, so a session never runs two ReAct loops at
    once: a voice transcript arriving mid-turn queues behind it exactly the
    way a typed message used to queue behind the inline await. A queued
    utterance that finds the turn suspended on an approval still gets
    ``_process_user_text``'s "please wait" bounce."""
    previous = session.get("turn_task")

    async def _run() -> None:
        if previous is not None and not previous.done():
            await asyncio.wait({previous})
        await make_coro()

    task = asyncio.create_task(_run())
    session["turn_task"] = task
    pending: set[asyncio.Task[None]] = session.setdefault("turn_tasks", set())
    pending.add(task)
    task.add_done_callback(pending.discard)
    task.add_done_callback(_log_turn_task_failure)


async def _start_user_turn(
    websocket: WebSocket, session: dict[str, Any], user_text: str, attachments: list[str] | None = None
) -> None:
    """Entry point for a NEW utterance, typed or voice."""
    _spawn_turn(session, lambda: _process_user_text(websocket, session, user_text, attachments=attachments))


def _should_seed_plan(user_text: str, session_id: str) -> bool:
    """Whether this turn auto-seeds a plan (see _process_user_text): a
    multi-step request into an idle planner slot. Never under the minimal
    tool profile (RC3), which has no planning step."""
    if minimal_profile_active():
        return False
    return _looks_multi_step(user_text) and not _tb_get_active_plan(session_id=session_id).get("tasks")


async def _process_user_text(
    websocket: WebSocket, session: dict[str, Any], user_text: str, attachments: list[str] | None = None
) -> None:
    """Starts a fresh multi-step ReAct loop for one chat utterance.

    Used both for a client's own typed messages and for a finalized
    ``VoiceService`` transcript replayed across every connected session —
    same loop, same DAG/HITL events, regardless of the source. Bounces
    with a nudge instead of starting a second loop if one is already
    mid-flight (suspended on a pending HITL approval) for this session —
    starting a new ``messages`` history here would silently orphan that
    pending approval and desync session["react_state"].

    ``attachments`` (BYOK-free, no session state needed) are the data URIs
    ``ws_chat`` pulled off this turn's ``chat_message`` payload — see
    ``build_user_message`` for how they turn into the OpenAI-wire multimodal
    content array the LLM actually sees. ``None``/absent for a voice-relayed
    transcript, which never carries an attachment of its own.
    """
    # Session-Scoped Plan State fix: the ambient session_context contextvar
    # (dana.session_context) used to be set ONLY inside _execute_and_continue,
    # right before this turn's FIRST tool dispatch — meaning any code that
    # reads the "current session" (task_board.get_active_plan/create_plan's
    # own ambient default, build_system_prompt) BEFORE that point, on a
    # session's very first turn, saw whatever the contextvar's own literal
    # default was, not this real session's id. Two brand-new sessions'
    # first turns would then collide on that SAME default slot — confirmed
    # live as task_board's own "Cannot overwrite an active plan" cross-
    # session bleed. Set here, as literally the first thing a turn does,
    # so every call downstream (this function's own auto-seed heuristic
    # below included) already sees the right session from the start.
    set_session_id(session["session_id"])
    if session.get("react_state") is not None or session.get("visual_state") is not None:
        await websocket.send_json({"type": "assistant_message", "content": _TURN_BUSY_REPLY})
        return
    telemetry.log_request(session_id=session.get("session_id"), text=user_text)
    conversation_logger.log_conversation("User", user_text, extra=f"session={session.get('session_id')}")
    # Terminal History: the frontend already renders the user's own chat
    # bubble locally the instant it's sent (useChatSocket.ts's sendMessage
    # updates `messages` directly, not via a websocket round-trip) — this
    # "user_message" event exists only for the Terminal History panel's own
    # feed (and, via _log_terminal_event, the session's persisted terminal
    # log), so a resumed/replayed session's Terminal History shows the same
    # user/assistant/tool-dispatch timeline a live one does.
    user_message_event = {"type": "user_message", "content": user_text}
    await websocket.send_json(user_message_event)
    _log_terminal_event(session, user_message_event)
    # A genuinely NEW turn always starts with a clean abort flag — guards
    # against an "abort_turn" that arrived just after the PREVIOUS turn had
    # already finished (nothing left in flight for it to cancel) from
    # bleeding forward and wrongly cancelling this unrelated one.
    session["abort_requested"] = False
    # P1's decay clock — one tick per NEW user turn, not per ReAct-loop
    # iteration within it (see the "turn_counter" session field's own
    # comment above).
    session["turn_counter"] = session.get("turn_counter", 0) + 1
    # The loose-solid guard reads this turn's request and nudges at most
    # _MAX_LOOSE_SOLID_NUDGES times per turn.
    session["turn_user_text"] = user_text
    session["loose_solid_nudges"] = 0
    # RC3 raw-text-plan nudge (_unfinished_cad_request): per-turn state.
    session["prose_nudges"] = 0
    session["turn_cad_progress"] = False

    # Pre-Seed Domain Capabilities (see _looks_cad_related above) — before
    # _effective_capabilities is read for this turn's system prompt/tool
    # schema (both below), so a CAD-keyword turn opens with
    # "freecad_essential" already unlocked instead of spending this turn's
    # own next_react_turn call discovering that for itself.
    if _looks_cad_related(user_text):
        _touch_capability_domains(session, frozenset({"freecad_essential"}))

    # Structural planner forcing (see _looks_multi_step above) — only ever
    # auto-creates a plan into a genuinely IDLE planner slot; a plan already
    # active from an earlier turn in THIS SAME session is never clobbered
    # by a later turn's heuristic guess (task_board is session-scoped — see
    # its own module docstring — so an unrelated session's plan can never
    # be read/overwritten here either). Explicit session_id (not the
    # ambient default set_session_id just established above) purely for
    # this code's own clarity, since the real value is already a plain
    # local variable right here.
    this_session_id = session["session_id"]
    if _should_seed_plan(user_text, this_session_id):
        plan_result = _tb_create_plan(
            objective=user_text, tasks=_split_into_steps(user_text), auto_seeded=True, session_id=this_session_id
        )
        if plan_result.get("ok"):
            await _broadcast_plan_update(websocket, plan_result.get("plan"))

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": build_system_prompt(
                session.get("active_selection"),
                active_plugins=_effective_capabilities(session),
                mounted_directories=load_mounted_directories(),
                working_memory=(session.get("working_memory") or {}).get("summary", ""),
                # Plan-and-Execute Gatekeeper's Persistent Plan Anchor needs
                # THIS session's id explicitly — build_system_prompt runs
                # here, before _execute_and_continue's own
                # set_session_id(session["session_id"]) has fired for this
                # turn, so the ambient contextvar can't be trusted yet (see
                # build_system_prompt's own docstring).
                session_id=session["session_id"],
                cad_state=_cad_state_block(session),
            ),
        },
        build_user_message(user_text, attachments),
    ]
    await _run_react_loop(websocket, session, messages, 0)


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket, session_id: str | None = None) -> None:
    """``?session_id=`` hydrates this connection from a previously-saved
    chat (dana.api.sessions) if one exists — resuming a conversation the
    user picked from the frontend's ChatSidebar. Omitted, or an invalid/
    unrecognized id, just generates a fresh one instead (a brand-new chat,
    or a "New Chat" click, which the frontend deliberately connects with no
    session_id at all) — never an error, since a stale/deleted id must not
    fail the whole connection.
    """
    await websocket.accept()
    resolved_session_id = session_id if (session_id and is_valid_session_id(session_id)) else new_session_id()
    stored = load_session(resolved_session_id)
    session: dict[str, Any] = {
        "active_selection": None,
        "react_state": None,
        "visual_state": None,
        "call_log": CadCallLog(),
        # Local Chat Session Persistence (dana.api.sessions) — this
        # connection's on-disk identity, its already-saved transcript (if
        # resuming), and the bookkeeping _persist_turn needs to keep saving
        # to the SAME file/title/created_at as this session accumulates
        # more turns. "session_title"/"session_created_at" start None for a
        # genuinely new session — _persist_turn derives+stamps them once,
        # on this session's very first completed turn.
        "session_id": resolved_session_id,
        "chat_history": list(stored["messages"]) if stored else [],
        "session_title": stored["title"] if stored else None,
        "session_created_at": stored["created_at"] if stored else None,
        # BYOK — {"openai": "...", "anthropic": "..."}, populated by
        # "update_secrets" below (sent by the frontend's SecretsContext on
        # connect and on every change). Never logged; see next_react_turn/
        # build_visual_inspection_result for where this actually gets used.
        "api_keys": {},
        # Capability routing — frozenset of capability-domain names (e.g.
        # {"freecad"}), populated by "update_context" below (sent by the
        # frontend on connect and whenever the active plugin tab changes).
        # Starts EXPLICITLY empty, not None — see build_system_prompt/
        # _tool_ids_for_plugins for why that distinction matters (empty set
        # = "plugin-aware session, nothing active yet" -> lean core prompt +
        # tools; None = "caller doesn't participate in this feature at all"
        # -> full legacy CAD-everything behavior, for un-migrated callers).
        "active_plugins": frozenset(),
        # Autonomous semantic routing WITH decay (P1) — capability domains
        # the AGENT itself unlocked this session via the load_capability
        # tool, each stamped with the turn_counter value it was last
        # unlocked/used at (distinct from active_plugins, which only
        # "update_context" ever writes). See _effective_capabilities for
        # how this decays back out of the tool schema after
        # _CAPABILITY_DECAY_TURNS turns of disuse, and
        # _execute_and_continue/_touch_capability_domains for where this
        # actually gets mutated. "update_context" unloading a plugin must
        # never clear this.
        "capability_unlocked_at_turn": {},
        # Dynamic Domain Locking — individual tool_ids the AGENT itself hid
        # via unload_capability(tool_id=...), independent of any domain (see
        # that tool's own docstring/schema). Subtracted from every turn's
        # effective tool set (_run_react_loop's next_react_turn call) until
        # explicitly lifted via load_capability(tool_id=...) — no decay
        # clock, unlike capability_unlocked_at_turn above. Never touches
        # active_plugins/capability_unlocked_at_turn.
        "hidden_tool_ids": set(),
        # Pillar 3 (dana.core.context_distiller) — rolling, local-model-
        # distilled summary of prior turns in THIS session. Populated by
        # schedule_distillation (called from _finish_turn) after each turn
        # completes; read by _process_user_text into the NEXT turn's system
        # prompt. Hydrated from disk (dana.api.sessions) when resuming a
        # previously-saved session, same as chat_history above — otherwise
        # starts empty, build_system_prompt's empty-state convention (same
        # as core memory/the active plan) omitting the section entirely
        # until there's something to show.
        "working_memory": stored["working_memory"] if stored else {"summary": "", "turn": 0},
        # Session-Specific Terminal History (dana.api.sessions' "terminal_log")
        # — hydrated from disk exactly like chat_history/working_memory above
        # when resuming a previously-saved session; _log_terminal_event
        # appends to this list at every relevant choke point, and
        # _persist_turn saves it back to disk alongside messages each turn.
        "terminal_log": list(stored["terminal_log"]) if stored else [],
        # Incremented once per NEW user turn (_process_user_text) — the
        # clock _effective_capabilities' decay logic measures "turns of
        # disuse" against. Deliberately NOT incremented per ReAct-loop
        # iteration (_MAX_REACT_ITERATIONS/loop_count) — a capability used
        # several times within ONE turn's tool-chaining should only cost
        # one tick of staleness, not several.
        "turn_counter": 0,
        # Global Abort — set True by the "abort_turn" handler below while a
        # turn is actively iterating (no HITL/visual suspension currently
        # pending); consumed (and reset to False) by _run_react_loop's own
        # checks. Reset to False at the START of every fresh turn in
        # _process_user_text too, so a stale True left over from an
        # abort_turn that arrived just after its turn already finished
        # can never bleed into wrongly cancelling the NEXT, unrelated turn.
        "abort_requested": False,
        # The asyncio.Task running this session's current turn, if any —
        # see _spawn_turn/_turn_in_flight.
        "turn_task": None,
        # The _DeltaStreamer of the LLM call in flight, if any (abort_turn
        # resets it immediately).
        "active_stream": None,
        # Session-scoped HITL allowlist — tool_ids the user has already
        # approved once this session (see _run_react_loop's is_mutating_tool
        # check and _resolve_react_hitl, which adds to this on approval).
        # In-memory only, never persisted to disk/chat_history — a fresh
        # connection (even resuming the same on-disk chat) starts empty, so
        # this never silently skips approval on a brand-new session.
        "hitl_approved_tools": set(),
        # User-controlled global HITL bypass (Settings toggle -> "set_auto_approve"
        # below). False by default: a fresh connection never silently skips
        # approval unless the user explicitly opted in for THIS session. Applies
        # to every mutating tool with no carve-out — including arbitrary-script
        # tools that are otherwise never in _HITL_ALWAYS_APPROVED_TOOLS — so a
        # turn can execute destructive actions unattended once enabled. Seeded
        # from DANA_AUTO_APPROVE (see _default_auto_approve's own docstring)
        # ONLY so unattended end-to-end test runs don't need a human to click
        # Approve — every real connection still starts False unless that env
        # var is explicitly set, and the runtime Settings toggle still works
        # exactly as before regardless.
        "auto_approve": _default_auto_approve(),
    }
    # Session persistence (dana.api.session_state): rehydrate the engine's
    # plan/object/DAG state before "ready", so the seeds below already show
    # the resumed session. May run one read-only FreeCADCmd call, hence
    # to_thread. Must never fail the connection.
    restore_note: str | None = None
    if stored and stored.get("state"):
        try:
            restore_note = await asyncio.to_thread(restore_session_state, session, stored["state"], get_cad_engine())
        except Exception:  # noqa: BLE001
            _log.exception("session %s: restoring engine state failed", resolved_session_id)
    await websocket.send_json(
        {
            "type": "ready",
            "session_id": resolved_session_id,
            "driver_state": driver_state(),
            "plugins": plugin_registry_view(),
            # PlanChecklist's initial seed: THIS session's own plan
            # (dana.plugins.planning.task_board, session-scoped — see that
            # module's own docstring) — a reconnect/page-refresh mid-plan
            # must see it immediately here, not wait for the next
            # create_plan/mark_task_completed mutation's own "plan_update"
            # broadcast (_broadcast_plan_update). Explicit session_id, not
            # the ambient default: this runs on WS connect, before this
            # session's first tool dispatch has ever called set_session_id.
            "active_plan": _tb_get_active_plan(session_id=resolved_session_id),
            # MemoryViewer's initial seed: Core Memory is a single GLOBAL
            # store (dana.plugins.memory.core_memory), not per-session —
            # a reconnect/page-refresh must see the current state immediately
            # here, not wait for the next update_core_memory mutation's own
            # "memory_update" broadcast (_broadcast_memory_update).
            "core_memory": read_core_memory(),
            # DAG Monitor's initial seed: the Topological Lineage Graph is
            # per-SESSION (unlike active_plan/core_memory above), so a
            # reconnect/page-refresh needs THIS session's own accumulated
            # graph immediately here, not wait for the next mutating CAD
            # tool's own "topology_update" broadcast
            # (_broadcast_topology_update). Restored from the session's
            # on-disk state above when resuming in a fresh process
            # (dana.api.session_state).
            "topology_dag": get_topology_dag(resolved_session_id),
            # Session-Specific Terminal History: this session's persisted
            # log (dana.api.sessions' "terminal_log"), empty for a brand-new
            # session — lets the frontend's Terminal History panel populate
            # with THIS session's own past activity on connect/resume,
            # instead of either staying empty or carrying over whatever a
            # PREVIOUSLY connected session happened to leave in its live feed.
            "terminal_log": list(stored["terminal_log"]) if stored else [],
        }
    )
    if restore_note:
        await websocket.send_json({"type": "status_note", "content": restore_note})
    restored_usage = _restored_usage_event(session)
    if restored_usage is not None:
        await websocket.send_json(restored_usage)
    _active_sessions[websocket] = session
    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")

            if msg_type == "canvas_selection":
                session["active_selection"] = data.get("payload") or {}
                continue

            if msg_type == "update_context":
                # Frontend plugin activation/deactivation — see
                # dana.core.react_dispatch's capability routing
                # (_tool_ids_for_plugins/build_system_prompt).
                session["active_plugins"] = _normalize_active_plugins(data.get("active_plugins"))
                continue

            if msg_type == "update_secrets":
                # Deliberately not logged — do not add a print()/log() here.
                keys = data.get("keys")
                if isinstance(keys, dict):
                    session["api_keys"] = {
                        k: v for k, v in keys.items() if isinstance(k, str) and isinstance(v, str) and v
                    }
                continue

            if msg_type == "voice_control":
                # AssistiveOrb click/hotkey — see VoiceService's push-to-talk
                # docstring. "listen" no-ops if a cycle is already in
                # flight; "cancel" no-ops unless currently listening.
                if _voice_service is not None:
                    action = data.get("action")
                    if action == "listen":
                        _voice_service.request_listen()
                    elif action == "cancel":
                        _voice_service.cancel()
                continue

            if msg_type == "audio_playback_complete":
                # The client's <audio> element finished playing the last
                # assistant_audio clip (see _speak_reply) — close out the
                # "speaking" state and re-arm VoiceService for the next
                # request_listen(). Harmless to call even for a turn that
                # was never voice-triggered in the first place.
                if _voice_service is not None:
                    _voice_service.finish_turn()
                await _broadcast({"type": "voice_state", "state": "idle", "transcript": ""})
                continue

            if msg_type == "abort_turn":
                # Global Abort (the "Stop Generating" button). A turn
                # SUSPENDED on a pending HITL/visual-capture approval has no
                # active loop iteration left to catch a flag on its own —
                # cancel it directly, right here, so Stop works instantly
                # regardless of whether the loop is actively iterating or
                # paused waiting on the user/frontend for something else.
                # Exactly one of these two branches ever fires per click, so
                # exactly one "Generation aborted by user." message is ever
                # sent for it (either now, or later from _run_react_loop's
                # own check once an actively-iterating turn reaches it).
                pending = session.get("react_state") or session.get("visual_state")
                if pending is not None:
                    session["react_state"] = None
                    session["visual_state"] = None
                    session["abort_requested"] = False
                    await _finish_turn(websocket, session, pending["messages"], "Generation aborted by user.")
                else:
                    session["abort_requested"] = True
                    # Stop the LLM call itself, not just the text on screen.
                    stream = session.get("active_stream")
                    if stream is not None:
                        stream.abort()
                continue

            if msg_type == "set_auto_approve":
                # Settings toggle: bypass HITL approval entirely for the rest of
                # this session (see the flag's own comment in the session-init
                # dict above, and the gate in _run_react_loop). Does not resolve
                # any approval already suspended and awaiting a response —
                # only affects mutating tool calls dispatched from now on.
                payload = data.get("payload") or {}
                session["auto_approve"] = bool(payload.get("enabled", False))
                continue

            # Resuming a suspended turn continues the ReAct loop, so it runs
            # as a turn task too (queued behind the task that suspended it,
            # in case that one hasn't fully returned yet). Stale or unknown
            # request_ids are still ignored inside the resolvers.
            if msg_type == "hitl_response":
                payload = data.get("payload") or {}
                _spawn_turn(session, lambda payload=payload: _resolve_react_hitl(websocket, session, payload))
                continue

            if msg_type == "visual_capture_response":
                payload = data.get("payload") or {}
                _spawn_turn(session, lambda payload=payload: _resolve_visual_capture(websocket, session, payload))
                continue

            if msg_type == "list_parameters":
                await websocket.send_json(_parameters_event(session))
                continue

            if msg_type == "rebuild":
                overrides = data.get("overrides")
                if not isinstance(overrides, dict) or not overrides:
                    await websocket.send_json(
                        {"type": "rebuild_result", "ok": False, "error": "rebuild needs at least one changed value"}
                    )
                    continue
                _spawn_turn(session, lambda overrides=overrides: _run_rebuild(websocket, session, overrides))
                continue

            if msg_type == "export_python_script":
                path = await asyncio.to_thread(
                    _export_session_macro, session, str(data.get("filename") or "dana_session_macro")
                )
                if path is None:
                    await websocket.send_json({"type": "assistant_message", "content": _NOTHING_TO_EXPORT})
                    continue
                filename = Path(path).name
                await websocket.send_json(
                    {
                        "type": "python_script_exported",
                        "path": path,
                        "filename": filename,
                        "download_url": _artifact_download_url(session["session_id"], filename),
                        # Distinguishes two exports of the same filename.
                        "exported_at": time.time(),
                    }
                )
                continue

            user_text = str(data.get("text") or "").strip()
            if not user_text:
                continue

            raw_attachments = data.get("attachments")
            attachments = [a for a in raw_attachments if isinstance(a, str)] if isinstance(raw_attachments, list) else None

            if data.get("include_desktop_context") is True:
                desktop_capture = _capture_desktop_context_data_uri()
                if desktop_capture is not None:
                    attachments = [*(attachments or []), desktop_capture]

            await _start_user_turn(websocket, session, user_text, attachments=attachments)
    except WebSocketDisconnect:
        pass
    finally:
        _active_sessions.pop(websocket, None)
        # A turn still iterating has no socket left to report to. Cancelling
        # stops it at its next await; a tool already running in a worker
        # thread finishes on its own (FreeCADCmd saves are never cut short).
        for turn_task in list(session.get("turn_tasks", ())):
            turn_task.cancel()
        if session.get("session_title") is not None:
            try:
                _save_session_record(session)
            except Exception:  # noqa: BLE001
                _log.exception("session %s: save on disconnect failed", session["session_id"])
        if not _active_sessions:
            # Idle Flush — the last open connection (this app may have
            # several, e.g. multiple Tauri windows) just closed. See
            # _flush_local_ollama_model's own docstring for why this,
            # rather than any single turn ending, is the signal this is
            # safe to act on.
            _flush_local_ollama_model()


# Serve the built React/Tauri web bundle, if present. Mounted last so it
# never shadows the /api or /ws routes above. Absent in a bare
# `python -m dana.api.server` dev loop where only the API is being exercised.
#
# On a HF Space, app.py mounts Gradio at "/" itself (HF's readiness probe for
# `sdk: gradio` Spaces polls GET /config at the Space root, which only exists
# if Gradio owns "/") — so the frontend moves to /ui there instead, to avoid
# both mounts competing for "/". Everywhere else (Tauri's bundled build,
# a standalone Docker image) nothing polls /config, so it keeps serving at
# the root as before.
_FRONTEND_MOUNT_PATH = "/ui" if IS_HF_SPACE else "/"
if _FRONTEND_DIST.is_dir():
    app.mount(_FRONTEND_MOUNT_PATH, StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")


__all__ = ("app",)
