"""OS default mic/speaker resolution (sounddevice / PortAudio)."""

from __future__ import annotations

import importlib.abc
import sys
import types
from typing import Any, Optional
from unittest.mock import patch

import pytest

from dana.audio.devices import (
    get_default_audio_devices,
    resolve_live_input_device,
)


def _fake_sounddevice(**attrs: Any) -> types.ModuleType:
    """A stand-in ``sounddevice`` module: importing the real one runs
    ``Pa_Initialize()``, which raises on headless Linux CI."""
    module = types.ModuleType("sounddevice")
    module.__dict__.update(attrs)
    return module


class _RaisingSounddeviceFinder(importlib.abc.MetaPathFinder):
    """Makes ``import sounddevice`` raise the way PortAudio does with no server."""

    def find_spec(self, fullname, path, target=None):  # noqa: ANN001, ANN201
        if fullname == "sounddevice":
            raise OSError("Error initializing PortAudio: PulseAudio_Initialize: Can't connect to server")
        return None


def test_get_default_audio_devices_returns_os_pair() -> None:
    """``get_default_audio_devices()`` returns the current OS in/out pair."""
    din, dout = get_default_audio_devices()
    assert isinstance(din, (int, type(None)))
    assert isinstance(dout, (int, type(None)))
    if din is not None:
        assert din >= 0
    if dout is not None:
        assert dout >= 0


def test_get_default_audio_devices_matches_sounddevice_default() -> None:
    try:
        import sounddevice as sd
    except Exception:  # noqa: BLE001
        pytest.skip("PortAudio/sounddevice unavailable in headless environment")

    din, dout = get_default_audio_devices()
    raw = sd.default.device
    try:
        expect_in, expect_out = raw[0], raw[1]
    except Exception:  # noqa: BLE001
        expect_in, expect_out = raw, raw

    def _norm(value: object) -> Optional[int]:
        if value is None:
            return None
        try:
            idx = int(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return idx if idx >= 0 else None

    assert din == _norm(expect_in)
    assert dout == _norm(expect_out)


def test_get_default_audio_devices_tolerates_query_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenDefault:
        @property
        def device(self) -> Any:
            raise RuntimeError("no audio")

    monkeypatch.setitem(sys.modules, "sounddevice", _fake_sounddevice(default=_BrokenDefault()))
    din, dout = get_default_audio_devices()
    assert din is None and dout is None


@pytest.mark.parametrize("how", ["oserror", "importerror"])
def test_get_default_audio_devices_when_sounddevice_import_fails(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Headless CI: ``import sounddevice`` raises, so the defaults are unknown."""
    if how == "oserror":
        monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
        monkeypatch.setattr(sys, "meta_path", [_RaisingSounddeviceFinder(), *sys.meta_path])
    else:
        monkeypatch.setitem(sys.modules, "sounddevice", None)
    assert get_default_audio_devices() == (None, None)
    idx, rate, reason = resolve_live_input_device(None, floor=1e-4)
    assert (idx, reason) == (None, "quiet_mic")
    assert rate > 0


def test_resolve_live_input_device_keeps_live_default() -> None:
    with (
        patch.dict(sys.modules, {"sounddevice": _fake_sounddevice()}),
        patch("dana.audio.devices._input_samplerate", return_value=44100),
        patch("dana.audio.devices._probe_input_rms", return_value=0.01),
    ):
        idx, rate, reason = resolve_live_input_device(None, floor=1e-4)
    assert idx is None
    assert rate == 44100
    assert reason == "default_live"


def test_resolve_live_input_device_fallback_first_live() -> None:
    devices = [
        {"max_input_channels": 2, "name": "Silent Default", "hostapi": 0, "default_samplerate": 44100},
        {"max_input_channels": 2, "name": "Mapper", "hostapi": 0, "default_samplerate": 44100},
        {"max_input_channels": 2, "name": "HD Audio Mic", "hostapi": 0, "default_samplerate": 48000},
    ]
    hostapis = [{"name": "MME"}, {"name": "Windows WDM-KS"}]

    def _rms(device, rate, seconds=0.35):  # noqa: ANN001
        if device is None or device == 0:
            return 1e-6
        if device == 2:
            return 0.002
        return 0.0

    with (
        patch("dana.audio.devices._input_samplerate", return_value=44100),
        patch("dana.audio.devices._probe_input_rms", side_effect=_rms),
        patch("dana.audio.devices.get_default_audio_devices", return_value=(0, 5)),
        patch.dict(
            sys.modules,
            {
                "sounddevice": _fake_sounddevice(
                    query_devices=lambda *a, **k: devices,
                    query_hostapis=lambda *a, **k: hostapis,
                )
            },
        ),
    ):
        idx, rate, reason = resolve_live_input_device(None, floor=1e-4)
    assert idx == 2
    assert rate == 48000
    assert reason == "fallback_live"


def test_resolve_live_input_device_quiet_when_none_live() -> None:
    devices = [
        {"max_input_channels": 2, "name": "VB-Audio Cable", "hostapi": 0, "default_samplerate": 44100},
        {"max_input_channels": 2, "name": "Dead Mic", "hostapi": 1, "default_samplerate": 44100},
    ]
    hostapis = [{"name": "MME"}, {"name": "Windows WDM-KS"}]

    with (
        patch("dana.audio.devices._input_samplerate", return_value=44100),
        patch("dana.audio.devices._probe_input_rms", return_value=0.0),
        patch("dana.audio.devices.get_default_audio_devices", return_value=(None, None)),
        patch.dict(
            sys.modules,
            {
                "sounddevice": _fake_sounddevice(
                    query_devices=lambda *a, **k: devices,
                    query_hostapis=lambda *a, **k: hostapis,
                )
            },
        ),
    ):
        idx, rate, reason = resolve_live_input_device(None, floor=1e-4)
    assert idx is None
    assert rate == 44100
    assert reason == "quiet_mic"


