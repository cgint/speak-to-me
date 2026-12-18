from __future__ import annotations

import importlib
import sys
import wave
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace, TracebackType
from typing import Literal, Self

import numpy as np
import pytest
from numpy.typing import NDArray


class _FakeAudioStream:
    def __init__(
        self,
        chunks: list[NDArray[np.float32]],
        *,
        sample_rate: int = 24000,
    ) -> None:
        self.sample_rate = sample_rate
        self._chunks = iter(chunks)
        self.entered = False
        self.exited = False

    def __enter__(self) -> Self:
        self.entered = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None = None,
        exc_value: BaseException | None = None,
        traceback: TracebackType | None = None,
        /,
    ) -> Literal[False]:
        self.exited = True
        return False

    def __iter__(self) -> Iterator[NDArray[np.float32]]:
        return self

    def __next__(self) -> NDArray[np.float32]:
        return next(self._chunks)


def test_constants_have_expected_defaults() -> None:
    from experiments import local_tts

    assert local_tts.DEFAULT_LOCAL_VOICE == "Easton"
    assert local_tts.DEFAULT_LOCAL_LANG == "en"
    assert local_tts.DEFAULT_NUM_THREADS == 4


def test_float32_to_pcm16_clips_rounds_and_prevents_wraparound() -> None:
    from experiments import local_tts

    samples = np.array([0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -2.5, np.nan, np.inf, -np.inf], dtype=np.float32)

    pcm = local_tts.PhononLocalTTS.float32_to_pcm16(samples)

    assert pcm.dtype == np.int16
    assert pcm.flags.c_contiguous
    assert pcm.tolist() == [0, 32767, -32767, 16384, -16384, 32767, -32767, 0, 32767, -32767]
    assert local_tts.float32_to_pcm16(samples).tolist() == pcm.tolist()


def test_list_english_voices_filters_deduplicates_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments import local_tts

    fake_ptts = SimpleNamespace(
        catalog_voices=lambda: [
            {"name": "Camille", "language": "fr", "description": "French voice"},
            {"name": "Easton", "language": "en", "description": "Punchy voice"},
            {"name": "Easton", "language": "en", "description": "Duplicate Easton"},
            {"name": "Maeve", "language": "en", "description": "British voice"},
            {"name": "NoDesc", "language": "en", "description": None},
            {"name": "", "language": "en", "description": "Blank name"},
            {"name": "Lukas", "language": "de", "description": "German voice"},
        ]
    )
    monkeypatch.setattr(local_tts, "ptts", fake_ptts)

    voices = local_tts.PhononLocalTTS.list_english_voices()

    assert voices == [
        ("Easton", "Punchy voice"),
        ("Maeve", "British voice"),
        ("NoDesc", "-"),
    ]


def test_list_english_voices_offline_fallback_warns_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from experiments import local_tts

    def fail_catalog() -> list[dict[str, str | None]]:
        raise OSError("network unreachable")

    monkeypatch.setattr(local_tts, "ptts", SimpleNamespace(catalog_voices=fail_catalog))

    voices = local_tts.PhononLocalTTS.list_english_voices()

    captured = capsys.readouterr()
    assert voices == [("default", "Checkpoint default voice")]
    assert captured.out == ""
    assert "network unreachable" in captured.err


def test_format_local_voice_catalog_aligns_table(monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments import local_tts

    table = local_tts.PhononLocalTTS.format_local_voice_catalog(
        [
            ("Easton", "Punchy and close in"),
            ("Maeve", "British English voice"),
        ]
    )
    lines = table.splitlines()

    assert lines[0].split() == ["Voice", "Description"]
    assert set(lines[1]) == {"-", " "}
    assert len(lines) == 4
    assert lines[2].startswith("Easton  Punchy and close in")
    assert lines[3].startswith("Maeve   British English voice")

    monkeypatch.setattr(
        local_tts.PhononLocalTTS,
        "list_english_voices",
        staticmethod(lambda: [("Easton", "Default voice")]),
    )
    default_table = local_tts.format_local_voice_catalog()
    assert "Easton" in default_table
    assert "Default voice" in default_table

    empty_table = local_tts.format_local_voice_catalog([])
    assert empty_table.splitlines() == ["Voice  Description", "-----  -----------"]


def test_thread_pool_configured_once_before_first_load_and_lazy_init(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from experiments import local_tts

    events: list[tuple[str, object]] = []

    class FakeTTS:
        sample_rate = 24000

        def __init__(
            self,
            *,
            model: str | None = None,
            quant: str | None = None,
            lang: str | None,
        ) -> None:
            events.append(("tts_init", (model, quant, lang)))

        def synth(self, text: str, *, voice: str | None = None) -> NDArray[np.float32]:
            events.append(("synth", (text, voice)))
            return np.array([0.0, 0.25], dtype=np.float32)

    def fake_set_num_threads(n: int) -> None:
        events.append(("set_num_threads", n))

    monkeypatch.setattr(local_tts, "_THREADS_CONFIGURED", False)
    monkeypatch.setattr(
        local_tts,
        "ptts",
        SimpleNamespace(set_num_threads=fake_set_num_threads, TTS=FakeTTS),
    )

    first = local_tts.PhononLocalTTS()
    second = local_tts.PhononLocalTTS(num_threads=2)
    assert events == []

    first.synthesize_to_wav("First line", tmp_path / "one.wav")
    first.synthesize_to_wav("Second line", tmp_path / "two.wav")
    second.synthesize_to_wav("Third line", tmp_path / "three.wav")

    captured = capsys.readouterr()
    assert [e for e in events if e[0] == "set_num_threads"] == [("set_num_threads", 4)]
    assert events[0] == ("set_num_threads", 4)
    assert events[1] == ("tts_init", (None, None, "en"))
    assert [e for e in events if e[0] == "tts_init"] == [
        ("tts_init", (None, None, "en")),
        ("tts_init", (None, None, "en")),
    ]
    assert "Phonon" in captured.err


def test_synthesize_to_wav_writes_24khz_mono_pcm16_without_importing_sounddevice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from experiments import local_tts

    samples = np.array([0.0, 0.5, -0.5, 1.5, -1.5], dtype=np.float32)

    class FakeTTS:
        sample_rate = 24000

        def __init__(
            self,
            *,
            model: str | None = None,
            quant: str | None = None,
            lang: str | None,
        ) -> None:
            self.lang = lang

        def synth(self, text: str, *, voice: str | None = None) -> NDArray[np.float32]:
            assert text == "Build is green."
            assert voice == "Maeve"
            return samples

    def forbid_sounddevice(name: str, package: str | None = None) -> ModuleType:
        if name == "sounddevice":
            raise AssertionError("sounddevice must never be imported by synthesize_to_wav")
        return original_import_module(name, package)

    original_import_module = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", forbid_sounddevice)
    monkeypatch.setattr(local_tts, "_THREADS_CONFIGURED", True)
    monkeypatch.setattr(
        local_tts,
        "ptts",
        SimpleNamespace(set_num_threads=lambda n: None, TTS=FakeTTS),
    )

    out_wav = tmp_path / "out.wav"
    returned = local_tts.PhononLocalTTS().synthesize_to_wav(
        "Build is green.",
        out_wav,
        voice="Maeve",
    )

    assert returned == out_wav
    captured = capsys.readouterr()
    assert f"Wrote WAV: {out_wav}" in captured.out
    assert "Wrote WAV" not in captured.err

    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        raw_frames = wf.readframes(wf.getnframes())

    decoded = np.frombuffer(raw_frames, dtype="<i2")
    assert decoded.tolist() == [0, 16384, -16384, 32767, -32767]


@pytest.mark.parametrize(
    "import_error",
    [
        OSError("PortAudio library not found"),
        ImportError("No module named 'sounddevice'"),
    ],
)
def test_speak_fails_fast_before_model_load_when_sounddevice_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    import_error: Exception,
) -> None:
    from experiments import local_tts

    tts_loaded = False

    class FailingTTS:
        def __init__(self, **kwargs: object) -> None:
            nonlocal tts_loaded
            tts_loaded = True

    def fail_import(name: str, package: str | None = None) -> ModuleType:
        if name == "sounddevice":
            raise import_error
        return original_import(name, package)

    original_import = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", fail_import)
    monkeypatch.setattr(local_tts, "_THREADS_CONFIGURED", True)
    monkeypatch.setattr(
        local_tts,
        "ptts",
        SimpleNamespace(set_num_threads=lambda n: None, TTS=FailingTTS),
    )

    with pytest.raises(SystemExit) as exc_info:
        local_tts.PhononLocalTTS().speak("Headless test")

    assert "--wav" in str(exc_info.value)
    assert not tts_loaded


def test_speak_streams_pcm16_chunks_into_sounddevice_output_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments import local_tts

    written_chunks: list[list[int]] = []
    stream_kwargs: dict[str, object] = {}
    stream_state = {"entered": False, "exited": False}

    class FakeOutputStream:
        def __init__(self, *, samplerate: int, channels: int, dtype: str) -> None:
            stream_kwargs.update(samplerate=samplerate, channels=channels, dtype=dtype)

        def __enter__(self) -> Self:
            stream_state["entered"] = True
            return self

        def __exit__(self, *args: object) -> None:
            stream_state["exited"] = True

        def write(self, data: NDArray[np.int16]) -> None:
            assert data.dtype == np.int16
            written_chunks.append(data.tolist())

        def abort(self) -> None:
            raise AssertionError("abort() should not be called on normal completion")

    class FakePortAudioError(Exception):
        pass

    fake_sd = SimpleNamespace(
        OutputStream=FakeOutputStream,
        PortAudioError=FakePortAudioError,
    )
    fake_audio_stream = _FakeAudioStream(
        [
            np.array([0.0, 0.5], dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([-1.0, 2.0], dtype=np.float32),
        ],
        sample_rate=24000,
    )
    stream_calls: list[tuple[str, str | None]] = []

    class FakeTTS:
        sample_rate = 24000

        def __init__(self, **kwargs: object) -> None:
            pass

        def stream(self, text: str, *, voice: str | None = None) -> _FakeAudioStream:
            stream_calls.append((text, voice))
            return fake_audio_stream

    original_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: fake_sd if name == "sounddevice" else original_import(name, package),
    )
    monkeypatch.setattr(local_tts, "_THREADS_CONFIGURED", True)
    monkeypatch.setattr(
        local_tts,
        "ptts",
        SimpleNamespace(set_num_threads=lambda n: None, TTS=FakeTTS),
    )

    local_tts.PhononLocalTTS().speak("Hello local", voice="Easton")

    assert stream_calls == [("Hello local", "Easton")]
    assert stream_kwargs == {"samplerate": 24000, "channels": 1, "dtype": "int16"}
    assert written_chunks == [[0, 16384], [-32767, 32767]]
    assert stream_state == {"entered": True, "exited": True}
    assert fake_audio_stream.entered and fake_audio_stream.exited


def test_speak_handles_keyboard_interrupt_and_aborts_stream(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from experiments import local_tts

    state = {"aborted": False, "exited": False, "writes": 0}

    class InterruptingOutputStream:
        def __init__(self, *, samplerate: int, channels: int, dtype: str) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            state["exited"] = True

        def write(self, data: NDArray[np.int16]) -> None:
            state["writes"] += 1
            if state["writes"] == 2:
                raise KeyboardInterrupt

        def abort(self) -> None:
            state["aborted"] = True

    fake_sd = SimpleNamespace(OutputStream=InterruptingOutputStream, PortAudioError=OSError)
    fake_audio_stream = _FakeAudioStream(
        [
            np.array([0.1], dtype=np.float32),
            np.array([0.2], dtype=np.float32),
            np.array([0.3], dtype=np.float32),
        ]
    )

    class FakeTTS:
        sample_rate = 24000

        def __init__(self, **kwargs: object) -> None:
            pass

        def stream(self, text: str, *, voice: str | None = None) -> _FakeAudioStream:
            return fake_audio_stream

    original_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: fake_sd if name == "sounddevice" else original_import(name, package),
    )
    monkeypatch.setattr(local_tts, "_THREADS_CONFIGURED", True)
    monkeypatch.setattr(
        local_tts,
        "ptts",
        SimpleNamespace(set_num_threads=lambda n: None, TTS=FakeTTS),
    )

    with pytest.raises(SystemExit) as exc_info:
        local_tts.PhononLocalTTS().speak("Interrupt me")

    assert exc_info.value.code == 130
    assert state["aborted"] is True
    assert state["exited"] is True
    assert fake_audio_stream.exited is True
    assert "interrupted" in capsys.readouterr().err.lower()


def test_speak_keyboard_interrupt_ignores_abort_audio_error_and_exits_130(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from experiments import local_tts

    class FakePortAudioError(Exception):
        pass

    class FailingAbortOutputStream:
        def __init__(self, *, samplerate: int, channels: int, dtype: str) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def write(self, data: NDArray[np.int16]) -> None:
            raise KeyboardInterrupt

        def abort(self) -> None:
            raise FakePortAudioError("stream already closed")

    fake_sd = SimpleNamespace(
        OutputStream=FailingAbortOutputStream,
        PortAudioError=FakePortAudioError,
    )
    fake_audio_stream = _FakeAudioStream([np.array([0.1], dtype=np.float32)])

    class FakeTTS:
        sample_rate = 24000

        def __init__(self, **kwargs: object) -> None:
            pass

        def stream(self, text: str, *, voice: str | None = None) -> _FakeAudioStream:
            return fake_audio_stream

    original_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: fake_sd if name == "sounddevice" else original_import(name, package),
    )
    monkeypatch.setattr(local_tts, "_THREADS_CONFIGURED", True)
    monkeypatch.setattr(
        local_tts,
        "ptts",
        SimpleNamespace(set_num_threads=lambda n: None, TTS=FakeTTS),
    )

    with pytest.raises(SystemExit) as exc_info:
        local_tts.PhononLocalTTS().speak("Interrupt me")

    assert exc_info.value.code == 130
    assert fake_audio_stream.exited is True
    assert "interrupted" in capsys.readouterr().err.lower()


def test_unknown_voice_raises_clean_system_exit_with_list_voices_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments import local_tts

    class UnknownVoiceTTS:
        sample_rate = 24000

        def __init__(self, **kwargs: object) -> None:
            pass

        def synth(self, text: str, *, voice: str | None = None) -> NDArray[np.float32]:
            raise LookupError(f"no voice '{voice}' is registered")

        def stream(self, text: str, *, voice: str | None = None) -> _FakeAudioStream:
            raise LookupError(f"no voice '{voice}' is registered")

    fake_sd = SimpleNamespace(OutputStream=object, PortAudioError=OSError)
    original_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: fake_sd if name == "sounddevice" else original_import(name, package),
    )
    monkeypatch.setattr(local_tts, "_THREADS_CONFIGURED", True)
    monkeypatch.setattr(
        local_tts,
        "ptts",
        SimpleNamespace(set_num_threads=lambda n: None, TTS=UnknownVoiceTTS),
    )

    tts = local_tts.PhononLocalTTS()
    with pytest.raises(SystemExit) as wav_exc:
        tts.synthesize_to_wav("Hi", tmp_path / "out.wav", voice="NotARealVoice")
    assert "NotARealVoice" in str(wav_exc.value)
    assert "--list-voices" in str(wav_exc.value)

    with pytest.raises(SystemExit) as speak_exc:
        tts.speak("Hi", voice="NotARealVoice")
    assert "NotARealVoice" in str(speak_exc.value)
    assert "--list-voices" in str(speak_exc.value)


def test_speak_does_not_misreport_ptts_stream_runtime_error_as_audio_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments import local_tts

    output_closed = False

    class FakeOutputStream:
        def __init__(self, *, samplerate: int, channels: int, dtype: str) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            nonlocal output_closed
            output_closed = True

        def write(self, data: NDArray[np.int16]) -> None:
            pass

        def abort(self) -> None:
            pass

    class CrashingAudioStream:
        sample_rate = 24000

        def __init__(self) -> None:
            self.exited = False
            self._count = 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            self.exited = True

        def __iter__(self) -> Self:
            return self

        def __next__(self) -> NDArray[np.float32]:
            self._count += 1
            if self._count == 1:
                return np.array([0.1], dtype=np.float32)
            raise RuntimeError("phonon decoder failure")

    crashing_stream = CrashingAudioStream()

    class FakeTTS:
        sample_rate = 24000

        def __init__(self, **kwargs: object) -> None:
            pass

        def stream(self, text: str, *, voice: str | None = None) -> CrashingAudioStream:
            return crashing_stream

    fake_sd = SimpleNamespace(OutputStream=FakeOutputStream, PortAudioError=OSError)
    original_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: fake_sd if name == "sounddevice" else original_import(name, package),
    )
    monkeypatch.setattr(local_tts, "_THREADS_CONFIGURED", True)
    monkeypatch.setattr(
        local_tts,
        "ptts",
        SimpleNamespace(set_num_threads=lambda n: None, TTS=FakeTTS),
    )

    with pytest.raises(RuntimeError, match="phonon decoder failure"):
        local_tts.PhononLocalTTS().speak("Crash mid-stream")

    assert output_closed is True
    assert crashing_stream.exited is True


def test_speak_catches_audio_device_error_with_wav_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments import local_tts

    class FakePortAudioError(Exception):
        pass

    class FailingOutputStream:
        def __init__(self, *, samplerate: int, channels: int, dtype: str) -> None:
            raise FakePortAudioError("No default output device")

    fake_sd = SimpleNamespace(
        OutputStream=FailingOutputStream,
        PortAudioError=FakePortAudioError,
    )
    fake_audio_stream = _FakeAudioStream([np.array([0.1], dtype=np.float32)])

    class FakeTTS:
        sample_rate = 24000

        def __init__(self, **kwargs: object) -> None:
            pass

        def stream(self, text: str, *, voice: str | None = None) -> _FakeAudioStream:
            return fake_audio_stream

    original_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: fake_sd if name == "sounddevice" else original_import(name, package),
    )
    monkeypatch.setattr(local_tts, "_THREADS_CONFIGURED", True)
    monkeypatch.setattr(
        local_tts,
        "ptts",
        SimpleNamespace(set_num_threads=lambda n: None, TTS=FakeTTS),
    )

    with pytest.raises(SystemExit) as exc_info:
        local_tts.PhononLocalTTS().speak("No speakers")

    msg = str(exc_info.value)
    assert "No default output device" in msg
    assert "--wav" in msg
    assert fake_audio_stream.exited is True


def test_speak_local_main_delegates_with_local_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments import gemini_live_audio, local_tts

    received: list[list[str]] = []

    def fake_speak_only_main(argv: list[str] | None = None) -> None:
        assert argv is not None
        received.append(list(argv))

    monkeypatch.setattr(gemini_live_audio, "speak_only_main", fake_speak_only_main)

    local_tts.speak_local_main(["-v", "Maeve", "Hello"])

    assert received == [["--local", "-v", "Maeve", "Hello"]]

    monkeypatch.setattr(sys, "argv", ["speakl", "--list-voices"])
    local_tts.speak_local_main()
    assert received == [
        ["--local", "-v", "Maeve", "Hello"],
        ["--local", "--list-voices"],
    ]


def test_speak_local_main_rejects_gemini_flag(capsys: pytest.CaptureFixture[str]) -> None:
    from experiments import local_tts

    with pytest.raises(SystemExit, match="2"):
        local_tts.speak_local_main(["--gemini", "Hello"])

    assert "not allowed with argument" in capsys.readouterr().err
