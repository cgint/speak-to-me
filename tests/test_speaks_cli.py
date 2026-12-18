from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Self

import pytest

from experiments import gemini_live_audio


def test_default_list_voices_prints_local_catalog_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_live_audio, "API_KEY", None)
    monkeypatch.setattr(
        gemini_live_audio,
        "format_local_voice_catalog",
        lambda: "Voice   Description\n------  -----------\nEaston  Punchy",
    )

    gemini_live_audio.speak_only_main(["--list-voices"])

    output_lines = capsys.readouterr().out.splitlines()
    assert output_lines[0].split() == ["Voice", "Description"]
    assert any(line.startswith("Easton") for line in output_lines)


def test_gemini_list_voices_prints_supported_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    gemini_live_audio.speak_only_main(["--gemini", "--list-voices"])

    output_lines = capsys.readouterr().out.splitlines()
    assert len(gemini_live_audio.VOICE_CATALOG) == 30
    assert output_lines[0].split() == ["Voice", "Characteristic"]
    assert set(output_lines[1]) == {"-", " "}
    assert len(output_lines) == 32
    assert any(line.split() == ["Puck", "Upbeat"] for line in output_lines)
    assert any(line.split() == ["Fenrir", "Excitable"] for line in output_lines)
    assert any(line.split() == ["Zephyr", "Bright"] for line in output_lines)
    assert any(line.split() == ["Sulafat", "Warm"] for line in output_lines)


def test_help_describes_local_default_and_gemini_opt_in(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="0"):
        gemini_live_audio.speak_only_main(["-h"])

    output = capsys.readouterr().out
    assert "--list-voices" in output
    assert "--local" in output
    assert "--gemini" in output
    assert "Easton" in output
    assert "documented Gemini prebuilt voice catalogue" in output


def test_default_speak_uses_local_phonon_easton_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_live_audio, "API_KEY", None)
    calls: list[tuple[str, str]] = []

    class FakeLocalTTS:
        def speak(self, text: str, *, voice: str) -> None:
            calls.append((text, voice))

    async def fail_live(**kwargs: object) -> None:
        raise AssertionError("live_audio_session must not be called by default")

    monkeypatch.setattr(gemini_live_audio, "PhononLocalTTS", FakeLocalTTS)
    monkeypatch.setattr(gemini_live_audio, "live_audio_session", fail_live)

    gemini_live_audio.speak_only_main(["Hello", "world"])

    assert calls == [("Hello world", "Easton")]


def test_default_wav_routes_file_contents_to_local_phonon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_live_audio, "API_KEY", None)
    input_file = tmp_path / "notes.txt"
    input_file.write_text("File contents", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[str, str, str]] = []

    class FakeLocalTTS:
        def synthesize_to_wav(self, text: str, output_wav: str, *, voice: str) -> Path:
            calls.append((text, output_wav, voice))
            return Path(output_wav)

    monkeypatch.setattr(gemini_live_audio, "PhononLocalTTS", FakeLocalTTS)

    gemini_live_audio.speak_only_main(["--wav", "out.wav", input_file.name])

    assert calls == [("File contents", "out.wav", "Easton")]


def test_local_flag_remains_explicit_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_live_audio, "API_KEY", None)
    calls: list[tuple[str, str, str | None]] = []

    class FakeLocalTTS:
        def speak(self, text: str, *, voice: str) -> None:
            calls.append(("speak", text, voice))

        def synthesize_to_wav(self, text: str, output_wav: str, *, voice: str) -> Path:
            calls.append(("wav", f"{text}->{output_wav}", voice))
            return Path(output_wav)

    monkeypatch.setattr(gemini_live_audio, "PhononLocalTTS", FakeLocalTTS)
    monkeypatch.setattr(
        gemini_live_audio,
        "format_local_voice_catalog",
        lambda: "Voice   Description\n------  -----------\nEaston  Punchy",
    )

    gemini_live_audio.speak_only_main(["--local", "--list-voices"])
    assert "Easton" in capsys.readouterr().out

    gemini_live_audio.speak_only_main(["--local", "-v", "Maeve", "Hello"])
    gemini_live_audio.speak_only_main(["--local", "--wav", str(tmp_path / "x.wav"), "Hi"])

    assert calls == [
        ("speak", "Hello", "Maeve"),
        ("wav", f"Hi->{tmp_path / 'x.wav'}", "Easton"),
    ]


def test_local_and_gemini_flags_are_mutually_exclusive(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_only_main(["--local", "--gemini", "Hello"])
    assert "not allowed with argument" in capsys.readouterr().err


def test_gemini_live_text_routes_selected_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    received: dict[str, object] = {}

    async def fake_live_audio_session(**kwargs: object) -> None:
        received.update(kwargs)

    monkeypatch.setattr(gemini_live_audio, "live_audio_session", fake_live_audio_session)

    gemini_live_audio.speak_only_main(["--gemini", "--voice", "Fenrir", "Hello", "world"])

    assert received == {
        "play_audio": True,
        "save_audio": False,
        "voice_name": "Fenrir",
        "text_to_speak_as_is": "Hello world",
    }


def test_gemini_live_text_uses_default_voice_puck(monkeypatch: pytest.MonkeyPatch) -> None:
    received: dict[str, object] = {}

    async def fake_live_audio_session(**kwargs: object) -> None:
        received.update(kwargs)

    monkeypatch.setattr(gemini_live_audio, "live_audio_session", fake_live_audio_session)

    gemini_live_audio.speak_only_main(["--gemini", "Hello"])

    assert received["voice_name"] == "Puck"


def test_live_narrator_sends_hardened_instruction_and_tagged_text(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    recorded: dict[str, object] = {}

    class FakeSession:
        def __init__(self) -> None:
            self._sent: list[object] = []

        async def send_realtime_input(self, *, text: str) -> None:
            self._sent.append(text)

        def receive(self) -> Generator[None]:
            raise AssertionError("receive() should not be called")
            yield

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            recorded["sent"] = self._sent

    class FakeLive:
        def connect(self, *, model: str, config: object) -> FakeSession:
            recorded["model"] = model
            recorded["config"] = config
            return FakeSession()

    class FakeAio:
        live = FakeLive()

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            recorded["client_kwargs"] = kwargs
            self.aio = FakeAio()

    class FakeGenai:
        Client = FakeClient

    monkeypatch.setattr(gemini_live_audio, "API_KEY", "test-key")
    monkeypatch.setattr(gemini_live_audio, "genai", FakeGenai)

    asyncio.run(gemini_live_audio.live_audio_session(play_audio=False, save_audio=False, text_to_speak_as_is="Hello world"))

    config = recorded["config"]
    assert config.system_instruction == gemini_live_audio.NARRATOR_SYSTEM_INSTRUCTION  # type: ignore[attr-defined]
    assert recorded["sent"] == ["<narrate>\nHello world\n</narrate>"]


def test_gemini_wav_file_routes_contents_and_voice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_file = tmp_path / "notes.txt"
    input_file.write_text("File contents", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    received: dict[str, object] = {}

    def fake_client(api_version: str) -> object:
        received["api_version"] = api_version
        return object()

    def fake_synthesize(**kwargs: object) -> None:
        received.update(kwargs)

    monkeypatch.setattr(gemini_live_audio, "_client_for_api_version", fake_client)
    monkeypatch.setattr(gemini_live_audio, "synthesize_tts_to_wav", fake_synthesize)

    gemini_live_audio.speak_only_main(
        ["--gemini", "--wav", "output.wav", "--voice", "Kore", input_file.name]
    )

    assert received["voice"] == "Kore"
    assert received["text_to_speak"] == "File contents"
    assert received["output_wav"] == "output.wav"


def test_list_voices_rejects_input_and_wav(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (
        ["--list-voices", "Hello"],
        ["--list-voices", "--wav", "out.wav"],
        ["--local", "--list-voices", "Hello"],
        ["--gemini", "--list-voices", "--wav", "out.wav"],
    ):
        with pytest.raises(SystemExit, match="2"):
            gemini_live_audio.speak_only_main(argv)
        assert "--list-voices cannot be combined" in capsys.readouterr().err


def test_missing_input_is_an_error() -> None:
    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_only_main([])


def test_unreadable_file_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_file = tmp_path / "notes.txt"
    input_file.write_text("File contents", encoding="utf-8")

    def fail_read(self: Path, *, encoding: str) -> str:
        raise OSError("read failure")

    monkeypatch.setattr(Path, "read_text", fail_read)

    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_only_main([str(input_file)])


def test_speak_file_main_defaults_to_local_and_supports_voice_wav_and_gemini(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_live_audio, "API_KEY", None)
    input_file = tmp_path / "notes.txt"
    input_file.write_text("Notes from disk", encoding="utf-8")

    local_calls: list[tuple[str, str, str]] = []
    gemini_live_calls: list[dict[str, object]] = []
    gemini_wav_calls: list[dict[str, object]] = []

    class FakeLocalTTS:
        def speak(self, text: str, *, voice: str) -> None:
            local_calls.append(("speak", text, voice))

        def synthesize_to_wav(self, text: str, output_wav: str, *, voice: str) -> Path:
            local_calls.append(("wav", f"{text}->{output_wav}", voice))
            return Path(output_wav)

    async def fake_live_audio_session(**kwargs: object) -> None:
        gemini_live_calls.append(dict(kwargs))

    monkeypatch.setattr(gemini_live_audio, "PhononLocalTTS", FakeLocalTTS)
    monkeypatch.setattr(gemini_live_audio, "live_audio_session", fake_live_audio_session)
    monkeypatch.setattr(gemini_live_audio, "_client_for_api_version", lambda v: object())
    monkeypatch.setattr(
        gemini_live_audio,
        "synthesize_tts_to_wav",
        lambda **kwargs: gemini_wav_calls.append(dict(kwargs)),
    )

    gemini_live_audio.speak_file_main([str(input_file)])
    gemini_live_audio.speak_file_main(["-v", "Maeve", "--wav", "out.wav", str(input_file)])
    gemini_live_audio.speak_file_main(["--gemini", "-v", "Fenrir", str(input_file)])
    gemini_live_audio.speak_file_main(["--gemini", "--wav", "cloud.wav", str(input_file)])

    assert local_calls == [
        ("speak", "Notes from disk", "Easton"),
        ("wav", "Notes from disk->out.wav", "Maeve"),
    ]
    assert gemini_live_calls == [
        {
            "play_audio": True,
            "save_audio": False,
            "voice_name": "Fenrir",
            "text_to_speak_as_is": "Notes from disk",
        }
    ]
    assert len(gemini_wav_calls) == 1
    assert gemini_wav_calls[0]["voice"] == "Puck"
    assert gemini_wav_calls[0]["text_to_speak"] == "Notes from disk"
    assert gemini_wav_calls[0]["output_wav"] == "cloud.wav"


def test_speak_file_main_rejects_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called = False

    class FailLocalTTS:
        def speak(self, text: str, *, voice: str) -> None:
            nonlocal called
            called = True

    monkeypatch.setattr(gemini_live_audio, "PhononLocalTTS", FailLocalTTS)
    missing = tmp_path / "does_not_exist.txt"

    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_file_main([str(missing)])

    assert not called
    assert "does_not_exist.txt" in capsys.readouterr().err


def test_speak_file_speak_me_defaults_to_local_and_supports_voice_wav_and_gemini(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_live_audio, "API_KEY", None)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "speak_me.txt").write_text("Speak me body", encoding="utf-8")

    local_calls: list[tuple[str, str, str]] = []
    gemini_live_calls: list[dict[str, object]] = []

    class FakeLocalTTS:
        def speak(self, text: str, *, voice: str) -> None:
            local_calls.append(("speak", text, voice))

        def synthesize_to_wav(self, text: str, output_wav: str, *, voice: str) -> Path:
            local_calls.append(("wav", f"{text}->{output_wav}", voice))
            return Path(output_wav)

    async def fake_live_audio_session(**kwargs: object) -> None:
        gemini_live_calls.append(dict(kwargs))

    monkeypatch.setattr(gemini_live_audio, "PhononLocalTTS", FakeLocalTTS)
    monkeypatch.setattr(gemini_live_audio, "live_audio_session", fake_live_audio_session)

    gemini_live_audio.speak_file_speak_me([])
    gemini_live_audio.speak_file_speak_me(["-v", "Maeve", "--wav", "me.wav"])
    gemini_live_audio.speak_file_speak_me(["--gemini"])

    assert local_calls == [
        ("speak", "Speak me body", "Easton"),
        ("wav", "Speak me body->me.wav", "Maeve"),
    ]
    assert gemini_live_calls == [
        {
            "play_audio": True,
            "save_audio": False,
            "voice_name": "Puck",
            "text_to_speak_as_is": "Speak me body",
        }
    ]


def test_speak_file_speak_me_rejects_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    called = False

    class FailLocalTTS:
        def speak(self, text: str, *, voice: str) -> None:
            nonlocal called
            called = True

    monkeypatch.setattr(gemini_live_audio, "PhononLocalTTS", FailLocalTTS)

    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_file_speak_me([])

    assert not called
    assert "speak_me.txt" in capsys.readouterr().err


def test_empty_or_whitespace_text_rejected_before_loading_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    instantiated = False

    class FailLocalTTS:
        def __init__(self) -> None:
            nonlocal instantiated
            instantiated = True

    monkeypatch.setattr(gemini_live_audio, "PhononLocalTTS", FailLocalTTS)

    for argv in ([""], ["   "], ["--wav", str(tmp_path / "x.wav"), "   "]):
        with pytest.raises(SystemExit, match="2"):
            gemini_live_audio.speak_only_main(argv)
        assert "must not be empty" in capsys.readouterr().err

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("  \n\t ", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_file_main([str(empty_file)])
    assert "must not be empty" in capsys.readouterr().err

    monkeypatch.chdir(tmp_path)
    (tmp_path / "speak_me.txt").write_text("\n  ", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_file_speak_me([])
    assert "must not be empty" in capsys.readouterr().err

    assert not instantiated


def test_empty_wav_path_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    instantiated = False

    class FailLocalTTS:
        def __init__(self) -> None:
            nonlocal instantiated
            instantiated = True

    monkeypatch.setattr(gemini_live_audio, "PhononLocalTTS", FailLocalTTS)

    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_only_main(["--wav", "", "Hello"])
    assert "--wav path must not be empty" in capsys.readouterr().err

    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_only_main(["--list-voices", "--wav", ""])
    assert "--list-voices cannot be combined" in capsys.readouterr().err

    notes = tmp_path / "notes.txt"
    notes.write_text("Valid text", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_file_main(["--wav", "", str(notes)])
    assert "--wav path must not be empty" in capsys.readouterr().err

    monkeypatch.chdir(tmp_path)
    (tmp_path / "speak_me.txt").write_text("Valid text", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        gemini_live_audio.speak_file_speak_me(["--wav", "   "])
    assert "--wav path must not be empty" in capsys.readouterr().err

    assert not instantiated
