"""Local offline text-to-speech powered by Gradium Phonon 31M EN (`ptts`)."""

from __future__ import annotations

import contextlib
import importlib
import sys
import wave
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self, cast

import numpy as np
import ptts
from numpy.typing import NDArray

DEFAULT_LOCAL_VOICE = "Easton"
DEFAULT_LOCAL_LANG = "en"
DEFAULT_NUM_THREADS = 4

_FALLBACK_VOICES: list[tuple[str, str]] = [("default", "Checkpoint default voice")]
_THREADS_CONFIGURED = False


class _AudioOutputStream(Protocol):
    def __enter__(self) -> Self: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> object: ...

    def write(self, data: NDArray[np.int16]) -> object: ...

    def abort(self) -> object: ...


class _SoundDeviceModule(Protocol):
    PortAudioError: type[Exception]

    def OutputStream(
        self,
        *,
        samplerate: int,
        channels: int,
        dtype: str,
    ) -> _AudioOutputStream: ...


def _configure_threads_once(num_threads: int) -> None:
    global _THREADS_CONFIGURED
    if not _THREADS_CONFIGURED:
        ptts.set_num_threads(num_threads)
        _THREADS_CONFIGURED = True


def _import_sounddevice() -> _SoundDeviceModule:
    try:
        module = importlib.import_module("sounddevice")
    except (ImportError, OSError) as exc:
        raise SystemExit(
            f"Error: local audio playback is unavailable ({exc}). "
            "Use --wav OUT.wav to synthesize speech to a WAV file instead."
        ) from None
    return cast(_SoundDeviceModule, module)


class PhononLocalTTS:
    """Lazy wrapper around `ptts.TTS` for local WAV export and streaming playback."""

    def __init__(
        self,
        *,
        lang: str = DEFAULT_LOCAL_LANG,
        num_threads: int = DEFAULT_NUM_THREADS,
        model: str | None = None,
        quant: str | None = None,
    ) -> None:
        if num_threads <= 0:
            raise ValueError("num_threads must be positive")
        self.lang = lang
        self.num_threads = num_threads
        self.model = model
        self.quant = quant
        self._tts: ptts.TTS | None = None

    def _get_tts(self) -> ptts.TTS:
        if self._tts is None:
            _configure_threads_once(self.num_threads)
            print(
                f"Loading local Phonon TTS model (lang={self.lang}; "
                "first run downloads ~99 MB to cache)...",
                file=sys.stderr,
                flush=True,
            )
            self._tts = ptts.TTS(
                model=self.model,
                quant=self.quant,
                lang=self.lang,
            )
        return self._tts

    @staticmethod
    def float32_to_pcm16(samples: NDArray[np.float32]) -> NDArray[np.int16]:
        """Clip float32 audio in [-1.0, 1.0], scale by 32767, round, and cast to int16."""
        sanitized = np.nan_to_num(
            np.asarray(samples, dtype=np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        clipped = np.clip(sanitized, -1.0, 1.0)
        return np.ascontiguousarray(np.rint(clipped * 32767.0), dtype=np.int16)

    @staticmethod
    def list_english_voices() -> list[tuple[str, str]]:
        """Return deduplicated English voices from the Phonon catalog, with offline fallback."""
        try:
            catalog = ptts.catalog_voices()
        except (OSError, LookupError, RuntimeError, ValueError) as exc:
            print(
                f"Warning: could not load Phonon voice catalog ({exc}); "
                "falling back to checkpoint default voice.",
                file=sys.stderr,
            )
            return list(_FALLBACK_VOICES)

        voices: list[tuple[str, str]] = []
        seen: set[str] = set()
        for entry in catalog:
            if entry.get("language") != "en":
                continue
            raw_name = (entry.get("name") or "").strip()
            if not raw_name or raw_name in seen:
                continue
            seen.add(raw_name)
            description = " ".join((entry.get("description") or "").split()) or "-"
            voices.append((raw_name, description))

        if not voices:
            print(
                "Warning: no English voices found in Phonon catalog; "
                "falling back to checkpoint default voice.",
                file=sys.stderr,
            )
            return list(_FALLBACK_VOICES)

        return voices

    @staticmethod
    def format_local_voice_catalog(
        voices: Sequence[tuple[str, str]] | None = None,
    ) -> str:
        """Render the local voice catalog as an aligned `Voice  Description` table."""
        entries = list(
            PhononLocalTTS.list_english_voices() if voices is None else voices
        )
        voice_width = max([len("Voice"), *(len(name) for name, _ in entries)])
        header = f"{'Voice':<{voice_width}}  Description"
        separator = f"{'-' * voice_width}  {'-' * len('Description')}"
        rows = [f"{name:<{voice_width}}  {description}" for name, description in entries]
        return "\n".join([header, separator, *rows])

    def synthesize_to_wav(
        self,
        text: str,
        output_wav: str | Path,
        *,
        voice: str = DEFAULT_LOCAL_VOICE,
    ) -> Path:
        """Synthesize text directly to a native-rate mono PCM16 WAV file."""
        tts = self._get_tts()
        try:
            samples = tts.synth(text, voice=voice)
        except LookupError as exc:
            raise SystemExit(
                f"Error: {exc}. Run --list-voices to see available voices."
            ) from None
        pcm16 = self.float32_to_pcm16(samples)
        out_path = Path(output_wav)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(tts.sample_rate)
            wf.writeframes(pcm16.astype("<i2", copy=False).tobytes())
        duration_s = len(pcm16) / float(tts.sample_rate) if tts.sample_rate > 0 else 0.0
        print(
            f"Wrote WAV: {out_path} ({duration_s:.2f}s, {tts.sample_rate} Hz, voice={voice})"
        )
        return out_path

    def speak(self, text: str, *, voice: str = DEFAULT_LOCAL_VOICE) -> None:
        """Stream synthesized audio chunks directly to the local audio output device."""
        sd = _import_sounddevice()
        portaudio_error = getattr(sd, "PortAudioError", OSError)
        audio_errors: tuple[type[BaseException], ...] = (
            (OSError, RuntimeError, ValueError, portaudio_error)
            if isinstance(portaudio_error, type) and issubclass(portaudio_error, BaseException)
            else (OSError, RuntimeError, ValueError)
        )

        tts = self._get_tts()
        try:
            with tts.stream(text, voice=voice) as audio_stream:
                try:
                    stream_ctx = sd.OutputStream(
                        samplerate=audio_stream.sample_rate,
                        channels=1,
                        dtype="int16",
                    )
                    output_stream = stream_ctx.__enter__()
                except audio_errors as exc:
                    raise SystemExit(
                        f"Error: audio playback failed ({exc}). "
                        "Use --wav OUT.wav to synthesize speech to a WAV file instead."
                    ) from None

                exc_info: tuple[
                    type[BaseException] | None,
                    BaseException | None,
                    TracebackType | None,
                ] = (None, None, None)
                aborted = False
                try:
                    for chunk in audio_stream:
                        if chunk.size == 0:
                            continue
                        pcm16 = self.float32_to_pcm16(chunk)
                        try:
                            output_stream.write(pcm16)
                        except audio_errors as exc:
                            raise SystemExit(
                                f"Error: audio playback failed ({exc}). "
                                "Use --wav OUT.wav to synthesize speech to a WAV file instead."
                            ) from None
                except KeyboardInterrupt:
                    aborted = True
                    exc_info = sys.exc_info()
                    with contextlib.suppress(*audio_errors):
                        output_stream.abort()
                    raise
                except BaseException:
                    exc_info = sys.exc_info()
                    raise
                finally:
                    try:
                        stream_ctx.__exit__(*exc_info)
                    except audio_errors as exc:
                        if not aborted and exc_info[0] is None:
                            raise SystemExit(
                                f"Error: audio playback failed ({exc}). "
                                "Use --wav OUT.wav to synthesize speech to a WAV file instead."
                            ) from None
        except LookupError as exc:
            raise SystemExit(
                f"Error: {exc}. Run --list-voices to see available voices."
            ) from None
        except KeyboardInterrupt:
            print("\nPlayback interrupted.", file=sys.stderr)
            raise SystemExit(130) from None


float32_to_pcm16 = PhononLocalTTS.float32_to_pcm16
list_english_voices = PhononLocalTTS.list_english_voices
format_local_voice_catalog = PhononLocalTTS.format_local_voice_catalog


def speak_local_main(argv: Sequence[str] | None = None) -> None:
    """Entry point for `speakl`: local Phonon TTS via `speaks --local`."""
    from experiments.gemini_live_audio import speak_only_main

    forwarded = list(sys.argv[1:] if argv is None else argv)
    speak_only_main(["--local", *forwarded])
