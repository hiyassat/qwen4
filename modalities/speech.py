"""
Record audio locally, wrap it as a minimal MP4 (black video + soundtrack) for the
``video`` chat modality (sampled frames only in this HF stack—see config prompts).
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import config
import monitor
import soundfile as sf

try:
    import sounddevice as sd
except OSError:
    sd = None  # PortAudio not on system; listen_from_mic will explain


def _require_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError(config.FFMPEG_PATH_ERROR)


def audio_to_video_mp4(audio_path: str | Path, out_mp4: str | Path) -> None:
    """One black frame + audio → H.264/AAC MP4 (Qwen4 video modality)."""
    _require_ffmpeg()
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=640x480:r=1",
        "-i",
        str(audio_path),
        "-shortest",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(out_mp4),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {r.stderr or r.stdout}")


def listen_from_mic(timeout: int | None = None, mux_to_mp4: bool = True) -> str | None:
    """
    Record mono WAV at MIC_SAMPLE_RATE from config.

    - ``mux_to_mp4=True`` (default): ffmpeg → temp MP4; return ``.mp4`` path (Qwen4 video path).
    - ``mux_to_mp4=False``: return temp ``.wav`` path for Omni Thinker (caller must unlink).
    """
    if sd is None:
        raise RuntimeError(config.MIC_PORTAUDIO_MISSING)

    if timeout is None:
        timeout = config.MIC_RECORD_TIMEOUT_SECONDS
    sr = config.MIC_SAMPLE_RATE
    print(config.PRINT_MIC_LISTENING.format(timeout=timeout))

    try:
        frames = int(timeout * sr)
        monitor.mlog("mic", f"recording {frames} samples @ {sr} Hz mono")
        recording = sd.rec(frames, samplerate=sr, channels=1, dtype="float32")
        sd.wait()
    except KeyboardInterrupt:
        sd.stop()
        return None

    wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav.close()
    sf.write(wav.name, recording, sr)

    if not mux_to_mp4:
        monitor.mlog("mic", f"done mic wav={wav.name!r} (no mux)")
        return wav.name

    mp4 = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    mp4.close()
    try:
        monitor.mlog("mic", f"wav temp {wav.name!r} → mp4 {mp4.name!r}")
        audio_to_video_mp4(wav.name, mp4.name)
    finally:
        Path(wav.name).unlink(missing_ok=True)

    monitor.mlog("mic", f"done mic mp4={mp4.name!r}")
    return mp4.name


def speak_and_save(text: str, filename: str | None = None) -> Path:
    """
    Qwen4-35B-A3B does not ship a speech synthesizer. Save the reply as UTF-8 text
    under tts_output/ (same hook as before).
    """
    fn = filename or f"response_{int(time.time())}.txt"
    out_path = config.TTS_OUTPUT_DIR / fn
    monitor.mlog("tts", f"write reply {len(text)} chars → {out_path!r}")
    out_path.write_text(text, encoding="utf-8")
    print(config.PRINT_SAVED_TEXT_REPLY.format(path=out_path))
    return out_path
