"""
Convert a user audio file to a minimal MP4 for Qwen's ``video`` message type (frames only).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import config
import monitor
from modalities.speech import audio_to_video_mp4


def audio_path_to_temp_mp4(audio_path: str) -> str:
    """Return path to a temporary .mp4; caller must unlink when finished."""
    audio_path = str(audio_path)
    if not Path(audio_path).is_file():
        raise FileNotFoundError(audio_path)

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    monitor.mlog("audio", f"ffmpeg mux → {tmp.name!r}")
    with monitor.mtime("audio", "audio_to_video_mp4"):
        audio_to_video_mp4(audio_path, tmp.name)
    return tmp.name


def process_audio_file(audio_path: str) -> str:
    """Prepare audio for the model; returns path to a temp MP4."""
    print(config.PRINT_AUDIO_WRAPPING.format(path=audio_path))
    return audio_path_to_temp_mp4(audio_path)
