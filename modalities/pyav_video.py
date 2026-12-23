"""
PyAV video reader compatible with transformers' load_video(sample_indices_fn=...).

Many MP4/H.264 files have ``stream.frames == 0`` (nb_frames not in container). The
stock ``read_video_pyav`` then uses ``np.linspace(0, -1, n)``, so ``end_index`` is
``-1`` and the decode loop breaks before the first frame (``0 > -1``).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _infer_total_frames(container, stream) -> int:
    n = int(stream.frames or 0)
    if n > 0:
        return n
    if stream.duration and stream.time_base:
        dur_sec = float(stream.duration * stream.time_base)
        if stream.average_rate and dur_sec > 0:
            n = int(dur_sec * float(stream.average_rate) + 0.5)
            if n > 0:
                return n
    counted = sum(1 for _ in container.decode(video=0))
    container.seek(0)
    return max(1, counted)


def read_video_pyav_fixed(
    video_path,
    sample_indices_fn: Callable,
    **kwargs,
):
    from transformers.utils import requires_backends
    from transformers.video_utils import VideoMetadata

    requires_backends(read_video_pyav_fixed, ["av"])
    import av

    container = av.open(video_path)
    stream = container.streams.video[0]
    total_num_frames = _infer_total_frames(container, stream)

    video_fps = stream.average_rate
    duration = total_num_frames / float(video_fps) if video_fps else 0.0
    metadata = VideoMetadata(
        total_num_frames=int(total_num_frames),
        fps=float(video_fps) if video_fps else 0.0,
        duration=float(duration),
        video_backend="pyav",
        height=stream.height,
        width=stream.width,
    )

    indices = sample_indices_fn(metadata=metadata, **kwargs)
    indices = np.asarray(indices)
    want = {int(x) for x in indices.flatten().tolist()}
    end_index = max(want) if want else 0

    frames = []
    container.seek(0)
    for i, frame in enumerate(container.decode(video=0)):
        if i > end_index:
            break
        if i in want:
            frames.append(frame)
    container.close()

    if not frames:
        raise ValueError(
            f"PyAV decoded 0 frames for {video_path!r} (indices={indices!r}, "
            f"total_num_frames={total_num_frames})."
        )

    video = np.stack([x.to_ndarray(format="rgb24") for x in frames])
    metadata.frames_indices = indices
    return video, metadata
