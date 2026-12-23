"""
Load Qwen4-35B-A3B on first use: AutoModelForMultimodalLM + AutoProcessor.
Importing this module does not load weights; call ensure_loaded() before inference.
"""
import config  # loads first: sets HF_* before Hub / transformers

import torch
try:
    from transformers import AutoModelForMultimodalLM as _AutoMultimodalModel
except ImportError:
    from transformers import AutoModelForImageTextToText as _AutoMultimodalModel
from transformers import AutoProcessor

_processor = None
_model = None
_VIDEO_BACKEND_PATCHED = False


def _patch_transformers_video_backend() -> None:
    """
    Transformers 5.x defaults to torchcodec, then torchvision; torchvision 0.26+ removed
    read_video, so decoding breaks. Prefer torchcodec, then PyAV (pip package `av`).
    """
    global _VIDEO_BACKEND_PATCHED
    if _VIDEO_BACKEND_PATCHED:
        return

    import transformers.video_processing_utils as vpu
    from transformers.utils import is_av_available, is_torchcodec_available
    from transformers.video_utils import load_video

    def fetch_videos(self, video_url_or_urls, sample_indices_fn=None):
        if isinstance(video_url_or_urls, list):
            return list(
                zip(
                    *[
                        fetch_videos(self, x, sample_indices_fn=sample_indices_fn)
                        for x in video_url_or_urls
                    ]
                )
            )
        if is_torchcodec_available():
            backend = "torchcodec"
        elif is_av_available():
            backend = "pyav"
        else:
            raise ImportError(
                "Video inputs need PyAV or torchcodec. Install PyAV: pip install av"
            )
        return load_video(
            video_url_or_urls,
            backend=backend,
            sample_indices_fn=sample_indices_fn,
        )

    vpu.BaseVideoProcessor.fetch_videos = fetch_videos
    # PyAV: fix MP4s with stream.frames==0 (linspace(0,-1,n) → end_index -1 → no frames).
    import transformers.video_utils as vu
    from modalities.pyav_video import read_video_pyav_fixed

    vu.read_video_pyav = read_video_pyav_fixed
    vu.VIDEO_DECODERS["pyav"] = read_video_pyav_fixed

    _VIDEO_BACKEND_PATCHED = True
    import monitor

    monitor.mlog(
        "video",
        "fetch_videos patched → torchcodec if present, else PyAV "
        "(pyav: fixed zero nb_frames metadata)",
    )


# Patch as soon as this module is imported (before ensure_loaded), so video never hits broken torchvision.
_patch_transformers_video_backend()


def get_processor():
    if _processor is None:
        raise RuntimeError("Model not loaded; call ensure_loaded() first.")
    return _processor


def get_model():
    if _model is None:
        raise RuntimeError("Model not loaded; call ensure_loaded() first.")
    return _model


def unload() -> None:
    """Drop Qwen4 weights/processor from RAM/VRAM (e.g. before loading Omni)."""
    global _processor, _model
    import gc

    import torch

    if _model is not None:
        del _model
    if _processor is not None:
        del _processor
    _processor = None
    _model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_loaded() -> None:
    """
    Load processor + weights once per process. Files come from hf_cache/ (no re-download
    when the cache is complete); loading still maps the checkpoint into RAM — that is not
    a second pip install.
    """
    global _processor, _model
    import monitor

    backend = (getattr(config, "QWEN_BACKEND", "ollama") or "ollama").strip().lower()
    if backend != "transformers":
        monitor.mlog("model", f"skip local HF load (QWEN_BACKEND={backend!r})")
        return

    if _model is not None:
        monitor.mlog("model", "using already-loaded weights (skip load)")
        return

    try:
        import generation as _gen

        if hasattr(_gen, "unload_omni"):
            _gen.unload_omni()
    except Exception:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(config.PRINT_DEVICE.format(device=device))
    if device == "cuda":
        print(config.PRINT_GPU.format(name=torch.cuda.get_device_name(0)))
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(config.PRINT_VRAM.format(gb=gb))

    proc_name = (getattr(config, "PROCESSOR_NAME", None) or config.MODEL_NAME).strip()
    print(config.PRINT_LOAD_PROCESSOR)
    proc_extra: dict = {"trust_remote_code": True}
    mn = getattr(config, "PROCESSOR_MIN_PIXELS", None)
    mx = getattr(config, "PROCESSOR_MAX_PIXELS", None)
    if mn is not None and mx is not None:
        proc_extra["min_pixels"] = int(mn)
        proc_extra["max_pixels"] = int(mx)

    with monitor.mtime("model", f"AutoProcessor.from_pretrained({proc_name})"):
        try:
            _processor = AutoProcessor.from_pretrained(proc_name, **proc_extra)
        except TypeError:
            monitor.mlog(
                "model",
                "processor: min_pixels/max_pixels not supported; retrying without them",
            )
            _processor = AutoProcessor.from_pretrained(
                proc_name,
                trust_remote_code=True,
            )

    print(config.PRINT_LOAD_MODEL)
    load_kw = dict(dtype=dtype, trust_remote_code=True)
    attn = getattr(config, "MODEL_ATTN_IMPLEMENTATION", None)
    if attn:
        load_kw["attn_implementation"] = str(attn)

    with monitor.mtime("model", f"{_AutoMultimodalModel.__name__}.from_pretrained ({device})"):
        try:
            if device == "cuda":
                _model = _AutoMultimodalModel.from_pretrained(
                    config.MODEL_NAME,
                    device_map="auto",
                    **load_kw,
                )
            else:
                _model = _AutoMultimodalModel.from_pretrained(
                    config.MODEL_NAME,
                    **load_kw,
                ).to(device)
        except (TypeError, ValueError) as e:
            monitor.mlog("model", f"attn_implementation rejected ({e!r}); reloading without it")
            load_kw.pop("attn_implementation", None)
            if device == "cuda":
                _model = _AutoMultimodalModel.from_pretrained(
                    config.MODEL_NAME,
                    device_map="auto",
                    **load_kw,
                )
            else:
                _model = _AutoMultimodalModel.from_pretrained(
                    config.MODEL_NAME,
                    **load_kw,
                ).to(device)

    _model.eval()
    monitor.mlog("model", f"eval(); dtype={dtype}; device={device}")
    print(config.PRINT_MODEL_READY)
