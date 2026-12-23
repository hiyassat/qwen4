# Qwen4-35B-A3B Multimodal Assistant

Single Hugging Face multimodal MoE checkpoint, **`Qwen/Qwen4-35B-A3B`** (~35B total / ~3.8B active + 20.5B PLE, 1M native context window), handles **text**, **images**, and **video** (including audio wrapped as a short MP4). Inference and caches stay **inside this project folder** (or route to local **Ollama** / **vLLM** / **SGLang** / **llama.cpp**).

## What runs locally

- **Chat / thinking**: `Qwen/Qwen4-35B-A3B` via `transformers>=5.24.0` (`AutoModelForMultimodalLM` + `AutoProcessor` + `tiktoken`) with adjustable `reasoning_effort` (`"xhigh"`, `"high"`, `"low"`, `"off"`) and `preserve_thinking=True`, or via local `ollama` (`qwen4:35b-a3b`) / `vLLM` / `SGLang`.
- **Microphone / audio files**: recorded or read as WAV (etc.), then either analyzed via **Omni Thinker** (`OMNI_USE_FOR_SPEECH_MODES=True`) or muxed with **ffmpeg** into a minimal black-video + AAC track MP4 (`video` modality).
- **“OCR” / documents**: send **images** / rasterized PDF pages directly to Qwen4 vision using Qwen4 non-thinking best-practice sampling (`temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5`).
- **Read aloud**: Qwen4 is text output only; replies save as UTF-8 **`.txt`** under `tts_output/` when requested.

## Layout (everything under the repo)

| Path | Purpose |
|------|---------|
| `hf_cache/` | Hugging Face Hub weights and processor files (`HF_HOME` points here). |
| `checkpoints/` | Reserved for future session features (currently unused). |
| `tts_output/` | Saved assistant replies (text). |

## Requirements

- **Python 3.10+** (required). **Python 3.8/3.9 cannot install `transformers>=5.24.0`**, which Qwen4 needs for `AutoModelForMultimodalLM` / `qwen4_moe`. Check with `python3 --version` before `pip install`.
- **Hardware / Backend options**:
  - **Full BF16 (`Qwen/Qwen4-35B-A3B`, ~114 GB)**: requires multi-GPU / H200-class VRAM (or large CPU RAM offload).
  - **Local 24 GB GPU + 64 GB RAM (e.g. RTX 3090)**: use `QWEN_BACKEND=ollama` with `ollama pull qwen4:35b-a3b` (~36 GB quantized GGUF with automatic GPU+CPU offload) or `vLLM` / `SGLang` / `llama-server`.
- **ffmpeg** on `PATH` (for mic/audio/video modes), e.g. `sudo apt install ffmpeg`.
- **PortAudio** (only for **mode 2 — microphone**): `sudo apt install libportaudio2` on Ubuntu/Debian (`portaudio19-dev` if needed).
- **tiktoken** (installed by `requirements.txt`): required by Qwen4's reference BPE chat encoder (`encoding_qwen4.py`).

## Setup

**Do not use `(base)` if it is Python 3.8** — `pip` will stay on 3.8 and `transformers>=4.52` will never install. Use one of the options below.

### Option A — Conda (best if `python3.11: command not found`)

Conda downloads Python for you; you do not need a system `python3.11` binary.

```bash
cd "/path/to/qwen 3-5"
conda create -n qwen python=3.12 -y
conda activate qwen
python -m pip install -U pip
pip install -r requirements.txt
```

Use `python=3.11` instead of `3.12` if you prefer. After `conda activate qwen`, run `python --version` and confirm **3.10 or newer**.

### Option B — `venv` (only if `python3.10`, `python3.11`, or `python3.12` exists)

```bash
cd "/path/to/qwen 3-5"
python3.12 -m venv .venv   # or python3.11 / python3.10
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

On Ubuntu, if those commands are missing: `sudo apt update && sudo apt install -y python3.12-venv` (or `python3.11-venv`), then retry.

If `transformers` is too old for Qwen4, upgrade per the [blog & model card](https://huggingface.co/blog/qwen4) (`transformers>=5.24.0`).

The first run with `QWEN_BACKEND=transformers` downloads **`Qwen/Qwen4-35B-A3B`** into `./hf_cache/`. Set `HF_TOKEN` if the Hub ever gates a dependency:

```bash
export HF_TOKEN=your_token_here
```

## Run

```bash
python app.py
```

Modes:

1. **Text** — plain chat.  
2. **Microphone** — record → MP4 → Qwen.  
3. **Audio file** — file → MP4 → Qwen (transcribe + summarize in one call).  
4. **Image** — image path → Qwen vision (extract / describe / summarize).  
5. **All-in-one** — optional **audio** + optional **image** + optional **transcript** + your **instruction** in a single Qwen call; reply saved under `tts_output/`. Paths and text can be preset in `config.py` (`COMBINED_*`, `@filename` = project folder).

## Configuration

Edit **`config.py`**:

- `MODEL_NAME` — default `Qwen/Qwen4-35B-A3B` (override via `QWEN_MODEL_NAME` env).
- `PROCESSOR_NAME` — default `Qwen/Qwen4-35B-A3B` (or `huggingface/Qwen4-35B-A3B-processor`).
- `QWEN_BACKEND` — `"transformers"` (default `AutoModelForMultimodalLM`), `"ollama"`, or `"openai_compatible"` (`vLLM`/`SGLang`/`llama-server`).
- `LAZY_MODEL_LOAD` — if `True` (default), weights load on the first request.
- `THINKING_MODE` & `REASONING_EFFORT` — Qwen4 reasoning effort (`"xhigh"`, `"high"`, `"low"`, `"off"`) and `PRESERVE_THINKING = True`.
- **Sampling Presets**:
  - Thinking (`xhigh`/`high`/`low`): `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`.
  - Non-thinking (`off` / OCR): `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`.
- `MAX_NEW_TOKENS` — output token cap (`2048` locally; up to `131072` final / `262144` reasoning within Qwen4's **1M** context).
- `VIDEO_LONGEST_EDGE` — default `25165824`; set `469762048` (~224k tokens) with `VIDEO_FPS=2` for long hour-scale videos.
- `INPUT_IDS_WARN_THRESHOLD` — `[mon]` warning when the prompt grows past this many tokens (video+image+long text explodes quickly).
- `MONITOR_LOGS` — enable `[mon …]` step/timing lines (`monitor.py`).
- **Mode 5 / file paths** — `COMBINED_AUDIO_PATH`, `COMBINED_IMAGE_PATH`, `COMBINED_TRANSCRIPT_TXT_PATH`, `COMBINED_TRANSCRIPT_INLINE`, `COMBINED_USER_TEXT`; also `PATH_AUDIO_FILE` / `PATH_IMAGE_FILE` for modes 3–4. See `resolve_input_path()` for `@` and relative paths.

## Troubleshooting

- **`python3.11: command not found`**: install a newer Python via **Option A (conda)** or Ubuntu packages (`python3.12-venv`), then create the env with **that** interpreter — do not fall back to `pip` on Python 3.8.
- **`No matching distribution found for transformers>=4.52`**: you are still on **Python 3.8** (or 3.9). Run `python --version` in the same shell where you `pip install`; it must be **3.10+**. Create a conda env or venv as above, then reinstall.
- **`PortAudio library not found` / mic mode fails**: install system PortAudio — `sudo apt install -y libportaudio2` (and if needed `portaudio19-dev`). Text, audio **file**, image, and combined modes do not need the microphone stack.
- **Why `[Device] cpu` when I have an NVIDIA GPU?** PyTorch is not “missing” CUDA — it is **refusing** to use the GPU because the **NVIDIA driver is older than the CUDA user-space libraries** bundled with your `torch` wheel. A typical case: `pip install torch` pulled a build for **CUDA 12.8 / 13.x**, while `nvidia-smi` reports driver **CUDA 12.7** (or lower). **Fix (pick one):** (1) **Upgrade the NVIDIA driver** to match the PyTorch/CUDA you installed; or (2) **Reinstall PyTorch** with a **lower CUDA tag** that your driver supports (e.g. `cu121` / `cu124`) using the command generator at [pytorch.org](https://pytorch.org) — uninstall `torch` and `torchvision` first, then install the matching pair.
- **Why does it “install” / load the model again every run?** `pip install` is **once**. What you see after that is **loading checkpoint shards from `./hf_cache/` into RAM** (and the first download only happens until the cache is full). **Each new `python app.py` process** must load weights again unless you keep a long-running server. Set `LAZY_MODEL_LOAD = True` in `config.py` (default) to show the menu first; weights load on the **first** chat request.
- **Out of memory**: shorter prompts, smaller `MAX_NEW_TOKENS`, or use a serving stack (vLLM / SGLang) per the official README on the Hub.
- **Multimodal + CPU takes 15+ minutes**: your logs showed **~27k input tokens** (video + image + long transcript) plus thousands of **new** tokens — each forward pass is huge on **CPU**. Shorten the transcript, set **`MULTIMODAL_VIDEO_NUM_FRAMES`** to **4**, lower **`MAX_NEW_TOKENS`**, set **`THINKING_MODE = False`**, split into text-only or image-only turns, or fix **GPU** so inference is not on CPU.
- **ffmpeg errors**: confirm `ffmpeg -version` works; check that your audio path is readable.
- **`torchvision.io` has no attribute read_video` / video decode errors**: install **PyAV** (`pip install av` — listed in `requirements.txt`). New `torchvision` removed `read_video`; Hugging Face falls back to it when `torchcodec` is missing unless PyAV is available.
- **Import errors for Qwen4 classes**: upgrade `transformers>=5.24.0` and install `tiktoken`.

All model behavior and weight URLs come from the **Qwen** organization on Hugging Face (`Qwen/Qwen4-35B-A3B`); local API integrations (`ollama`, `vLLM`, `SGLang`, `llama.cpp`) are also supported.
