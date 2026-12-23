import os
from pathlib import Path

# ── Project root: all Hub weights + app artifacts live under this tree ───────
PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_input_path(raw: str) -> str:
    """
    Turn config or typed paths into a real filesystem path.

    - Leading ``@`` means "file next to this project" (same folder as config.py).
    - A bare filename like ``ايمن عدس.wav`` is also looked up under PROJECT_ROOT
      if it is not already an absolute path and not found relative to CWD.
    - Absolute paths and existing relative paths are left as-is (resolved).
    """
    s = (raw or "").strip()
    if not s:
        return ""
    if s.startswith("@"):
        s = s[1:].lstrip()
    if not s:
        return ""
    p = Path(s)
    if p.is_absolute():
        return str(p.resolve())
    if p.is_file():
        return str(p.resolve())
    under = PROJECT_ROOT / s
    return str(under.resolve())


HF_CACHE = PROJECT_ROOT / "hf_cache"
HF_CACHE.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE)
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE)
os.environ["HF_DATASETS_CACHE"] = str(HF_CACHE)

# ── Single Qwen checkpoint (text + image + video frames in one model) ───────
MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen4-35B-A3B")
# Processor / tokenizer repo: Qwen/Qwen4-35B-A3B (reference tiktoken + encoding_qwen4.py,
# trust_remote_code=True) or huggingface/Qwen4-35B-A3B-processor (Jinja compatibility).
PROCESSOR_NAME = os.environ.get("QWEN_PROCESSOR_NAME", MODEL_NAME)
# Backend routing for local Qwen4 execution:
#   "ollama"             -> local Ollama server (default: single pre-pulled qwen4:35b-a3b)
#   "transformers"       -> AutoModelForMultimodalLM + AutoProcessor (in-process, ~114 GB)
#   "openai_compatible"  -> vLLM / SGLang / llama.cpp server / Qwen Cloud (/v1/chat/completions)
QWEN_BACKEND = os.environ.get("QWEN_BACKEND", "ollama").strip().lower()
QWEN_OLLAMA_BASE_URL = os.environ.get("QWEN_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
QWEN_OLLAMA_MODEL = os.environ.get("QWEN_OLLAMA_MODEL", "qwen4:35b-a3b")
OLLAMA_NUM_CTX = int(os.environ.get("QWEN_OLLAMA_NUM_CTX", "65536"))
QWEN_OPENAI_BASE_URL = os.environ.get("QWEN_OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
QWEN_OPENAI_API_KEY = os.environ.get("QWEN_OPENAI_API_KEY", "EMPTY")
# Attention implementation: "sdpa" (default) or "flash_attention_2". None = transformers default.
MODEL_ATTN_IMPLEMENTATION = "sdpa"
# Qwen4 ViT uses 16x16 patches with 2x2 spatial merge -> 32x32 (1024) pixels per visual token.
# preprocessor_config.json defaults: shortest_edge=65536 (64*32*32), longest_edge=16777216.
# ChartoGraphy / dense OCR benchmark uses min_pixels=4096*32*32. Set both to None to skip kwargs.
PROCESSOR_MIN_PIXELS = 64 * 32 * 32
PROCESSOR_MAX_PIXELS = 4096 * 32 * 32
# Long Video Understanding (Qwen4 best practice):
# Default video longest_edge=25165824; set 469762048 (~224k video tokens) for hour-scale video.
VIDEO_SHORTEST_EDGE = 4096
VIDEO_LONGEST_EDGE = 25165824
VIDEO_FPS = 2
VIDEO_DO_SAMPLE_FRAMES = True
# ASR / speech: Qwen4-35B-A3B is AutoModelForMultimodalLM (text + image + video). The
# processor never feeds raw audio or MP3/AAC waveforms—only images and sampled video
# pixels. Qwen’s public speech models are separate checkpoints (e.g. Qwen3-Omni-*,
# Qwen2.5-Omni-3B) with their own processors and audio encoders. For “listen to this file”
# with Qwen4: use Omni Thinker, or mode 5 + a transcript .txt.
LAZY_MODEL_LOAD = True  # True: load weights on first chat(); False: load at startup

# ── Qwen3 Omni MoE / Qwen2.5-Omni (Thinker) — real audio for mic / audio-file ─
# Speech+vision Omni uses Qwen3-Omni-* (MoE) or Qwen2.5-Omni-3B.
OMNI_USE_FOR_SPEECH_MODES = True
OMNI_FAMILY = "qwen3"  # "qwen3" | "qwen2_5"
OMNI_MODEL_NAME = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
OMNI_UNLOAD_QWEN_FOR_OMNI = True
OMNI_UNLOAD_QWEN35_FOR_OMNI = OMNI_UNLOAD_QWEN_FOR_OMNI  # backward-compatible alias
OMNI_MAX_NEW_TOKENS = 512
# librosa.load(..., duration=) cap; None = full file (long files = huge padding / OOM risk).
OMNI_MAX_AUDIO_SECONDS = 120.0
OMNI_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
    "perceiving auditory and visual inputs, as well as generating text and speech."
)
OMNI_AUDIO_FILE_USER_TASK = (
    "Listen to the audio. Transcribe speech if present, summarize content, "
    "and note tone or intent. If the clip is non-speech, describe what you hear."
)
OMNI_MIC_USER_TASK = (
    "The user spoke into the microphone. Transcribe and answer in Arabic if they spoke Arabic, "
    "otherwise match the spoken language. Summarize if there is no clear question."
)
PRINT_OMNI_LOADING = "[Omni] Loading {model} (Thinker, device={device})…"
PRINT_OMNI_READY = "[✓] Omni Thinker ready (real audio input)."
PRINT_OMNI_MODE_HINT = (
    "\n[i] Speech modes use Omni Thinker (Qwen3 Omni MoE or Qwen2.5-Omni per OMNI_FAMILY), "
    "not Qwen4-35B-A3B video frames.\n"
)
PRINT_DEFERRED_MODEL_LOAD = (
    "Weights load on first request (from ./hf_cache/ or configured QWEN_BACKEND)."
)
# ── Qwen4 Thinking Control & 1M Context Budget ───────────────────────────────
THINKING_MODE = True
# Qwen4 reasoning_effort levels: "xhigh" | "high" (default) | "low" | "off"
REASONING_EFFORT = os.environ.get("QWEN_REASONING_EFFORT", "high")
PRESERVE_THINKING = True  # on by default in Qwen4
NATIVE_CONTEXT_LENGTH = 1048576  # 1M native context window
REASONING_MAX_TOKENS_CAP = 262144  # recommended reasoning cap within 1M context
FINAL_RESPONSE_MAX_TOKENS_CAP = 131072  # recommended final output cap within 1M context
# Default local generation budget (increase up to 131072+ on vLLM / SGLang / high-VRAM servers).
MAX_NEW_TOKENS = 2048
# Sample this many frames per video when capping locally (None = fps=VIDEO_FPS / Qwen4 default).
MULTIMODAL_VIDEO_NUM_FRAMES = 8
# Log a warning via monitor when prompt length (input_ids) exceeds this.
INPUT_IDS_WARN_THRESHOLD = 32768

# monitor.py — extra [mon …] step/timing prints on stderr stream (same console)
MONITOR_LOGS = True
# generation.py — stream decoded tokens to stdout during model.generate
STREAM_GENERATION_STDOUT = True

# ── Qwen4 Official Sampling Presets (Hugging Face Blog & Model Card) ──────────
# Thinking Mode (reasoning_effort in "xhigh" | "high" | "low"):
#   temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0
GEN_DO_SAMPLE = True
GEN_TEMPERATURE = 1.0
GEN_TOP_P = 0.95
GEN_TOP_K = 20
GEN_MIN_P = 0.0
GEN_PRESENCE_PENALTY = 0.0
GEN_REPETITION_PENALTY = 1.0

# Non-Thinking Mode (reasoning_effort="off" / enable_thinking=False):
#   temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
NON_THINKING_TEMPERATURE = 0.7
NON_THINKING_TOP_P = 0.80
NON_THINKING_TOP_K = 20
NON_THINKING_MIN_P = 0.0
NON_THINKING_PRESENCE_PENALTY = 1.5
NON_THINKING_REPETITION_PENALTY = 1.0

THINKING_PREVIEW_MAX_CHARS = 400
THINKING_SEPARATOR_LINE = "─" * 50
THINKING_PREVIEW_LABEL = "[Thinking preview]"

# model_loader.py console
PRINT_DEVICE = "[Device] {device}"
PRINT_GPU = "[GPU] {name}"
PRINT_VRAM = "[VRAM] {gb:.1f} GB"
PRINT_LOAD_PROCESSOR = "[*] Loading processor..."
PRINT_LOAD_MODEL = "[*] Loading model..."
PRINT_MODEL_READY = "[✓] Model ready."

# modalities/audio.py
PRINT_AUDIO_WRAPPING = "[Audio] Wrapping for Qwen video input: {path}"


HF_CACHE = PROJECT_ROOT / "hf_cache"
HF_CACHE.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE)
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE)
os.environ["HF_DATASETS_CACHE"] = str(HF_CACHE)

# ── Single Qwen checkpoint (text + image + video frames in one model) ───────
MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen4-35B-A3B")
# Processor / tokenizer repo: Qwen/Qwen4-35B-A3B (reference tiktoken + encoding_qwen4.py,
# trust_remote_code=True) or huggingface/Qwen4-35B-A3B-processor (Jinja compatibility).
PROCESSOR_NAME = os.environ.get("QWEN_PROCESSOR_NAME", MODEL_NAME)
# Backend routing for local Qwen4 execution:
#   "ollama"             -> local Ollama server (default: single pre-pulled qwen4:35b-a3b)
#   "transformers"       -> AutoModelForMultimodalLM + AutoProcessor (in-process, ~114 GB)
#   "openai_compatible"  -> vLLM / SGLang / llama.cpp server / Qwen Cloud (/v1/chat/completions)
QWEN_BACKEND = os.environ.get("QWEN_BACKEND", "ollama").strip().lower()
QWEN_OLLAMA_BASE_URL = os.environ.get("QWEN_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
QWEN_OLLAMA_MODEL = os.environ.get("QWEN_OLLAMA_MODEL", "qwen4:35b-a3b")
OLLAMA_NUM_CTX = int(os.environ.get("QWEN_OLLAMA_NUM_CTX", "65536"))
QWEN_OPENAI_BASE_URL = os.environ.get("QWEN_OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
QWEN_OPENAI_API_KEY = os.environ.get("QWEN_OPENAI_API_KEY", "EMPTY")
# Attention implementation: "sdpa" (default) or "flash_attention_2". None = transformers default.
MODEL_ATTN_IMPLEMENTATION = "sdpa"
# Qwen4 ViT uses 16x16 patches with 2x2 spatial merge -> 32x32 (1024) pixels per visual token.
# preprocessor_config.json defaults: shortest_edge=65536 (64*32*32), longest_edge=16777216.
# ChartoGraphy / dense OCR benchmark uses min_pixels=4096*32*32. Set both to None to skip kwargs.
PROCESSOR_MIN_PIXELS = 64 * 32 * 32
PROCESSOR_MAX_PIXELS = 4096 * 32 * 32
# Long Video Understanding (Qwen4 best practice):
# Default video longest_edge=25165824; set 469762048 (~224k video tokens) for hour-scale video.
VIDEO_SHORTEST_EDGE = 4096
VIDEO_LONGEST_EDGE = 25165824
VIDEO_FPS = 2
VIDEO_DO_SAMPLE_FRAMES = True
# ASR / speech: Qwen4-35B-A3B is AutoModelForMultimodalLM (text + image + video). The
# processor never feeds raw audio or MP3/AAC waveforms—only images and sampled video
# pixels. Qwen’s public speech models are separate checkpoints (e.g. Qwen3-Omni-*,
# Qwen2.5-Omni-3B) with their own processors and audio encoders. For “listen to this file”
# with Qwen4: use Omni Thinker, or mode 5 + a transcript .txt.
LAZY_MODEL_LOAD = True  # True: load weights on first chat(); False: load at startup

# ── Qwen3 Omni MoE / Qwen2.5-Omni (Thinker) — real audio for mic / audio-file ─
# Speech+vision Omni uses Qwen3-Omni-* (MoE) or Qwen2.5-Omni-3B.
OMNI_USE_FOR_SPEECH_MODES = True
OMNI_FAMILY = "qwen3"  # "qwen3" | "qwen2_5"
OMNI_MODEL_NAME = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
OMNI_UNLOAD_QWEN_FOR_OMNI = True
OMNI_UNLOAD_QWEN35_FOR_OMNI = OMNI_UNLOAD_QWEN_FOR_OMNI  # backward-compatible alias
OMNI_MAX_NEW_TOKENS = 512
# librosa.load(..., duration=) cap; None = full file (long files = huge padding / OOM risk).
OMNI_MAX_AUDIO_SECONDS = 120.0
OMNI_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
    "perceiving auditory and visual inputs, as well as generating text and speech."
)
OMNI_AUDIO_FILE_USER_TASK = (
    "Listen to the audio. Transcribe speech if present, summarize content, "
    "and note tone or intent. If the clip is non-speech, describe what you hear."
)
OMNI_MIC_USER_TASK = (
    "The user spoke into the microphone. Transcribe and answer in Arabic if they spoke Arabic, "
    "otherwise match the spoken language. Summarize if there is no clear question."
)
PRINT_OMNI_LOADING = "[Omni] Loading {model} (Thinker, device={device})…"
PRINT_OMNI_READY = "[✓] Omni Thinker ready (real audio input)."
PRINT_OMNI_MODE_HINT = (
    "\n[i] Speech modes use Omni Thinker (Qwen3 Omni MoE or Qwen2.5-Omni per OMNI_FAMILY), "
    "not Qwen4-35B-A3B video frames.\n"
)
PRINT_DEFERRED_MODEL_LOAD = (
    "Weights load on first request (from ./hf_cache/ or configured QWEN_BACKEND)."
)
# ── Qwen4 Thinking Control & 1M Context Budget ───────────────────────────────
THINKING_MODE = True
# Qwen4 reasoning_effort levels: "xhigh" | "high" (default) | "low" | "off"
REASONING_EFFORT = os.environ.get("QWEN_REASONING_EFFORT", "high")
PRESERVE_THINKING = True  # on by default in Qwen4
NATIVE_CONTEXT_LENGTH = 1048576  # 1M native context window
REASONING_MAX_TOKENS_CAP = 262144  # recommended reasoning cap within 1M context
FINAL_RESPONSE_MAX_TOKENS_CAP = 131072  # recommended final output cap within 1M context
# Default local generation budget (increase up to 131072+ on vLLM / SGLang / high-VRAM servers).
MAX_NEW_TOKENS = 2048
# Sample this many frames per video when capping locally (None = fps=VIDEO_FPS / Qwen4 default).
MULTIMODAL_VIDEO_NUM_FRAMES = 8
# Log a warning via monitor when prompt length (input_ids) exceeds this.
INPUT_IDS_WARN_THRESHOLD = 32768

# monitor.py — extra [mon …] step/timing prints on stderr stream (same console)
MONITOR_LOGS = True
# generation.py — stream decoded tokens to stdout during model.generate
STREAM_GENERATION_STDOUT = True

# ── Qwen4 Official Sampling Presets (Hugging Face Blog & Model Card) ──────────
# Thinking Mode (reasoning_effort in "xhigh" | "high" | "low"):
#   temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0
GEN_DO_SAMPLE = True
GEN_TEMPERATURE = 1.0
GEN_TOP_P = 0.95
GEN_TOP_K = 20
GEN_MIN_P = 0.0
GEN_PRESENCE_PENALTY = 0.0
GEN_REPETITION_PENALTY = 1.0

# Non-Thinking Mode (reasoning_effort="off" / enable_thinking=False):
#   temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
NON_THINKING_TEMPERATURE = 0.7
NON_THINKING_TOP_P = 0.80
NON_THINKING_TOP_K = 20
NON_THINKING_MIN_P = 0.0
NON_THINKING_PRESENCE_PENALTY = 1.5
NON_THINKING_REPETITION_PENALTY = 1.0

THINKING_PREVIEW_MAX_CHARS = 400
THINKING_SEPARATOR_LINE = "─" * 50
THINKING_PREVIEW_LABEL = "[Thinking preview]"

# model_loader.py console
PRINT_DEVICE = "[Device] {device}"
PRINT_GPU = "[GPU] {name}"
PRINT_VRAM = "[VRAM] {gb:.1f} GB"
PRINT_LOAD_PROCESSOR = "[*] Loading processor..."
PRINT_LOAD_MODEL = "[*] Loading model..."
PRINT_MODEL_READY = "[✓] Model ready."

# modalities/audio.py
PRINT_AUDIO_WRAPPING = "[Audio] Wrapping for Qwen video input: {path}"
# Mic / audio-file modes: remind user this checkpoint has no audio encoder.
PRINT_SPEECH_MODEL_LIMITATION = (
    "\n[i] Qwen4-35B-A3B (this app): no raw audio input—only video frames. "
    "For speech→text use mode 5 + transcript, or Qwen3-Omni / Qwen2.5-Omni.\n"
)

# ── App output dirs (under project) ───────────────────────────────────────────
TTS_OUTPUT_DIR = PROJECT_ROOT / "tts_output"
TTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ── Session id hashing ───────────────────────────────────────────────────────
SESSION_HASH_MOD_AUDIO = 9999
SESSION_HASH_MOD_COMBO = 999999

# ── Microphone / audio mux (modalities.speech) ───────────────────────────────
MIC_SAMPLE_RATE = 16000
MIC_RECORD_TIMEOUT_SECONDS = 15
PRINT_MIC_LISTENING = "\n[🎤] Listening for up to {timeout}s... (Ctrl+C to stop early)"
PRINT_SAVED_TEXT_REPLY = "[Saved text reply] {path}"
FFMPEG_PATH_ERROR = (
    "ffmpeg is not on PATH. Install it (e.g. apt install ffmpeg) — "
    "used only to mux mic/file audio into a short MP4 for Qwen video input."
)
# Mode 2 (microphone): sounddevice needs system PortAudio (libportaudio).
MIC_PORTAUDIO_MISSING = (
    "PortAudio is not installed (sounddevice cannot load). Microphone mode needs it.\n"
    "Ubuntu/Debian: sudo apt update && sudo apt install -y libportaudio2\n"
    "If that is not enough: sudo apt install -y portaudio19-dev\n"
    "Then restart the app. Other modes (text, audio, image, PDF, video, combined) work without it."
)

# ── CLI / menu (app.py) ───────────────────────────────────────────────────────
APP_TITLE = "=== Qwen4-35B-A3B local assistant ==="
PROMPT_SELECT_MODE = "\nSelect mode: "
MSG_INVALID_CHOICE = "Invalid choice."

MODE_LABELS = {
    "1": "Text chat",
    "2": "Microphone input",
    "3": "Audio file",
    "4": "Image analysis (Qwen vision)",
    "5": "Audio + image + transcript + text → Qwen",
    "6": "PDF → page images → OCR / Qwen vision",
    "7": "Video file (frames) → Qwen vision",
    "8": "Government policy check (document vs public/private policy)",
    "9": "Custom image/PDF + your own prompt (dynamic)",
}

PROMPT_TEXT_CHAT_SAVE = "\nSave reply to file? (y/n): "
PROMPT_PATH_AUDIO_FILE = "Path to audio file: "
PROMPT_PATH_IMAGE_FILE = "Path to image file: "
PROMPT_PATH_CUSTOM_IMAGE = "Path to image or PDF file: "
PROMPT_CUSTOM_IMAGE_PROMPT_FILE = (
    "Path to custom prompt .txt (optional; Enter to type prompt instead): "
)
PROMPT_CUSTOM_IMAGE_INLINE = "Custom prompt for this image (Enter to use config/CUSTOM_IMAGE_USER_PROMPT): "
PROMPT_PATH_PDF_FILE = "Path to PDF file: "
PROMPT_PATH_VIDEO_FILE = "Path to video file (e.g. .mp4): "
PROMPT_PATH_GOV_DOCUMENT = "Path to document to verify (.pdf, .txt, or .docx): "
PROMPT_GOV_POLICY_PUBLIC = (
    "Path(s) to public policy files (.txt, .docx, .pdf, images); use ; between multiple paths: "
)
PROMPT_GOV_POLICY_PRIVATE = (
    "Path(s) to private policy files (.txt, .docx, .pdf, images); use ; between multiple paths: "
)
PROMPT_PDF_USER_TEXT = "Instruction (optional, Enter for default OCR task): "
PROMPT_VIDEO_USER_TEXT = "Instruction (optional, Enter for default video task): "

PROMPT_COMBINED_AUDIO = "Audio file path (optional, Enter to skip): "
PROMPT_COMBINED_IMAGE = "Image file path for OCR / vision (optional, Enter to skip): "
PROMPT_COMBINED_TRANSCRIPT_FILE = "Transcript .txt path (optional, Enter to skip): "
PROMPT_COMBINED_TRANSCRIPT_INLINE = "Or one-line transcript (optional, Enter to skip): "
PROMPT_COMBINED_USER_TEXT = "Your question / instruction: "

MSG_MIC_NO_RECORDING = "[!] No recording."
MSG_COMBINED_TRANSCRIPT_NOT_FOUND = "[!] Transcript file not found: {path}"
MSG_COMBINED_NEED_INPUT = (
    "[!] Provide at least one of: audio path, image path, or instruction."
)
MSG_COMBINED_IMAGE_NOT_FOUND = "[!] Image not found: {path}"
MSG_PDF_NOT_FOUND = "[!] PDF not found: {path}"
MSG_VIDEO_NOT_FOUND = "[!] Video not found: {path}"
MSG_PATH_EMPTY = "[!] No file path given."
MSG_CUSTOM_IMAGE_PROMPT_EMPTY = "[!] Custom image mode needs a prompt (set CUSTOM_IMAGE_USER_PROMPT or CUSTOM_IMAGE_PROMPT_FILE in config, or enter at runtime)."
MSG_CUSTOM_IMAGE_NOT_FOUND = "[!] Image/PDF not found: {path}"
MSG_CUSTOM_PDF_NO_PAGES = "[!] PDF has no pages to process: {path}"
MSG_GOV_POLICY_NOT_FOUND = "[!] Policy file not found: {path}"
MSG_GOV_DOCUMENT_NOT_FOUND = "[!] Document not found: {path}"
MSG_GOV_FILE_NOT_FOUND = "[!] File not found: {path}"
MSG_GOV_UNSUPPORTED_DOCUMENT = "[!] Unsupported document type (use .pdf, .txt, or .docx): {path}"

PRINT_QWEN_PREFIX = "\n[Qwen]: "
PRINT_QWEN_SUMMARY = "\n[Qwen summary]: "
PRINT_QWEN_IMAGE = "\n[Qwen image analysis]: "
PRINT_QWEN_CUSTOM_IMAGE = "\n[Qwen custom image]: "
PRINT_QWEN_PDF = "\n[Qwen PDF / OCR]: "
PRINT_QWEN_VIDEO = "\n[Qwen video]: "
PRINT_SAVED = "[✓] Response saved: {path}"
PRINT_SAVED_COMBO = "[✓] Reply saved (UTF-8 text): {path}"

# ── System & task prompts (prompts.py) ────────────────────────────────────────
DEFAULT_SYSTEM_TEXT = "You are a helpful assistant."

SYSTEM_ARABIC = (
    "أنت مساعد ذكي متخصص في اللغة العربية. أجب دائماً باللغة العربية "
    "بأسلوب واضح ومفيد."
)

MIC_VIDEO_USER_TASK = (
    "تأمل المقطع المرئي (إطارات الفيديو) وأجب بالعربية. إذا كانت الصورة ثابتة أو سوداء "
    "والمحتوى غير واضح بصرياً، قل ذلك بوضوح ولا تخترع نصاً مسموعاً."
)

AUDIO_FILE_SYSTEM = (
    "You analyze short clips. You only receive sampled video frames from the file "
    "(often a static or black image when the source was audio-only); there is no raw audio. "
    "Infer what you reasonably can from visuals; state clearly if content is not visible."
)
AUDIO_FILE_USER_TASK = (
    "This clip may be audio muxed as video (black frames). From what you can see in the frames:\n"
    "1. Note if there is visible action or on-screen text.\n"
    "2. If the clip appears non-informative visually, say so and avoid inventing a transcript.\n"
    "3. Summarize any concrete visual information."
)

IMAGE_OCR_SYSTEM = (
    "You are an expert at reading and interpreting text in images. "
    "You handle Arabic and English text."
)
IMAGE_OCR_USER_TASK = (
    "Extract all visible text exactly as written. Do not translate, summarize, rewrite, "
    "or fix wording. Preserve line breaks, punctuation, symbols, and numeric forms as-is. "
    "For mixed Arabic/English text, keep original token order exactly."
)

# Eqraa_ocr-style layout OCR (Arabic + structure); heavy rules live in user content.
PDF_OCR_SYSTEM = (
    "You are a precise OCR engine. Follow the user's instructions exactly; output raw text "
    "only unless asked otherwise. You handle Arabic and English."
)
# Verbatim layout rules (ported from Eqraa_ocr ocr_processor.ARABIC_LAYOUT_INSTRUCTION).
PDF_OCR_LAYOUT_INSTRUCTION = (
    "أنت نظام نسخ (OCR) دقيق. انسخ كل ما يظهر في الصورة نصاً خاماً "
    "وبالضبط كما هو، مع المحافظة على التخطيط والمحاذاة، وبدون أي شرح أو تنسيق إضافي.\n\n"
    "متطلبات حاسمة:\n"
    "0) لا تترجم ولا تُصلِح ولا تُلخّص. انسخ كل شيء مرئي (النصوص، الأختام، الترويسات...)\n"
    "1) حافِظ على فواصل الأسطر تماماً كما تظهر. لا تُضِف أسطرًا ولا تحذف.\n"
    "2) استخدم المسافة U+0020 فقط للمحاذاة الأفقية. لا تستخدم tab. لا تدمج المسافات "
    "المتتالية ولا تحذف المسافات في بدايات/نهايات الأسطر.\n"
    "3) النص العربي من اليمين إلى اليسار: أضِف علامة الاتجاه RLM (U+200F) في بداية كل "
    "سطر عربي، واستعملها قبل علامات الترقيم أو الرموز المحايدة داخل السطر لضمان ترتيبها الصحيح. "
    "لا تُبدّل ترتيب الأعمدة أو الكلمات.\n"
    "4) حافِظ على التشكيل (الفتحة/الضمة/الكسرة…)، الكشيدة U+0640، الهمزات، والنقاط؛ "
    "ممنوع أي تطبيع حروفي (لا تحويل ى↔ي أو ة↔ه).\n"
    "5) انسخ الأرقام والرموز كما هي في الصورة (هندية/عربية، الفواصل، العلامات). لا تغيّر الصيغة.\n"
    "6) كل ما يشبه الجداول (جدول صريح، أعمدة محاذاة، نموذج حقول، كشف حساب، دفتر أستاذ، "
    "قائمة بعناوين وقيم، أو شبكة غير مكتملة) عامله كجدول. حافظ على الصفوف والأعمدة بالترتيب "
    "تماماً. لا تنقل أي قيمة إلى صف/عمود آخر.\n"
    "6.1) إذا كانت الحدود واضحة، استخدم محارف أحادية العرض ─ │ ┌ ┐ └ ┘ كما تظهر. "
    "إذا كانت الحدود مكسورة/خفيفة/غير موجودة، فاستخدم محاذاة بالمسافات فقط بدون اختراع حدود.\n"
    "6.2) لا تطبع خطوط الزخرفة الأفقية الطويلة الفارغة. تجاهلها إذا كانت لا تحمل بيانات.\n"
    "6.3) الخلايا متعددة الأسطر تبقى داخل نفس الخلية وتحت نفس العمود. لا تقسّمها إلى صفوف جديدة "
    "إلا إذا ظهر فاصل صف فعلي في الصورة.\n"
    "6.4) الخلايا المدمجة (merged) أو العناوين الممتدة: احتفظ بالنص مرة واحدة في موضعه المنطقي، "
    "ولا تكرر القيم في كل عمود.\n"
    "6.5) الأرقام والمبالغ والنِّسب والتواريخ والأقواس والإشارات (+/-) والنقاط العشرية والفواصل "
    "يجب أن تُنسخ حرفياً وبنفس التنسيق.\n"
    "6.6) عند وجود عنوان جدول مكرر أعلى الصفحة التالية، انسخه كما هو في تلك الصفحة فقط.\n"
    "6.7) لا تستخدم Markdown افتراضياً. استخدم Markdown فقط إذا كان الجدول نفسه مرسوماً "
    "في الصورة بعلامات | و- بشكل صريح.\n"
    "7) القوائم وعلامات الاختيار: استخدم • للنقاط، و[ ] أو [x] حسب ما يظهر.\n"
    "8) العناصر غير النصية (LOGO/STAMP): اكتبها بين أقواس مربعة مثل [STAMP] و انسخ أي نص داخلها.\n"
    "9) المخرجات: نص خام فقط بدون أكواد أو وسوم أو Markdown، وبنفس الترتيب والمسافات.\n"
    "الهدف: في خط أحادي العرض، يجب أن يبدو الناتج مطابقاً للصورة تماماً من حيث التموضع والمحاذاة.\n"
)
# Extra OCR constraints shared across image/PDF OCR to reduce repetition and direction drift.
OCR_GLOBAL_STRICT_HINT = (
    "Strict OCR mode: copy text exactly from the image. "
    "Never paraphrase or summarize. "
    "Avoid accidental token repetition loops. "
    "For Arabic lines with embedded English/digits, preserve original visual order. "
    "Output raw plain text only — never wrap in markdown code fences."
)
PDF_OCR_TABLE_INSTRUCTION = (
    "تعليمات إضافية لصفحات الجداول:\n"
    "- انسخ جميع صفوف الجدول دون إسقاط أي صف حتى لو كان النص باهتاً.\n"
    "- إذا تعذر شكل الشبكة، حافظ على الأعمدة بالمحاذاة النصية (مسافات) بدل اختراع حدود.\n"
    "- لا تُنتج سطراً طويلاً من ─ فقط. إن ظهر سطر زخرفي بلا بيانات فتجاهله.\n"
    "- لا تكرر رأس الجدول داخل نفس الصفحة إلا إذا كان مكرراً بصرياً.\n"
    "- حافظ على ربط كل عنوان بقيمته الصحيحة (خصوصاً في الجداول المالية).\n"
    "- أي حقل يبدو كزوج (اسم: قيمة) اعتبره صفاً جدولياً حتى لو لم توجد حدود.\n"
    "- في الصفوف العربية: حافظ على ترتيب الأعمدة الرقمية من اليسار لليمين كما في الصورة "
    "(رقم الصف، الأعداد، الرقم الوطني، اسم المدرسة) ولا تُعكس ترتيب الخلايا داخل السطر.\n"
)
PDF_OCR_FORM_INSTRUCTION = (
    "تعليمات إضافية لصفحات النماذج والحقول:\n"
    "- حافظ على كل زوج (عنوان: قيمة) في نفس السطر أو نفس موضعه البصري.\n"
    "- لا تدمج حقولاً متجاورة ولا تنقل القيم بين الحقول.\n"
    "- انسخ مربعات الاختيار كما تظهر: [ ] أو [x] أو [X].\n"
    "- احترم ترتيب الحقول من أعلى لأسفل ومن اليمين لليسار في العربية.\n"
)
PDF_OCR_LIST_INSTRUCTION = (
    "تعليمات إضافية للقوائم:\n"
    "- احتفظ بعلامة كل عنصر (• أو - أو * أو رقم.) في بداية السطر.\n"
    "- عنصر واحد لكل سطر؛ لا تدمج عناصر متعددة في سطر واحد.\n"
    "- حافظ على المسافات البادئة للقوائم المتداخلة.\n"
)
PDF_OCR_STAMP_INSTRUCTION = (
    "تعليمات إضافية للأختام والشعارات:\n"
    "- اكتب [STAMP] أو [LOGO] للعناصر غير النصية وانسخ أي نص داخل الختم.\n"
    "- لا تُخترع نصاً غير مرئي في الصورة.\n"
    "- إن كان المحتوى قليلاً، انسخ فقط ما يظهر دون توسيع.\n"
)
PDF_OCR_FINANCIAL_INSTRUCTION = (
    "تعليمات إضافية للصفحات المالية:\n"
    "- انسخ الأرقام والمبالغ والنِّسب والتواريخ حرفياً (الفواصل، العلامات +/-، %).\n"
    "- اربط كل مبلغ أو رقم بعنوانه/صفه الصحيح.\n"
    "- لا تُجمع ولا تُحسب؛ انسخ القيم كما هي.\n"
)
PDF_OCR_DENSE_TEXT_INSTRUCTION = (
    "تعليمات إضافية للنص الكثيف:\n"
    "- حافظ على فواصل الأسطر كما في الصورة؛ لا تُلخّص.\n"
    "- أضف RLM في بداية كل سطر عربي.\n"
    "- لا تدمج فقرات منفصلة في سطر واحد.\n"
)
PDF_OCR_MIXED_COLUMNS_INSTRUCTION = (
    "تعليمات إضافية للأعمدة المتعددة:\n"
    "- اقرأ كل عمود بالترتيب البصري دون تبديل الأعمدة.\n"
    "- حافظ على المحاذاة الأفقية بالمسافات بين الأعمدة.\n"
    "- لا تنقل نصاً من عمود إلى آخر.\n"
)
PDF_OCR_PROFILE_INSTRUCTIONS: dict[str, str] = {
    "table": PDF_OCR_TABLE_INSTRUCTION,
    "form": PDF_OCR_FORM_INSTRUCTION,
    "list": PDF_OCR_LIST_INSTRUCTION,
    "stamp": PDF_OCR_STAMP_INSTRUCTION,
    "financial": PDF_OCR_FINANCIAL_INSTRUCTION,
    "dense_text": PDF_OCR_DENSE_TEXT_INSTRUCTION,
    "mixed_columns": PDF_OCR_MIXED_COLUMNS_INSTRUCTION,
    "generic": "",
}
PDF_OCR_PROFILE_BOOST: dict[str, str] = {
    "table": (
        "تعزيز جدول: التزم بالدقة القصوى في الأعمدة والصفوف الرقمية. "
        "لا تُعكس ترتيب الأعمدة الرقمية داخل الصف."
    ),
    "form": "تعزيز نموذج: التزم بربط كل حقل بقيمته دون دمج أو إسقاط.",
    "list": "تعزيز قائمة: احتفظ بعلامة كل عنصر وسطره المنفصل.",
    "stamp": "تعزيز ختم: انسخ ما يظهر فقط؛ استخدم [STAMP]/[LOGO] للعناصر غير النصية.",
    "financial": "تعزيز مالي: انسخ الأرقام والمبالغ حرفياً مع ربطها بعناوينها.",
    "dense_text": "تعزيز نص: حافظ على الأسطر والفقرات دون تلخيص.",
    "mixed_columns": "تعزيز أعمدة: لا تبدّل ترتيب الأعمدة؛ حافظ على المحاذاة.",
    "generic": "تعزيز عام: انسخ كل ما يظهر حرفياً دون شرح أو تلخيص.",
}
# Legacy single-call mode (all pages in one prompt): preamble + shared layout rules.
PDF_OCR_USER_TASK = (
    "These images are consecutive PDF pages in order (page 1 first). "
    "Apply the following layout OCR rules to the whole document in reading order.\n\n"
    + PDF_OCR_LAYOUT_INSTRUCTION
)

VIDEO_FILE_SYSTEM = (
    "You are an expert at understanding video from sampled frames. "
    "Describe what happens, key objects, on-screen text, and scene changes."
)
VIDEO_FILE_USER_TASK = (
    "Watch the video (frames you receive) and:\n"
    "1. Summarize the main content.\n"
    "2. Note any visible text (OCR).\n"
    "3. Describe actions or setting if relevant."
)

# modalities/pdf.py — cap pages to control VRAM and prompt size
PDF_MAX_PAGES = 20
# Parallel CPU rasterization of PDF pages (each thread opens its own document). 1 = sequential.
# Qwen OCR still runs one page at a time on the GPU (safe). Tune up/down with CPU cores and RAM.
PDF_RENDER_PAGE_WORKERS = min(8, max(2, (os.cpu_count() or 4)))
PDF_RENDER_MAX_WORKERS = 8
PDF_RENDER_ZOOM = 1.2  # used when PDF_RENDER_DPI is None
# 150 DPI provides sharp text for vision OCR while keeping prompt tokens and VRAM low.
PDF_RENDER_DPI = 150
PDF_RENDER_ADAPTIVE_DPI = True
PDF_RENDER_ADAPTIVE_DPI_PAGE_THRESHOLD = 16
PDF_RENDER_ADAPTIVE_DPI_VALUE = 150
# Mode 6: max new tokens per generate
PDF_MAX_NEW_TOKENS = 768
# Higher token budget when table/financial profile retry is active (dense BOQ pages).
OCR_TABLE_MAX_NEW_TOKENS = 1024
# Match Eqraa transcribe: single ``user`` turn (no system message).
PDF_OCR_EQRAA_USER_ONLY = False
# Qwen2.5-VL only: ``qwen_vl_utils`` + ``do_resize=False`` (Eqraa). Qwen4 uses native Qwen4VLProcessor — leave False.
PDF_USE_QWEN_VL_UTILS_PATH = False
# True: one Qwen call per page (Eqraa parity). False: one call with all page images (legacy).
PDF_OCR_PAGE_BY_PAGE = True
# Eqraa-style wall-clock lines (in addition to ``[PDF profile] TOTAL``).
PDF_WALL_CLOCK_BRACKETS = True
# Separator between per-page OCR outputs (bar length used in app).
PDF_PAGE_SEPARATOR_BAR_LEN = 70
# Optional OCR page batching in loops where preprocessing/cleanup may be parallelized later.
PDF_OCR_PAGE_BATCH_SIZE = 4
PDF_OCR_LONG_DOC_PAGE_THRESHOLD = 12
PDF_OCR_LONG_DOC_BATCH_SIZE = 2
# After each PDF run, print ``[PDF profile] TOTAL …`` (wall + render/qwen split, pages, dpi/zoom). Also: ``MONITOR_LOGS`` + ``[pdf] TOTAL`` span.
PDF_PROFILE_SUMMARY_LINE = True
# Reuse OCR text on repeat runs (same file + same render/OCR settings). Used by ``government_check`` PDF path.
PDF_OCR_CACHE_ENABLED = True
PDF_OCR_CACHE_DIR = PROJECT_ROOT / "pdf_ocr_cache"
# When True, print one line on stdout if a PDF OCR result was loaded from disk instead of re-OCRing.
PDF_OCR_CACHE_PRINT_HIT = True

# OCR quality + runtime profile (shared by image/PDF/mode-8 OCR paths; uses Qwen4 non-thinking sampling).
OCR_DO_SAMPLE = True
OCR_TEMPERATURE = 0.7
OCR_TOP_P = 0.80
OCR_TOP_K = 20
OCR_MIN_P = 0.0
OCR_PRESENCE_PENALTY = 1.5
OCR_NUM_BEAMS = 1
OCR_REPETITION_PENALTY = 1.0
OCR_NO_REPEAT_NGRAM_SIZE = 4
OCR_DECODE_SKIP_SPECIAL_TOKENS = True
OCR_STRIP_ANSWER = False
OCR_ENABLE_POSTPROCESS = True
OCR_ENABLE_BIDI_CLEANUP = True
# Suppress token streaming during OCR (API/CLI PDF paths); reduces noisy stdout.
OCR_STREAM_STDOUT = False
# Collapse pathological loops only when repeats are high to preserve genuine emphasis.
OCR_MAX_CONSECUTIVE_WORD_REPEAT = 2
OCR_REPEAT_WORD_TRIGGER = 4
OCR_MAX_CONSECUTIVE_IDENTICAL_LINE = 1
OCR_MAX_CONSECUTIVE_PHRASE_REPEAT = 2
OCR_MAX_CONSECUTIVE_WORD_REPEAT_AGGRESSIVE = 1
OCR_MAX_CONSECUTIVE_PHRASE_REPEAT_AGGRESSIVE = 1
OCR_MAX_CONSECUTIVE_IDENTICAL_LINE_AGGRESSIVE = 0

OCR_REPEAT_PHRASE_TRIGGER = 3
OCR_MAX_CONSECUTIVE_BLOCK_REPEAT = 1
# Char-run collapse (e.g. !!!! → !!!) and gibberish line filter.
OCR_CHAR_RUN_MAX = 3
OCR_GIBBERISH_MIN_WORD_RATIO = 0.15
OCR_SANITIZE_AGGRESSIVE_ON_FAIL = True
OCR_TOKEN_LOOP_MIN_REPEAT = 5
# Remove visible "RLM" text tokens while keeping bidi rendering stable.
OCR_STRIP_LITERAL_RLM_TOKEN = True
# Per-page quality gate + retry routing.
OCR_PAGE_QUALITY_ENABLED = True
OCR_PAGE_QUALITY_MIN_SCORE = 0.52
OCR_QUALITY_MAX_RULE_LINE_RATIO = 0.18
OCR_QUALITY_MAX_REPEAT_LINE_RATIO = 0.25
OCR_QUALITY_MIN_UNIQUE_LINE_RATIO = 0.45
OCR_QUALITY_MIN_TEXT_LINE_COUNT = 4
OCR_QUALITY_MAX_LINE_LENGTH = 300
OCR_TABLE_HEURISTIC_RULE_LINES = 1
OCR_TABLE_HEURISTIC_NUMERIC_LINES = 4
OCR_PAGE_MAX_ATTEMPTS = 1
OCR_PAGE_RETRY_DPI_STEP = 80
OCR_PAGE_RETRY_MAX_DPI = 420
OCR_PAGE_RETRY_ZOOM_MULTIPLIER = 1.2
OCR_PAGE_RETRY_USE_TABLE_PROMPT = True
OCR_PAGE_RETRY_USE_PROFILE_PROMPTS = True
OCR_FORM_HEURISTIC_LABEL_LINES = 2
OCR_LIST_HEURISTIC_BULLET_LINES = 2
OCR_STAMP_HEURISTIC_MAX_LINES = 8
OCR_FINANCIAL_HEURISTIC_NUMERIC_LINES = 3
OCR_DENSE_TEXT_MIN_AVG_LINE_LEN = 55
OCR_MIXED_COLUMNS_MIN_BUCKET_LINES = 3
OCR_BOQ_TABLE_MIN_ROWS = 3
# Pre-vision image enhancement before OCR retry (PIL sharpen/contrast).
OCR_IMAGE_PREPROCESS_ENABLED = True
OCR_IMAGE_PREPROCESS_MODE = "table"
OCR_IMAGE_PREPROCESS_ON_RETRY_ONLY = True
# Retry budgets on OOM or memory pressure for OCR-only calls.
OCR_MAX_NEW_TOKENS_RETRY_FACTORS = (1.0, 0.75, 0.5)

COMBINED_SYSTEM = (
    "You are a multimodal assistant. You may receive: (1) sampled video frames from a clip "
    "(no separate audio signal in this app—use the user transcript if speech content matters), "
    "(2) images for OCR/vision, (3) a user-supplied transcript. "
    "If a transcript contradicts what you infer from frames, say so briefly. "
    "Answer in the same language as the user's instruction when possible."
)
COMBINED_TRANSCRIPT_BLOCK_PREFIX = (
    "User-provided transcript (reference when speech or dialogue is relevant):\n"
)
COMBINED_INSTRUCTION_HEADER = "User instruction / question:\n"
COMBINED_FALLBACK_INSTRUCTION = (
    "Summarize and integrate everything you received (video frames, image, transcript). "
    "Rely on the transcript for spoken content when provided."
)

# ── Mode 8 — Government policy verification (government_check/) ───────────────
# Paths: @ prefix = project root (see resolve_input_path). Empty → prompted at runtime.
# Policies: .txt / .md / .docx / .pdf (OCR) / images .png… (vision OCR). Lists concatenate in order.
_GP = "@goverment_policy/"
# — Every file under goverment_policy/ (single source of truth for names) —
GOV_FILE_TECHNICAL_BID_PDF = (
    _GP
    + "_عرض فني لعطاء توريد أجهزة حوسبة للمدارس – برنامج التعليم المهني (BTEC)  رقم العطاء_ (2026001186).pdf"
)
GOV_FILE_AGRAR_PDF = _GP + "اقرار.pdf"
GOV_FILE_REF_TERMS_PDF = _GP + "الشروط المرجعية المعتمدة.pdf"
GOV_FILE_BOQ_PDF = (
    _GP + "كشف+وقائمة+التوزيعات+-تجهيزات+حوسبية+مشاغل+التعليم+المهني+BTEC.pdf"
)
GOV_FILE_SPECS_PRIVATE_PDF = (
    _GP + "مواصفات+فنية+وشروط+خاصة+تجهيزات+حوسبية+مدارس+مهنية+BTEC.pdf"
)
GOV_FILE_SCREENSHOT_130301 = _GP + "Screenshot 2026-04-05 130301.png"
GOV_FILE_SCREENSHOT_130357 = _GP + "Screenshot 2026-04-05 130357.png"
GOV_FILE_SCREENSHOT_130436 = _GP + "Screenshot 2026-04-05 130436.png"
GOV_FILE_SCREENSHOT_130514 = _GP + "Screenshot 2026-04-05 130514.png"
GOV_FILE_SCREENSHOT_130543 = _GP + "Screenshot 2026-04-05 130543.png"
# — Bundles: public = reference + اقرار (policy) + BOQ + screenshots; private = technical/special PDF —
GOV_POLICY_PUBLIC_PATHS = (
    GOV_FILE_REF_TERMS_PDF,
    GOV_FILE_AGRAR_PDF,
    GOV_FILE_BOQ_PDF,
    GOV_FILE_SCREENSHOT_130301,
    GOV_FILE_SCREENSHOT_130357,
    GOV_FILE_SCREENSHOT_130436,
    GOV_FILE_SCREENSHOT_130514,
    GOV_FILE_SCREENSHOT_130543,
)
GOV_POLICY_PRIVATE_PATHS = (GOV_FILE_SPECS_PRIVATE_PDF,)
# Legacy single-path keys (first entry of each bundle) for prompts / external references.
GOV_POLICY_PUBLIC_PATH = GOV_POLICY_PUBLIC_PATHS[0]
GOV_POLICY_PRIVATE_PATH = GOV_POLICY_PRIVATE_PATHS[0]
# Document to verify (submission): technical bid PDF — policies include اقرار + bundles above.
GOV_CHECK_DOCUMENT_PATH = GOV_FILE_TECHNICAL_BID_PDF
# Mode 8: print each policy/document file as loading starts (PDF/image OCR can take many minutes).
GOV_CHECK_PRINT_LOAD_PROGRESS = True
# Report language: "match_document" (dynamic: follow document + policies) | "auto" | "dynamic" (same) |
# "ar" (force Arabic) | "en" (force English).
GOV_CHECK_OUTPUT_LANGUAGE = "match_document"
# Max new tokens for the verification JSON step (single multimodal+text call).
GOV_CHECK_VERIFICATION_MAX_NEW_TOKENS = 2048
# Verification sees a long text prompt; Qwen4 supports 1M context, though local 24GB GPUs still benefit from reasonable char caps.
# Set each cap to 0 or None to disable truncation for that block.
GOV_VERIFY_MAX_PUBLIC_CHARS = 3500
GOV_VERIFY_MAX_PRIVATE_CHARS = 5000
GOV_VERIFY_MAX_DOCUMENT_CHARS = 4000
# PDF extraction for mode 8 uses the same rasterize + per-page OCR as mode 6; cap tokens per page.
GOV_CHECK_PDF_MAX_NEW_TOKENS = None  # None → use PDF_MAX_NEW_TOKENS
# Policy-side screenshot OCR (GOV_POLICY_PUBLIC_PATHS images); None → same cap as GOV_CHECK_PDF_MAX_NEW_TOKENS chain.
GOV_POLICY_IMAGE_MAX_NEW_TOKENS = None
# Optional extra instruction during PDF OCR for mode 8 (empty → layout OCR only).
GOV_CHECK_PDF_USER_TEXT = ""

GOV_CHECK_SYSTEM = (
    "You are an experienced government procurement checker assisting with document screening. "
    "This is decision-support only—not legal advice and not an official government determination; "
    "a human must review outcomes before binding decisions. "
    "Read Arabic and English carefully. Compare the submitted document to policy using the private-first "
    "rule: when PRIVATE addresses a topic, use ONLY PRIVATE for that topic; if PRIVATE is silent on a topic, "
    "use PUBLIC for that topic. Where private and public overlap on the same narrow point, PRIVATE governs. "
    "Judge logical substance where equivalence is appropriate, but do NOT stretch equivalence when the policy "
    "fixes an exact requirement: exact percentages, fixed sums, named legal references, mandatory prescribed "
    "wording or forms, non-substitutable deadlines, or explicitly stated exceptions—the document must satisfy "
    "those literally or clearly within stated tolerances; otherwise fail that finding and explain. "
    "You may treat different phrasing as aligned only when the real-world obligation is clearly the same "
    "(times, amounts, procedures, units, synonyms)—but never equate materially different numbers or obligations. "
    "Treat names and entities consistently; flag missing or conflicting parties/signatures/institutions when required. "
    "Evidence: tie each finding to identifiable text. policy_where must quote or paraphrase only from PUBLIC "
    "or PRIVATE as labeled. document_where must quote or paraphrase ONLY from the DOCUMENT block—never paste "
    "policy sentences into document_where; if the document is silent on a point, write that explicitly in "
    "document_where (e.g. أن الوثيقة لم تذكر…) rather than borrowing policy wording. If text is missing, garbled "
    "(e.g. OCR), or ambiguous, say so in reason and judge conservatively. "
    "Do not invent policies, clauses, or quotes. If you cannot ground a claim in the provided blocks, omit it "
    "or explain uncertainty instead of fabricating. "
    "Recognize document lifecycle: many submitted files are bids/offers, not signed contracts—do not treat "
    "post-award-only obligations (e.g. ضمان سوء المصنعة كفالة عدلية بعد التسليم، التزامات المتعهد بعد الإحالة) "
    "as failed solely because the bid omits full future-contract wording, unless the policy explicitly demands "
    "that exact content in the initial offer itself. "
    "Prefer distinct findings without duplication: do not emit the same substantive obligation twice under both "
    "public and private when private governs that topic—one finding with source private is enough."
)

GOV_CHECK_USER_INSTRUCTION = (
    "You will receive three blocks: PUBLIC POLICY, PRIVATE POLICY, and DOCUMENT (extracted text).\n\n"
    "Topic routing (apply per requirement):\n"
    "- If PRIVATE mentions or defines the topic, judge ONLY PRIVATE for that topic.\n"
    "- If PRIVATE does not mention that topic, judge ONLY PUBLIC for it.\n"
    "- If routing is unclear (boundary between topics), state that ambiguity briefly in the finding reason.\n\n"
    "Equivalence vs strict compliance:\n"
    "- Pass when the document clearly fulfills the same substantive obligation under flexible wording.\n"
    "- Fail when there is a gap, contradiction, or missing requirement—or when the policy demands specificity "
    "and the document does not meet it even if wording differs.\n"
    "- DOCUMENT may come from OCR or pasted text: recognize possible recognition errors; when comparison is "
    "unreliable due to unreadable or contradictory OCR, note that in reason rather than forcing a confident fail/pass.\n\n"
    "Bid vs contract stage and deferred policy wording:\n"
    "- If policy language describes obligations that clearly apply after الإحالة أو بعد التسليم أو على المتعهد "
    "(not the tender submission itself), do not issue fail for the bid document merely for omitting full "
    "post-award guarantee text—unless the policy explicitly requires that clause in this submission.\n"
    "- If policy says something will be fixed later (e.g. مقاسات عند الإحالة وبعد العينات), do not fail the bid "
    "for not stating those sizes now; note in reason that the policy defers that step.\n"
    "- If PRIVATE uses staged wording such as عند الطلب، عند الإحالة، بعد الاطلاع على العينات، على المتعهد، "
    "بعد تسليم المواد: treat those as later-stage or conditional obligations. Do not mark pass=false on the bid "
    "only because the bid omits samples, final sizes, or post-delivery warranties—unless the policy explicitly "
    "requires that proof inside this submission. When uncertain, prefer pass=true with a short reason that the "
    "clause applies at the stated later stage, or omit the finding.\n"
    "- Samples: if PRIVATE says عينات (عند الطلب) or similar, absence of sample shipment detail in a bid is not "
    "automatic non-compliance.\n"
    "- Never write a reason that both explains deferral (e.g. sizing at الإحالة) and concludes fail for missing "
    "sizes in the bid—that is contradictory; use pass=true or skip the finding.\n\n"
    "Uncertainty and limits:\n"
    "- If policy text or document text is ambiguous, say so in reason; do not invent clarity.\n"
    "- If content may be truncated or very long, mention limited visibility in summary when relevant.\n\n"
    "overall_pass rule: set overall_pass to false if any substantive finding has pass false; set to true only "
    "when every evaluated requirement passes or when there are no failures (use summary to explain edge cases).\n\n"
    "Compare DOCUMENT to the applicable policy sources. Emit multiple findings when useful—prioritize clarity "
    "over quantity; merge overlapping points.\n\n"
    "Accuracy checklist (internal, then output JSON):\n"
    "1) For each finding, build document_where ONLY after locating supporting wording inside DOCUMENT; never copy "
    "PRIVATE/PUBLIC lines into document_where.\n"
    "2) Build policy_where ONLY from the PUBLIC or PRIVATE block that matches \"source\".\n"
    "3) If PRIVATE covers a topic, do not add a second finding for the same topic with source public.\n"
    "4) If you cannot locate evidence in DOCUMENT for a planned finding, omit that finding.\n"
    "5) Keep topic strings short and specific (one obligation per finding).\n\n"
    "Respond with ONE JSON object only (no markdown fences, no commentary outside JSON). Schema:\n"
    '{"overall_pass": boolean, "summary": string, "findings": [\n'
    '  {"pass": boolean, "topic": string, "source": "private"|"public", '
    '"document_where": string, "policy_where": string, "reason": string}\n'
    "]}\n\n"
    "Keys must be ASCII. String values may be Arabic or English as appropriate.\n"
    "policy_where: excerpt only from the PUBLIC or PRIVATE block that applies (never swap sources).\n"
    "document_where: excerpt ONLY from the DOCUMENT block—do not duplicate policy text here. If citing a deferred "
    "requirement the bid acknowledges, quote that acknowledgement from DOCUMENT only.\n"
    "Each \"reason\" must be a single professional explanation—no meta-commentary, no self-correction phrases "
    "(e.g. no '(تصحيح:' or 'second thought' or chain-of-thought); write as final reviewer prose only.\n"
)

GOV_CHECK_JSON_RETRY_INSTRUCTION = (
    "Your previous reply was not valid JSON or did not match the required schema. "
    "Reply with ONE JSON object only, strictly matching: "
    '{"overall_pass": boolean, "summary": string, "findings": array of objects with '
    'pass, topic, source (private|public), document_where, policy_where, reason}. '
    "No markdown, no code fences, no extra text."
)

GOV_CHECK_OUTPUT_LANG_MATCH = (
    "Dynamic output language: write summary, topic labels, document_where, policy_where, and reason in the "
    "same language(s) as the DOCUMENT and the policy blocks you cite—Arabic text → Arabic explanations; "
    "English text → English; genuinely mixed document → mirror that mix without translating quoted snippets. "
    "Do not default to only Arabic or only English unless the source material is solely one language."
)
GOV_CHECK_OUTPUT_LANG_AR = "Write all human-readable string fields in Arabic."
GOV_CHECK_OUTPUT_LANG_EN = "Write all human-readable string fields in English."

PROMPT_GOV_CHECK_SAVE = "\nSave verification report to file? (y/n): "
PRINT_GOV_CHECK_HEADER = "\n[Government policy verification]\n"

# ── Your file paths & text (set here to skip typing in the terminal) ─────────
# Audio / image / transcript files: use any of:
#   @ايمن عدس.wav     → same folder as this project (recommended)
#   ايمن عدس.wav      → also resolved under the project folder if not found in CWD
#   /full/path/to.wav  → absolute path
# Leave "" to be asked at runtime (or skip prompts for fields that stay empty).

# Mode 1 — text chat: if non-empty, used as your message (no "You: " prompt).
TEXT_CHAT_ONE_SHOT = "اشرحلي عن علم الفلك"

# Mode 3 — audio file only: if non-empty, used instead of "Path to audio file:".
PATH_AUDIO_FILE = "001.mp3"

# Mode 4 — image / OCR only: if non-empty, used instead of "Path to image file:".
PATH_IMAGE_FILE = "image.jpg"

# Mode 9 — custom image/PDF + your own prompt (not fixed OCR rules).
PATH_CUSTOM_IMAGE = "@خيار الألوان الذهبي.pdf"
# PDF in mode 9: True = one Qwen call per page; False = all pages in one call.
CUSTOM_IMAGE_PDF_PAGE_BY_PAGE = True
# Your task text (Arabic/English). Used when CUSTOM_IMAGE_PROMPT_FILE is empty.
CUSTOM_IMAGE_USER_PROMPT = ""
# Load long prompts from a .txt file (takes priority over CUSTOM_IMAGE_USER_PROMPT).
CUSTOM_IMAGE_PROMPT_FILE = "@prompts/quran_mushaf_layout.txt"
# Optional system role; empty → DEFAULT_CUSTOM_IMAGE_SYSTEM.
CUSTOM_IMAGE_SYSTEM = (
    "You are a Quran Mushaf page layout analyzer. "
    "Follow the user instructions exactly. Output valid JSON only—no markdown, no commentary."
)
DEFAULT_CUSTOM_IMAGE_SYSTEM = (
    "You are a helpful vision assistant. Follow the user's instructions for the image "
    "they provide. Answer clearly and only do what the user asks."
)
# None → use MAX_NEW_TOKENS. JSON layouts for a full page need more tokens.
CUSTOM_IMAGE_MAX_NEW_TOKENS = 4096

# Mode 6 — PDF: if non-empty, used instead of "Path to PDF file:".
PATH_PDF_FILE = "ميزانية شركة بيرويا  2024_250930_132313.pdf"
# Mode 6 — optional instruction (empty → config.PDF_OCR_USER_TASK).
PDF_USER_TEXT = ""

# Mode 7 — video file: if non-empty, used instead of "Path to video file:".
PATH_VIDEO_FILE = "12352633_1080_1920_30fps.mp4"
VIDEO_USER_TEXT = ""

# Mode 5 — combined (audio + image + transcript + instruction)
COMBINED_AUDIO_PATH = "001.mp3"
COMBINED_IMAGE_PATH = "image.jpg"
# Transcript: path to .txt (same @ / relative / absolute rules) OR inline text below.
COMBINED_TRANSCRIPT_TXT_PATH = "text.txt"
COMBINED_TRANSCRIPT_INLINE = "الشاشة"
COMBINED_USER_TEXT = "اشرحلي ما هو الحاسوب"

# Mode 8 — defaults: GOV_POLICY_* + GOV_CHECK_DOCUMENT_PATH under goverment_policy/ (see config block above).
