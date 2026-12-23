"""
Prompt templates for Qwen4-35B-A3B (messages with optional image / video parts).
All copy lives in config.py; this module only assembles message dicts.

Every message uses content as a list of blocks (or strings for text-only) compatible with
Qwen4VLProcessor.apply_chat_template(tokenize=True, return_dict=True).
"""

import config


def _pdf_profile_instruction(page_profile: str | None) -> str:
    """Profile-specific block appended on retry attempts only."""
    if not page_profile or page_profile == "generic":
        boost_map = getattr(config, "PDF_OCR_PROFILE_BOOST", {})
        generic_boost = boost_map.get("generic", "")
        if page_profile == "generic" and generic_boost:
            return "\n\n" + generic_boost
        return ""
    instr_map = getattr(config, "PDF_OCR_PROFILE_INSTRUCTIONS", {})
    boost_map = getattr(config, "PDF_OCR_PROFILE_BOOST", {})
    block = instr_map.get(page_profile, "")
    boost = boost_map.get(page_profile, "")
    parts = [p for p in (block, boost) if p]
    if not parts:
        return ""
    return "\n\n" + "\n\n".join(parts)


def _resolve_page_profile(
    *,
    page_profile: str | None = None,
    table_mode: bool = False,
) -> str | None:
    if page_profile:
        return page_profile
    if table_mode:
        return "table"
    return None


def text_prompt(user_text: str, system: str | None = None) -> list:
    sys = system or config.DEFAULT_SYSTEM_TEXT
    return [
        {"role": "system", "content": [{"type": "text", "text": sys}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]


def arabic_prompt(user_text: str) -> list:
    return [
        {"role": "system", "content": [{"type": "text", "text": config.SYSTEM_ARABIC}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]


def mic_video_messages(video_path: str) -> list:
    """Microphone clip as video input (sampled frames; see combined mode note in config)."""
    return [
        {"role": "system", "content": [{"type": "text", "text": config.SYSTEM_ARABIC}]},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video_path},
                {"type": "text", "text": config.MIC_VIDEO_USER_TASK},
            ],
        },
    ]


def audio_file_summary_messages(video_path: str) -> list:
    """Local audio wrapped as MP4 (mostly black frames); task text asks for analysis (vision-only path)."""
    return [
        {"role": "system", "content": [{"type": "text", "text": config.AUDIO_FILE_SYSTEM}]},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video_path},
                {"type": "text", "text": config.AUDIO_FILE_USER_TASK},
            ],
        },
    ]


def omni_mic_messages(audio_path: str) -> list:
    """Omni Thinker: raw mic WAV path + task (``generation.chat_omni``)."""
    return [
        {"role": "system", "content": [{"type": "text", "text": config.OMNI_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": config.OMNI_MIC_USER_TASK},
            ],
        },
    ]


def omni_audio_file_messages(audio_path: str) -> list:
    """Omni Thinker: user audio file path + task (``generation.chat_omni``)."""
    return [
        {"role": "system", "content": [{"type": "text", "text": config.OMNI_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": config.OMNI_AUDIO_FILE_USER_TASK},
            ],
        },
    ]


def custom_image_messages(
    image_path: str,
    user_prompt: str,
    system_prompt: str | None = None,
) -> list:
    """One image + fully user-defined task text (mode 9)."""
    sys_text = (system_prompt or "").strip() or config.DEFAULT_CUSTOM_IMAGE_SYSTEM
    task = (user_prompt or "").strip()
    return [
        {"role": "system", "content": [{"type": "text", "text": sys_text}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": task},
            ],
        },
    ]


def custom_pdf_messages(
    image_paths: list[str],
    user_prompt: str,
    system_prompt: str | None = None,
) -> list:
    """Multiple PDF page images + one user-defined task (mode 9, single-call PDF)."""
    sys_text = (system_prompt or "").strip() or config.DEFAULT_CUSTOM_IMAGE_SYSTEM
    task = (user_prompt or "").strip()
    if len(image_paths) > 1:
        task = (
            f"These images are consecutive PDF pages in order (page 1 first). "
            f"There are {len(image_paths)} pages.\n\n{task}"
        )
    content: list = []
    for p in image_paths:
        content.append({"type": "image", "image": p})
    content.append({"type": "text", "text": task})
    return [
        {"role": "system", "content": [{"type": "text", "text": sys_text}]},
        {"role": "user", "content": content},
    ]


def image_ocr_messages(
    image_path: str,
    *,
    page_profile: str | None = None,
    table_mode: bool = False,
) -> list:
    """Pass the image directly into Qwen4 (no third-party OCR)."""
    profile = _resolve_page_profile(page_profile=page_profile, table_mode=table_mode)
    task = f"{config.OCR_GLOBAL_STRICT_HINT}\n\n{config.IMAGE_OCR_USER_TASK}"
    task = task + _pdf_profile_instruction(profile)
    return [
        {"role": "system", "content": [{"type": "text", "text": config.IMAGE_OCR_SYSTEM}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": task},
            ],
        },
    ]


def pdf_pages_ocr_messages(image_paths: list[str], user_text: str | None = None) -> list:
    """One user turn: multiple images (PDF pages) + optional instruction."""
    task = (user_text or "").strip() or config.PDF_OCR_USER_TASK
    task = f"{config.OCR_GLOBAL_STRICT_HINT}\n\n{task}"
    content: list = []
    for p in image_paths:
        content.append({"type": "image", "image": p})
    content.append({"type": "text", "text": task})
    if getattr(config, "PDF_OCR_EQRAA_USER_ONLY", False):
        return [{"role": "user", "content": content}]
    return [
        {"role": "system", "content": [{"type": "text", "text": config.PDF_OCR_SYSTEM}]},
        {"role": "user", "content": content},
    ]


def pdf_single_page_ocr_messages(
    image_path: str,
    page_num: int,
    total_pages: int,
    user_text: str | None = None,
    *,
    page_profile: str | None = None,
    table_mode: bool = False,
) -> list:
    """
    Produce clean, model-aligned OCR messages for a single PDF page image.
    Prioritizes user-specified instructions (e.g. Markdown, table format) directly.
    """
    extra = (user_text or "").strip()
    page_line = f"(هذه صفحة {page_num} من أصل {total_pages} من ملف PDF.)\n\n"

    strict_rules = (
        "\n\nقواعد صارمة للإخراج:\n"
        "1. اكتب النص بتنسيق Markdown نقي فقط، وممنوع منعاً باتاً استخدام وسوم HTML مثل <span> أو <div> أو <br>.\n"
        "2. حافظ على ترتيب القراءة الصحيح واللغة العربية والإنجليزية والأرقام كما هي دون عكس للكلمات أو الحروف.\n"
        "3. ممنوع تماماً اختلاق نصوص غير موجودة أو إضافة أي ملاحظات أو تعليقات مثل (ملاحظة: الجدول غير واضح) أو أدعية.\n"
        "4. إذا كانت الصفحة بيضاء أو فارغة تماماً، أخرج فقط: [صفحة فارغة].\n"
        "5. أخرج المحتوى المستخرج فقط دون أي مقدمات أو خواتيم."
    )

    if extra:
        body = (
            page_line
            + "استخرج جميع النصوص والمعلومات والجداول الظاهرة في هذه الصفحة بدقة عالية وبدون أي اختلاق.\n"
            + "تعليمات الاستخراج المطلوبة:\n"
            + extra
            + strict_rules
        )
    else:
        profile = _resolve_page_profile(page_profile=page_profile, table_mode=table_mode)
        body = (
            page_line
            + "أنت محرك نسخ OCR دقيق. استخرج جميع النصوص والبيانات والجداول من هذه الصفحة بدقة عالية.\n"
            + "إذا ظهر جدول، نسّقه بتنسيق Markdown واضح."
            + strict_rules
        )
        if profile:
            body += "\n" + _pdf_profile_instruction(profile)

    user_blocks = [
        {"type": "image", "image": image_path},
        {"type": "text", "text": body},
    ]
    return [
        {"role": "system", "content": [{"type": "text", "text": "You are a professional OCR engine specialized in extracting Arabic and English text and tables accurately."}]},
        {"role": "user", "content": user_blocks},
    ]


def video_file_messages(video_path: str, user_text: str | None = None) -> list:
    """Local video file as Qwen ``video`` modality (sampled frames in-processor)."""
    task = (user_text or "").strip() or config.VIDEO_FILE_USER_TASK
    return [
        {"role": "system", "content": [{"type": "text", "text": config.VIDEO_FILE_SYSTEM}]},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": video_path},
                {"type": "text", "text": task},
            ],
        },
    ]


def combined_audio_image_transcript_messages(
    *,
    video_path: str | None,
    image_path: str | None,
    transcript: str | None,
    user_text: str,
) -> list:
    """
    One user turn with optional video (file path), optional image, optional transcript, instruction.

    Note: the Hugging Face processor feeds sampled video frames to the model, not the MP4
    audio track. For reliable speech content, include ``transcript`` or use text-only context.
    """
    content = []
    if video_path:
        content.append({"type": "video", "video": video_path})
    if image_path:
        content.append({"type": "image", "image": image_path})

    blocks = []
    if transcript and transcript.strip():
        blocks.append(
            config.COMBINED_TRANSCRIPT_BLOCK_PREFIX + transcript.strip()
        )
    instruction = (user_text or "").strip() or config.COMBINED_FALLBACK_INSTRUCTION
    blocks.append(config.COMBINED_INSTRUCTION_HEADER + instruction)
    content.append({"type": "text", "text": "\n\n".join(blocks)})

    return [
        {"role": "system", "content": [{"type": "text", "text": config.COMBINED_SYSTEM}]},
        {"role": "user", "content": content},
    ]


def _gov_output_language_instruction() -> str:
    lang = (getattr(config, "GOV_CHECK_OUTPUT_LANGUAGE", None) or "match_document").strip().lower()
    if lang in ("match_document", "auto", "dynamic"):
        return getattr(config, "GOV_CHECK_OUTPUT_LANG_MATCH", "")
    if lang == "ar":
        return getattr(config, "GOV_CHECK_OUTPUT_LANG_AR", "")
    if lang == "en":
        return getattr(config, "GOV_CHECK_OUTPUT_LANG_EN", "")
    return getattr(config, "GOV_CHECK_OUTPUT_LANG_MATCH", "")


def government_check_messages(
    public_text: str,
    private_text: str,
    document_text: str,
) -> list:
    """System + user text with policy blocks and extracted document for mode 8 verification."""
    hint = _gov_output_language_instruction()
    body = (
        config.GOV_CHECK_USER_INSTRUCTION
        + "\n\n--- Output language ---\n"
        + hint
        + "\n\n--- PUBLIC POLICY ---\n"
        + public_text
        + "\n\n--- PRIVATE POLICY ---\n"
        + private_text
        + "\n\n--- DOCUMENT ---\n"
        + document_text
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": config.GOV_CHECK_SYSTEM}]},
        {"role": "user", "content": [{"type": "text", "text": body}]},
    ]
