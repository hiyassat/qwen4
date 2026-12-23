import os
import sys
import time
from datetime import datetime
from pathlib import Path

import config  # noqa: F401 — set HF_HOME before Hugging Face Hub is used

import monitor
from generation import chat, chat_omni, chat_ocr
from modalities.audio import process_audio_file
from modalities.pdf import (
    cleanup_pdf_temp_dir,
    render_pdf_pages_to_temp_pngs,
)
from modalities.speech import listen_from_mic, speak_and_save
from ocr_pipeline import ocr_pdf_page_with_retries
from prompts import (
    audio_file_summary_messages,
    combined_audio_image_transcript_messages,
    custom_image_messages,
    custom_pdf_messages,
    image_ocr_messages,
    mic_video_messages,
    omni_audio_file_messages,
    omni_mic_messages,
    pdf_pages_ocr_messages,
    text_prompt,
    video_file_messages,
)


def _pdf_wall_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _pdf_duration_pretty(seconds: float) -> str:
    """Wall duration as minutes + seconds (Eqraa ocr_main style) when >= 60s."""
    if seconds < 60.0:
        return f"{seconds:.2f}s"
    m = int(seconds // 60)
    s = seconds - m * 60
    return f"{seconds:.2f}s ({m}m {s:.2f}s)"


def _pdf_output_txt_filename(pdf_path: str) -> str:
    """Save as ``{pdf_stem}-qwen.txt`` (PDF basename without extension + ``-qwen``)."""
    stem = Path(pdf_path).stem
    forbidden = '<>:"/\\|?*\x00'
    safe = "".join("_" if c in forbidden or ord(c) < 32 else c for c in stem).strip()
    if not safe:
        safe = "document"
    if len(safe) > 200:
        safe = safe[:200]
    return f"{safe}-qwen.txt"


def _gov_report_filename(doc_path: str) -> str:
    """Save under ``tts_output/gov-check-{stem}-report.txt``."""
    stem = Path(doc_path).stem
    forbidden = '<>:"/\\|?*\x00'
    safe = "".join("_" if c in forbidden or ord(c) < 32 else c for c in stem).strip()
    if not safe:
        safe = "document"
    if len(safe) > 200:
        safe = safe[:200]
    return f"gov-check-{safe}-report.txt"


def run_text_mode():
    """Plain text conversation."""
    monitor.mlog("app", "mode=1 text chat")
    session = "text_session_001"
    user_input = (config.TEXT_CHAT_ONE_SHOT or "").strip()
    if not user_input:
        user_input = input("You: ").strip()
    if not user_input:
        monitor.mlog("app", "empty input, exit mode")
        return
    messages = text_prompt(user_input)
    answer = chat(messages, session)
    print(config.PRINT_QWEN_PREFIX + answer)

    if input(config.PROMPT_TEXT_CHAT_SAVE).strip().lower() == "y":
        speak_and_save(answer)


def run_mic_mode():
    """Microphone → Qwen4 video frames, or Omni Thinker (real audio) per config."""
    monitor.mlog("app", "mode=2 microphone")
    use_omni = getattr(config, "OMNI_USE_FOR_SPEECH_MODES", False)
    if use_omni:
        print(config.PRINT_OMNI_MODE_HINT, end="")
    else:
        print(getattr(config, "PRINT_SPEECH_MODEL_LIMITATION", ""), end="")
    try:
        media_path = listen_from_mic(mux_to_mp4=not use_omni)
    except RuntimeError as e:
        print(f"[!] {e}")
        return
    if not media_path:
        print(config.MSG_MIC_NO_RECORDING)
        return

    session = "mic_session_001"
    try:
        if use_omni:
            messages = omni_mic_messages(media_path)
            answer = chat_omni(messages, session)
        else:
            messages = mic_video_messages(media_path)
            answer = chat(messages, session)
        print(config.PRINT_QWEN_PREFIX + answer)
        out = speak_and_save(answer)
        print(config.PRINT_SAVED.format(path=out))
    finally:
        os.unlink(media_path)


def run_audio_file_mode(audio_path: str):
    """Audio file → Qwen4 (as video) or Omni Thinker (raw audio) per config."""
    monitor.mlog("app", f"mode=3 audio_file path={audio_path!r}")
    use_omni = getattr(config, "OMNI_USE_FOR_SPEECH_MODES", False)
    if use_omni:
        print(config.PRINT_OMNI_MODE_HINT, end="")
    else:
        print(getattr(config, "PRINT_SPEECH_MODEL_LIMITATION", ""), end="")
    session = f"audio_{abs(hash(audio_path)) % config.SESSION_HASH_MOD_AUDIO}"
    if use_omni:
        messages = omni_audio_file_messages(audio_path)
        answer = chat_omni(messages, session)
        print(config.PRINT_QWEN_SUMMARY + answer)
        out = speak_and_save(answer)
        print(config.PRINT_SAVED.format(path=out))
        return
    video_path = process_audio_file(audio_path)
    monitor.mlog("app", f"temp mp4 for model: {video_path!r}")
    try:
        messages = audio_file_summary_messages(video_path)
        answer = chat(messages, session)
        print(config.PRINT_QWEN_SUMMARY + answer)
        out = speak_and_save(answer)
        print(config.PRINT_SAVED.format(path=out))
    finally:
        os.unlink(video_path)


def _resolve_custom_image_prompt() -> str:
    """Prompt from CUSTOM_IMAGE_PROMPT_FILE, then CUSTOM_IMAGE_USER_PROMPT, then runtime input."""
    pf = (getattr(config, "CUSTOM_IMAGE_PROMPT_FILE", None) or "").strip()
    if pf:
        p = Path(config.resolve_input_path(pf))
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace").strip()
        monitor.mlog("app", f"custom image prompt file not found: {p!r}")

    inline = (getattr(config, "CUSTOM_IMAGE_USER_PROMPT", None) or "").strip()
    if inline:
        return inline

    asked = input(config.PROMPT_CUSTOM_IMAGE_PROMPT_FILE).strip()
    if asked:
        p = Path(config.resolve_input_path(asked))
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace").strip()
        print(config.MSG_GOV_FILE_NOT_FOUND.format(path=asked))

    typed = input(config.PROMPT_CUSTOM_IMAGE_INLINE).strip()
    if typed:
        return typed

    print(
        "\nPaste your custom prompt below. End with a blank line "
        "(press Enter twice on empty lines to cancel with no prompt):\n",
        flush=True,
    )
    lines: list[str] = []
    blank_pending = False
    while True:
        line = input()
        if line == "":
            if lines:
                break
            if blank_pending:
                break
            blank_pending = True
            continue
        blank_pending = False
        lines.append(line)
    return "\n".join(lines).strip()


def _custom_image_chat(
    messages: list,
    session: str,
    *,
    max_new_tokens: int,
) -> str:
    return chat(
        messages,
        session,
        enable_thinking=False,
        max_new_tokens=max_new_tokens,
        strip_answer=True,
    )


def _run_custom_pdf_mode(pdf_path: str, user_prompt: str, sys_text: str | None) -> None:
    """Rasterize PDF → custom prompt per page or all pages in one call."""
    monitor.mlog("app", f"mode=9 custom PDF path={pdf_path!r}")
    tmpdir = None
    session = f"custom_pdf_{abs(hash(pdf_path)) % config.SESSION_HASH_MOD_COMBO}"
    mt = getattr(config, "CUSTOM_IMAGE_MAX_NEW_TOKENS", None)
    max_toks = int(mt) if mt is not None else int(config.MAX_NEW_TOKENS)
    page_by_page = bool(getattr(config, "CUSTOM_IMAGE_PDF_PAGE_BY_PAGE", True))
    bar_len = int(getattr(config, "PDF_PAGE_SEPARATOR_BAR_LEN", 70))
    bar = "=" * max(bar_len, 3)

    dpi_kw: int | None
    _dpi_raw = getattr(config, "PDF_RENDER_DPI", None)
    try:
        dpi_kw = int(_dpi_raw) if _dpi_raw is not None else None
    except (TypeError, ValueError):
        dpi_kw = None
    if dpi_kw is not None and dpi_kw <= 0:
        dpi_kw = None

    try:
        tmpdir, page_paths = render_pdf_pages_to_temp_pngs(
            pdf_path,
            max_pages=config.PDF_MAX_PAGES,
            zoom=config.PDF_RENDER_ZOOM,
            dpi=dpi_kw,
        )
        total = len(page_paths)
        if not total:
            print(config.MSG_CUSTOM_PDF_NO_PAGES.format(path=pdf_path))
            return

        if page_by_page:
            chunks: list[str] = []
            for i, pth in enumerate(page_paths, start=1):
                page_task = user_prompt
                if total > 1:
                    page_task = f"(صفحة {i} من {total})\n\n{user_prompt}"
                msgs = custom_image_messages(pth, page_task, system_prompt=sys_text)
                part = _custom_image_chat(
                    msgs, f"{session}_p{i}", max_new_tokens=max_toks
                )
                if total > 1:
                    chunks.append(f"\n{bar}\nPAGE {i}\n{bar}\n\n{part}")
                else:
                    chunks.append(part)
            answer = "".join(chunks)
        else:
            msgs = custom_pdf_messages(page_paths, user_prompt, system_prompt=sys_text)
            answer = _custom_image_chat(msgs, session, max_new_tokens=max_toks)

        print(config.PRINT_QWEN_CUSTOM_IMAGE + answer)
        if input(config.PROMPT_TEXT_CHAT_SAVE).strip().lower() == "y":
            speak_and_save(answer)
    finally:
        if tmpdir:
            cleanup_pdf_temp_dir(tmpdir)


def run_custom_image_mode(image_path: str):
    """Image or PDF + user-defined prompt (dynamic; not fixed OCR layout rules)."""
    monitor.mlog("app", f"mode=9 custom path={image_path!r}")
    if not Path(image_path).is_file():
        print(config.MSG_CUSTOM_IMAGE_NOT_FOUND.format(path=image_path))
        return

    user_prompt = _resolve_custom_image_prompt()
    if not user_prompt:
        print(config.MSG_CUSTOM_IMAGE_PROMPT_EMPTY)
        return

    sys_text = (getattr(config, "CUSTOM_IMAGE_SYSTEM", None) or "").strip() or None

    if image_path.lower().endswith(".pdf"):
        _run_custom_pdf_mode(image_path, user_prompt, sys_text)
        return

    messages = custom_image_messages(image_path, user_prompt, system_prompt=sys_text)
    mt = getattr(config, "CUSTOM_IMAGE_MAX_NEW_TOKENS", None)
    max_toks = int(mt) if mt is not None else int(config.MAX_NEW_TOKENS)
    session = f"custom_img_{abs(hash(image_path)) % config.SESSION_HASH_MOD_AUDIO}"
    answer = _custom_image_chat(messages, session, max_new_tokens=max_toks)
    print(config.PRINT_QWEN_CUSTOM_IMAGE + answer)

    if input(config.PROMPT_TEXT_CHAT_SAVE).strip().lower() == "y":
        speak_and_save(answer)


def run_ocr_mode(image_path: str):
    """Image → Qwen vision → analysis + optional save."""
    monitor.mlog("app", f"mode=4 image path={image_path!r}")
    session = f"ocr_{abs(hash(image_path)) % config.SESSION_HASH_MOD_AUDIO}"
    messages = image_ocr_messages(image_path)
    answer = chat_ocr(
        messages,
        session,
        max_new_tokens=int(getattr(config, "MAX_NEW_TOKENS", 512)),
        strip_answer=True,
        use_eqraa_pdf_path=False,
    )
    print(config.PRINT_QWEN_IMAGE + answer)

    if input(config.PROMPT_TEXT_CHAT_SAVE).strip().lower() == "y":
        speak_and_save(answer)


def run_pdf_mode(pdf_path: str):
    """Rasterize PDF pages to PNGs → Qwen vision (Eqraa-style layout OCR or legacy batch)."""
    monitor.mlog("app", f"mode=6 pdf path={pdf_path!r}")
    if not Path(pdf_path).is_file():
        print(config.MSG_PDF_NOT_FOUND.format(path=pdf_path))
        return
    user_text = (config.PDF_USER_TEXT or "").strip()
    if not user_text:
        user_text = input(config.PROMPT_PDF_USER_TEXT).strip()

    pdf_label = Path(pdf_path).name
    if getattr(config, "PDF_WALL_CLOCK_BRACKETS", False):
        print(f"\n[PDF START] {_pdf_wall_ts()} | {pdf_label}", flush=True)
        print(f"            path: {pdf_path}", flush=True)

    tmpdir = None
    session = f"pdf_{abs(hash(pdf_path)) % config.SESSION_HASH_MOD_COMBO}"
    pdf_profile_t0 = time.perf_counter()

    dpi_kw: int | None
    _dpi_raw = getattr(config, "PDF_RENDER_DPI", None)
    try:
        dpi_kw = int(_dpi_raw) if _dpi_raw is not None else None
    except (TypeError, ValueError):
        dpi_kw = None
    if dpi_kw is not None and dpi_kw <= 0:
        dpi_kw = None

    page_by_page = getattr(config, "PDF_OCR_PAGE_BY_PAGE", True)
    bar_len = int(getattr(config, "PDF_PAGE_SEPARATOR_BAR_LEN", 70))
    bar = "=" * max(bar_len, 3)
    answer = ""
    _pdf_mt = getattr(config, "PDF_MAX_NEW_TOKENS", None)
    _pdf_max_toks = int(_pdf_mt) if _pdf_mt is not None else int(config.MAX_NEW_TOKENS)
    _batch_size = max(1, int(getattr(config, "PDF_OCR_PAGE_BATCH_SIZE", 4)))
    _long_doc_thr = int(getattr(config, "PDF_OCR_LONG_DOC_PAGE_THRESHOLD", 12))
    _long_doc_batch = max(1, int(getattr(config, "PDF_OCR_LONG_DOC_BATCH_SIZE", 2)))
    render_wall_s = 0.0
    qwen_wall_s = 0.0
    n_pages = 0
    raster_label = f"dpi={dpi_kw}" if dpi_kw else f"zoom={config.PDF_RENDER_ZOOM}"
    ocr_mode = "per-page" if page_by_page else "single-call"

    try:
        with monitor.mtime(
            "pdf",
            f"TOTAL {pdf_label} (rasterize + Qwen + print + temp cleanup)",
        ):
            t_render0 = time.perf_counter()
            tmpdir, page_paths = render_pdf_pages_to_temp_pngs(
                pdf_path,
                max_pages=config.PDF_MAX_PAGES,
                zoom=config.PDF_RENDER_ZOOM,
                dpi=dpi_kw,
            )
            render_wall_s = time.perf_counter() - t_render0
            n_pages = len(page_paths)

            t_qwen0 = time.perf_counter()
            if page_by_page:
                total = len(page_paths)
                if total >= _long_doc_thr:
                    _batch_size = min(_batch_size, _long_doc_batch)
                chunks: list[str] = []
                for start in range(0, total, _batch_size):
                    batch = page_paths[start : start + _batch_size]
                    for offset, pth in enumerate(batch, start=1):
                        i = start + offset
                        sep = f"\n{bar}\nPAGE {i}\n{bar}\n\n"
                        chunks.append(sep)
                        max_attempts = max(
                            1, int(getattr(config, "OCR_PAGE_MAX_ATTEMPTS", 3))
                        )

                        def _log_retry(msg: str) -> None:
                            monitor.mlog("pdf", msg)

                        page_text, page_meta = ocr_pdf_page_with_retries(
                            image_path=pth,
                            pdf_path=pdf_path,
                            page_num=i,
                            total_pages=total,
                            session_base=session,
                            user_text=user_text or None,
                            tmpdir=tmpdir,
                            dpi_kw=dpi_kw,
                            max_attempts=max_attempts,
                            pdf_max_toks=_pdf_max_toks,
                            log_fn=_log_retry,
                        )
                        chunks.append(page_text)
                        if page_meta.get("profiles_used"):
                            monitor.mlog(
                                "pdf",
                                f"page {i}/{total} profiles={page_meta.get('profiles_used')} "
                                f"score={page_meta.get('score', 0):.2f}",
                            )
                answer = "".join(chunks)
            else:
                messages = pdf_pages_ocr_messages(page_paths, user_text or None)
                with monitor.mtime("pdf", f"Qwen chat only: {pdf_label}"):
                    answer = chat_ocr(
                        messages,
                        session,
                        max_new_tokens=_pdf_max_toks,
                        strip_answer=False,
                        use_eqraa_pdf_path=getattr(
                            config, "PDF_USE_QWEN_VL_UTILS_PATH", True
                        ),
                    )
            qwen_wall_s = time.perf_counter() - t_qwen0
            print(config.PRINT_QWEN_PDF + answer)
            cleanup_pdf_temp_dir(tmpdir)
            tmpdir = None
    finally:
        cleanup_pdf_temp_dir(tmpdir)

    dt = time.perf_counter() - pdf_profile_t0
    if getattr(config, "PDF_PROFILE_SUMMARY_LINE", True):
        pretty = _pdf_duration_pretty(dt)
        other_s = max(0.0, dt - render_wall_s - qwen_wall_s)
        print(
            f"[PDF profile] TOTAL {pdf_label}: {pretty} | "
            f"pages={n_pages} {raster_label} {ocr_mode} | "
            f"render={render_wall_s:.2f}s qwen={qwen_wall_s:.2f}s other≈{other_s:.2f}s "
            f"(print+cleanup+overhead; save prompt not timed)",
            flush=True,
        )
    if getattr(config, "PDF_WALL_CLOCK_BRACKETS", False):
        print(
            f"[PDF END]   {_pdf_wall_ts()} | {pdf_label} | duration: {dt:.2f}s",
            flush=True,
        )
    if input(config.PROMPT_TEXT_CHAT_SAVE).strip().lower() == "y":
        speak_and_save(answer, filename=_pdf_output_txt_filename(pdf_path))


def run_video_mode(video_path: str):
    """Video file → Qwen video modality (sampled frames)."""
    monitor.mlog("app", f"mode=7 video path={video_path!r}")
    if not Path(video_path).is_file():
        print(config.MSG_VIDEO_NOT_FOUND.format(path=video_path))
        return
    user_text = (config.VIDEO_USER_TEXT or "").strip()
    if not user_text:
        user_text = input(config.PROMPT_VIDEO_USER_TEXT).strip()

    session = f"video_{abs(hash(video_path)) % config.SESSION_HASH_MOD_COMBO}"
    messages = video_file_messages(video_path, user_text or None)
    answer = chat(messages, session)
    print(config.PRINT_QWEN_VIDEO + answer)
    if input(config.PROMPT_TEXT_CHAT_SAVE).strip().lower() == "y":
        speak_and_save(answer)


def _gov_split_policy_input(line: str) -> list[str]:
    """Semicolon-separated paths from a single prompt line (optional multi-file)."""
    s = (line or "").strip()
    if not s:
        return []
    if ";" in s:
        return [p.strip() for p in s.split(";") if p.strip()]
    return [s]


def _gov_policy_lists_from_config() -> tuple[list[str], list[str]]:
    pub = getattr(config, "GOV_POLICY_PUBLIC_PATHS", None)
    priv = getattr(config, "GOV_POLICY_PRIVATE_PATHS", None)
    pub_list = [p.strip() for p in pub if (p or "").strip()] if pub else []
    priv_list = [p.strip() for p in priv if (p or "").strip()] if priv else []
    if not pub_list:
        p = (config.GOV_POLICY_PUBLIC_PATH or "").strip()
        if p:
            pub_list = [p]
    if not priv_list:
        p = (config.GOV_POLICY_PRIVATE_PATH or "").strip()
        if p:
            priv_list = [p]
    return pub_list, priv_list


def run_government_check_mode(doc_path: str):
    """
    Verify a document (.pdf, .txt, or .docx) against configurable public/private policy files
    (.txt, .md, .docx, .pdf, or images — see config GOV_POLICY_*_PATHS).
    Uses private-first topic rules (see config GOV_CHECK_* and ``government_check`` package).
    """
    monitor.mlog("app", f"mode=8 government_check path={doc_path!r}")
    if not Path(doc_path).is_file():
        print(config.MSG_GOV_DOCUMENT_NOT_FOUND.format(path=doc_path))
        return

    pub_list, priv_list = _gov_policy_lists_from_config()
    if not pub_list:
        pub_list = _gov_split_policy_input(input(config.PROMPT_GOV_POLICY_PUBLIC).strip())
    if not priv_list:
        priv_list = _gov_split_policy_input(input(config.PROMPT_GOV_POLICY_PRIVATE).strip())
    if not pub_list or not priv_list:
        print("[!] Both public and private policy paths are required.")
        return

    print("\n[Mode 8] Using these resolved paths (from config.py unless you were prompted):")
    print(f"  Document: {doc_path}")
    for i, p in enumerate(pub_list, start=1):
        print(f"  Public [{i}]: {config.resolve_input_path(p)}")
    for i, p in enumerate(priv_list, start=1):
        print(f"  Private [{i}]: {config.resolve_input_path(p)}")
    print(
        "  (Findings depend on this document + policies. A different document or policy "
        "set yields a different report than e.g. radiation sample + apron .docx.)\n",
        flush=True,
    )

    from government_check import run_government_check

    try:
        _data, report, meta = run_government_check(doc_path, pub_list, priv_list)
    except FileNotFoundError as e:
        pn = getattr(e, "filename", None) or str(e)
        print(config.MSG_GOV_FILE_NOT_FOUND.format(path=pn))
        return
    except ValueError as e:
        if "unsupported" in str(e).lower():
            print(config.MSG_GOV_UNSUPPORTED_DOCUMENT.format(path=doc_path))
        else:
            print(f"[!] {e}")
        return

    monitor.mlog(
        "app",
        "gov_check ok public_paths="
        f"{meta.get('public_paths')!r} private_paths={meta.get('private_paths')!r}",
    )
    print(config.PRINT_GOV_CHECK_HEADER + report)
    if input(config.PROMPT_GOV_CHECK_SAVE).strip().lower() == "y":
        out = speak_and_save(report, filename=_gov_report_filename(doc_path))
        print(config.PRINT_SAVED.format(path=out))


def run_combined_mode():
    """
    Optional audio file + optional image + optional transcript + text instruction → Qwen.
    Audio is muxed to MP4; the model receives sampled video frames (see config / prompts).
    Reply is saved under tts_output/ as UTF-8 text (no speech synthesis).
    Paths/text can be set in config.py (COMBINED_*); empty config values fall back to input().
    """
    monitor.mlog("app", "mode=5 combined (audio+image+transcript+text)")
    audio_raw = (config.COMBINED_AUDIO_PATH or "").strip()
    if not audio_raw:
        audio_raw = input(config.PROMPT_COMBINED_AUDIO).strip()
    audio_in = config.resolve_input_path(audio_raw) if audio_raw else ""
    monitor.mlog("app", f"resolved audio={audio_in or '(none)'}")

    image_raw = (config.COMBINED_IMAGE_PATH or "").strip()
    if not image_raw:
        image_raw = input(config.PROMPT_COMBINED_IMAGE).strip()
    image_in = config.resolve_input_path(image_raw) if image_raw else ""
    monitor.mlog("app", f"resolved image={image_in or '(none)'}")

    transcript_path_cfg = (config.COMBINED_TRANSCRIPT_TXT_PATH or "").strip()
    transcript = None
    if transcript_path_cfg:
        p = Path(config.resolve_input_path(transcript_path_cfg))
        if not p.is_file():
            print(config.MSG_COMBINED_TRANSCRIPT_NOT_FOUND.format(path=p))
            return
        transcript = p.read_text(encoding="utf-8", errors="replace")
    else:
        transcript_path = input(config.PROMPT_COMBINED_TRANSCRIPT_FILE).strip()
        if transcript_path:
            p = Path(config.resolve_input_path(transcript_path))
            if not p.is_file():
                print(config.MSG_COMBINED_TRANSCRIPT_NOT_FOUND.format(path=p))
                return
            transcript = p.read_text(encoding="utf-8", errors="replace")
        else:
            inline_cfg = (config.COMBINED_TRANSCRIPT_INLINE or "").strip()
            if inline_cfg:
                transcript = inline_cfg
            else:
                inline = input(config.PROMPT_COMBINED_TRANSCRIPT_INLINE).strip()
                if inline:
                    transcript = inline

    user_text = (config.COMBINED_USER_TEXT or "").strip()
    if not user_text:
        user_text = input(config.PROMPT_COMBINED_USER_TEXT).strip()
    monitor.mlog(
        "app",
        f"transcript={'yes ' + str(len(transcript)) + ' chars' if transcript else 'no'} "
        f"user_text_len={len(user_text)}",
    )

    if not audio_in and not image_in and not user_text:
        print(config.MSG_COMBINED_NEED_INPUT)
        return

    if image_in and not Path(image_in).is_file():
        print(config.MSG_COMBINED_IMAGE_NOT_FOUND.format(path=image_in))
        return

    video_path = None
    session_key = 0
    if audio_in:
        session_key ^= abs(hash(audio_in))
    if image_in:
        session_key ^= abs(hash(image_in))
    session = f"combo_{session_key % config.SESSION_HASH_MOD_COMBO}"
    monitor.mlog("app", f"session_id={session}")

    try:
        if audio_in:
            video_path = process_audio_file(audio_in)
            monitor.mlog("app", f"wrapped audio → {video_path!r}")

        messages = combined_audio_image_transcript_messages(
            video_path=video_path,
            image_path=image_in or None,
            transcript=transcript,
            user_text=user_text,
        )
        answer = chat(messages, session)
        print(config.PRINT_QWEN_PREFIX + answer)
        out = speak_and_save(answer)
        print(config.PRINT_SAVED_COMBO.format(path=out))
        monitor.mlog("app", f"combined mode finished, saved {out!r}")
    finally:
        if video_path:
            os.unlink(video_path)
            monitor.mlog("app", f"removed temp mp4 {video_path!r}")


# ── Menu (labels from config.MODE_LABELS) ───────────────────────────────────
MODES = {
    "1": (run_text_mode, None),
    "2": (run_mic_mode, None),
    "3": (run_audio_file_mode, config.PROMPT_PATH_AUDIO_FILE),
    "4": (run_ocr_mode, config.PROMPT_PATH_IMAGE_FILE),
    "5": (run_combined_mode, None),
    "6": (run_pdf_mode, config.PROMPT_PATH_PDF_FILE),
    "7": (run_video_mode, config.PROMPT_PATH_VIDEO_FILE),
    "8": (run_government_check_mode, config.PROMPT_PATH_GOV_DOCUMENT),
    "9": (run_custom_image_mode, config.PROMPT_PATH_CUSTOM_IMAGE),
}

if __name__ == "__main__":
    monitor.mlog("app", f"MONITOR_LOGS={getattr(config, 'MONITOR_LOGS', True)} LAZY_MODEL_LOAD={config.LAZY_MODEL_LOAD}")
    if not config.LAZY_MODEL_LOAD:
        import model_loader

        monitor.mlog("app", "eager load: ensure_loaded() before menu")
        model_loader.ensure_loaded()
    else:
        print("\n" + config.PRINT_DEFERRED_MODEL_LOAD)
    print("\n" + config.APP_TITLE)
    for k in MODES:
        print(f"  {k}. {config.MODE_LABELS[k]}")

    choice = input(config.PROMPT_SELECT_MODE).strip()
    monitor.mlog("app", f"user selected mode={choice!r}")

    if choice not in MODES:
        print(config.MSG_INVALID_CHOICE)
        sys.exit(1)

    func, prompt = MODES[choice]

    if prompt:
        if choice == "3":
            raw = (config.PATH_AUDIO_FILE or "").strip()
            if not raw:
                raw = input(prompt).strip()
            arg = config.resolve_input_path(raw) if raw else ""
        elif choice == "4":
            raw = (config.PATH_IMAGE_FILE or "").strip()
            if not raw:
                raw = input(prompt).strip()
            arg = config.resolve_input_path(raw) if raw else ""
        elif choice == "9":
            raw = (config.PATH_CUSTOM_IMAGE or "").strip()
            if not raw:
                raw = input(prompt).strip()
            arg = config.resolve_input_path(raw) if raw else ""
        elif choice == "6":
            raw = (config.PATH_PDF_FILE or "").strip()
            if not raw:
                raw = input(prompt).strip()
            arg = config.resolve_input_path(raw) if raw else ""
        elif choice == "7":
            raw = (config.PATH_VIDEO_FILE or "").strip()
            if not raw:
                raw = input(prompt).strip()
            arg = config.resolve_input_path(raw) if raw else ""
        elif choice == "8":
            raw = (config.GOV_CHECK_DOCUMENT_PATH or "").strip()
            if not raw:
                raw = input(prompt).strip()
            arg = config.resolve_input_path(raw) if raw else ""
        else:
            raw = input(prompt).strip()
            arg = config.resolve_input_path(raw) if raw else ""
        monitor.mlog("app", f"resolved path arg={arg!r} (mode {choice})")
        if choice in ("3", "4", "6", "7", "8", "9") and not arg:
            print(config.MSG_PATH_EMPTY)
            sys.exit(1)
        func(arg)
    else:
        func()
