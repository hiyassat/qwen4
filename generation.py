import base64
import gc
import json
import re
import sys
import uuid
from pathlib import Path

import torch
from transformers import TextStreamer

import config
import model_loader
import monitor
from ocr_postprocess import sanitize_ocr_text

# ── Qwen3 Omni MoE Thinker or Qwen2.5-Omni Thinker (lazy; real audio) ───────
_omni_processor = None
_omni_model = None

# ── Qwen4 assistant output uses these markers (see encoding_qwen4.py) ─────────
_THINK_OPEN = "<redacted_thinking>"
_THINK_CLOSE = "</redacted_thinking>"
_VALID_REASONING_EFFORTS = ("xhigh", "high", "low", "off")


def resolve_reasoning_effort(
    reasoning_effort: str | None = None,
    enable_thinking: bool | None = None,
) -> str:
    """Resolve Qwen4 reasoning_effort ('xhigh' | 'high' | 'low' | 'off')."""
    if reasoning_effort is not None and str(reasoning_effort).strip():
        eff = str(reasoning_effort).strip().lower()
        if eff in _VALID_REASONING_EFFORTS:
            return eff
        raise ValueError(
            f"Invalid reasoning_effort {reasoning_effort!r}. Must be one of {_VALID_REASONING_EFFORTS}."
        )
    if enable_thinking is False:
        return "off"
    cfg_eff = (getattr(config, "REASONING_EFFORT", "high") or "high").strip().lower()
    if cfg_eff not in _VALID_REASONING_EFFORTS:
        cfg_eff = "high"
    if enable_thinking is True:
        return "high" if cfg_eff == "off" else cfg_eff
    if not getattr(config, "THINKING_MODE", True):
        return "off"
    return cfg_eff


def resolve_qwen4_sampling_params(
    *,
    reasoning_effort: str | None = None,
    enable_thinking: bool | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
) -> dict:
    """Return Qwen4 sampling parameters aligned with thinking vs non-thinking best practices."""
    eff = resolve_reasoning_effort(reasoning_effort, enable_thinking)
    is_thinking = eff != "off"
    if is_thinking:
        defaults = {
            "temperature": float(getattr(config, "GEN_TEMPERATURE", 1.0)),
            "top_p": float(getattr(config, "GEN_TOP_P", 0.95)),
            "top_k": int(getattr(config, "GEN_TOP_K", 20)),
            "min_p": float(getattr(config, "GEN_MIN_P", 0.0)),
            "presence_penalty": float(getattr(config, "GEN_PRESENCE_PENALTY", 0.0)),
            "repetition_penalty": float(getattr(config, "GEN_REPETITION_PENALTY", 1.0)),
        }
    else:
        defaults = {
            "temperature": float(getattr(config, "NON_THINKING_TEMPERATURE", 0.7)),
            "top_p": float(getattr(config, "NON_THINKING_TOP_P", 0.80)),
            "top_k": int(getattr(config, "NON_THINKING_TOP_K", 20)),
            "min_p": float(getattr(config, "NON_THINKING_MIN_P", 0.0)),
            "presence_penalty": float(getattr(config, "NON_THINKING_PRESENCE_PENALTY", 1.5)),
            "repetition_penalty": float(getattr(config, "NON_THINKING_REPETITION_PENALTY", 1.0)),
        }

    if temperature is not None:
        defaults["temperature"] = float(temperature)
    if top_p is not None:
        defaults["top_p"] = float(top_p)
    if top_k is not None:
        defaults["top_k"] = int(top_k)
    if min_p is not None:
        defaults["min_p"] = float(min_p)
    if presence_penalty is not None:
        defaults["presence_penalty"] = float(presence_penalty)
    if repetition_penalty is not None:
        defaults["repetition_penalty"] = float(repetition_penalty)
    defaults["reasoning_effort"] = eff
    defaults["is_thinking"] = is_thinking
    return defaults


# ``qwen_vl_utils`` + ``do_resize=False`` matches Qwen2.5-VL (Eqraa); Qwen3.x vision layout differs.
_EQRAA_VL_INCOMPAT_MODEL_LOGGED = False


def _model_supports_eqraa_qwen_vl_utils() -> bool:
    """Eqraa ocr_processor VL path is only valid for Qwen2.5-VL–style checkpoints."""
    n = (getattr(config, "MODEL_NAME", "") or "").lower().replace("_", "-")
    if "qwen3" in n:
        return False
    if "2.5-vl" in n or "2-5-vl" in n:
        return True
    return False


def _summarize_messages(messages: list) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "?")
        c = m.get("content")
        if isinstance(c, list):
            types = [x.get("type", "?") for x in c if isinstance(x, dict)]
            parts.append(f"{role}:[{','.join(types)}]")
        else:
            parts.append(f"{role}:str(len={len(str(c))})")
    return " ".join(parts)


def parse_response(text: str, *, strip_answer: bool = True) -> dict:
    for open_tag, close_tag in [
        (_THINK_OPEN, _THINK_CLOSE),
        ("<think>", "</think>"),
    ]:
        if open_tag in text and close_tag in text:
            s = text.index(open_tag) + len(open_tag)
            e = text.index(close_tag)
            ans = text[e + len(close_tag) :]
            for sp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                ans = ans.replace(sp, "")
            if strip_answer:
                ans = ans.strip()
            return {
                "thinking": text[s:e].strip(),
                "answer": ans,
            }
    if "</think>" in text:
        parts = text.split("</think>", 1)
        ans = parts[1]
        for sp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
            ans = ans.replace(sp, "")
        if strip_answer:
            ans = ans.strip()
        return {"thinking": parts[0].replace("<think>", "").strip(), "answer": ans}

    if "Thinking Process:" in text:
        for marker in ("Final Output Generation:", "Final Response:", "Final Answer:", "Final Output:"):
            if marker in text:
                parts = text.split(marker, 1)
                ans = parts[1]
                for sp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                    ans = ans.replace(sp, "")
                if strip_answer:
                    ans = ans.strip().lstrip('* "\'`').rstrip('"\'`').strip()
                return {"thinking": parts[0].strip(), "answer": ans}

    ans = text
    for sp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        ans = ans.replace(sp, "")
    if strip_answer:
        return {"thinking": None, "answer": ans.strip()}
    return {"thinking": None, "answer": ans}


def _eqraa_sanitize_video_kwargs(video_kwargs: dict | None) -> dict:
    """Eqraa ocr_processor: empty fps list breaks HF validation."""
    if not video_kwargs:
        return {}
    out = dict(video_kwargs)
    fps = out.get("fps")
    if isinstance(fps, list):
        if len(fps) == 0:
            out["fps"] = None
        else:
            for x in fps:
                if isinstance(x, (int, float)):
                    out["fps"] = x
                    break
            else:
                out["fps"] = None
    return out


def _chat_via_qwen_vl_utils(
    messages: list,
    session_id: str,
    *,
    think: bool,
    max_new_tokens: int,
    num_beams: int | None,
    repetition_penalty: float | None,
    no_repeat_ngram_size: int | None,
    decode_skip_special_tokens: bool,
    strip_answer: bool,
) -> str:
    """Eqraa ocr_v0.1.0 transcribe path: tokenize=False template + process_vision_info + do_resize=False."""
    from qwen_vl_utils import process_vision_info

    model = model_loader.get_model()
    processor = model_loader.get_processor()

    with monitor.mtime("chat", "Eqraa path: apply_chat_template(tokenize=False)"):
        try:
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=think,
            )
        except TypeError:
            text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    with monitor.mtime("chat", "Eqraa path: process_vision_info + processor()"):
        try:
            images, videos, video_kwargs = process_vision_info(
                messages, return_video_kwargs=True
            )
            video_kwargs = _eqraa_sanitize_video_kwargs(video_kwargs)
        except TypeError:
            images, videos = process_vision_info(messages)
            video_kwargs = {}

        try:
            inputs = processor(
                text=[text],
                images=images,
                videos=videos,
                padding=True,
                return_tensors="pt",
                do_resize=False,
                **video_kwargs,
            )
        except TypeError:
            inputs = processor(
                text=[text],
                images=images,
                videos=videos,
                padding=True,
                return_tensors="pt",
            )

    dev = next(model.parameters()).device
    if hasattr(inputs, "to"):
        inputs = inputs.to(dev)
    else:
        inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inputs.items()}

    if "input_ids" in inputs:
        monitor.mlog(
            "chat",
            f"Eqraa path input_ids shape={tuple(inputs['input_ids'].shape)} device={inputs['input_ids'].device}",
        )

    gen_kw = dict(max_new_tokens=int(max_new_tokens), do_sample=False)
    if num_beams is not None:
        gen_kw["num_beams"] = int(num_beams)
    if repetition_penalty is not None:
        gen_kw["repetition_penalty"] = float(repetition_penalty)
    if no_repeat_ngram_size is not None and int(no_repeat_ngram_size) > 0:
        gen_kw["no_repeat_ngram_size"] = int(no_repeat_ngram_size)

    tok = processor.tokenizer
    pad_id = getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None)
    if pad_id is not None:
        gen_kw["pad_token_id"] = pad_id

    with monitor.mtime("chat", "Eqraa path: model.generate"):
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, **gen_kw)

    in_len = inputs["input_ids"].shape[1]
    trimmed = generated_ids[:, in_len:]
    raw = processor.batch_decode(
        trimmed,
        skip_special_tokens=decode_skip_special_tokens,
        clean_up_tokenization_spaces=False,
    )[0]
    parsed = parse_response(raw, strip_answer=strip_answer)
    if parsed["thinking"] and getattr(config, "THINKING_PREVIEW_MAX_CHARS", 0):
        prev = parsed["thinking"][: config.THINKING_PREVIEW_MAX_CHARS]
        print(
            f"\n{config.THINKING_SEPARATOR_LINE}\n"
            f"{config.THINKING_PREVIEW_LABEL}\n{prev}...\n"
            f"{config.THINKING_SEPARATOR_LINE}"
        )
    return parsed["answer"]


def unload_omni() -> None:
    """Free Omni Thinker weights (before loading Qwen4-35B-A3B VLM)."""
    global _omni_processor, _omni_model
    import gc

    if _omni_model is not None:
        del _omni_model
    if _omni_processor is not None:
        del _omni_processor
    _omni_processor = None
    _omni_model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ensure_omni_loaded() -> None:
    global _omni_processor, _omni_model
    if _omni_model is not None:
        return
    if getattr(config, "OMNI_UNLOAD_QWEN_FOR_OMNI", getattr(config, "OMNI_UNLOAD_QWEN35_FOR_OMNI", True)):
        model_loader.unload()

    family = (getattr(config, "OMNI_FAMILY", "qwen3") or "qwen3").strip().lower().replace("-", "_")
    name = config.OMNI_MODEL_NAME
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(config.PRINT_OMNI_LOADING.format(model=name, device=device))
    load_kw = dict(torch_dtype=dtype, trust_remote_code=True)

    if family in ("qwen3", "qwen3omni", "qwen3_omni"):
        from transformers import Qwen3OmniMoeProcessor, Qwen3OmniMoeThinkerForConditionalGeneration

        with monitor.mtime("omni", f"Qwen3OmniMoeProcessor.from_pretrained({name})"):
            _omni_processor = Qwen3OmniMoeProcessor.from_pretrained(name, trust_remote_code=True)
        with monitor.mtime("omni", f"Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained({name})"):
            if device == "cuda":
                _omni_model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
                    name, device_map="auto", **load_kw
                )
            else:
                _omni_model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
                    name, **load_kw
                ).to(device)
    elif family in ("qwen2_5", "qwen25", "qwen2.5", "qwen2_5_omni"):
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        with monitor.mtime("omni", f"Qwen2_5OmniProcessor.from_pretrained({name})"):
            _omni_processor = Qwen2_5OmniProcessor.from_pretrained(name, trust_remote_code=True)
        with monitor.mtime("omni", f"Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained({name})"):
            if device == "cuda":
                _omni_model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    name, device_map="auto", **load_kw
                )
            else:
                _omni_model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    name, **load_kw
                ).to(device)
    else:
        raise ValueError(
            f"Unknown OMNI_FAMILY={family!r}. Use 'qwen3' (Qwen3 Omni MoE Thinker) or 'qwen2_5' (Qwen2.5-Omni)."
        )
    _omni_model.eval()
    print(config.PRINT_OMNI_READY)


def _omni_collect_audio_paths(messages: list) -> list[str]:
    paths = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for b in c:
            if isinstance(b, dict) and b.get("type") == "audio" and b.get("audio"):
                paths.append(str(b["audio"]))
    return paths


def chat_omni(messages: list, session_id: str) -> str:
    """
    Omni Thinker (Qwen3 Omni MoE or Qwen2.5-Omni): one ``{"type":"audio","audio": path}``.
    Requires: ``pip install librosa``.
    """
    try:
        import librosa
    except ImportError as e:
        raise RuntimeError(
            "Omni audio needs librosa. Install: pip install librosa"
        ) from e

    monitor.mlog("chat", f"session={session_id!r} omni {_summarize_messages(messages)}")
    _ensure_omni_loaded()
    processor = _omni_processor
    model = _omni_model
    paths = _omni_collect_audio_paths(messages)
    if len(paths) != 1:
        raise ValueError(f"Omni chat expects exactly one audio block; found {len(paths)}")

    sr = processor.feature_extractor.sampling_rate
    kw = dict(sr=sr)
    dur = getattr(config, "OMNI_MAX_AUDIO_SECONDS", None)
    if dur is not None and float(dur) > 0:
        kw["duration"] = float(dur)
    y, _ = librosa.load(paths[0], **kw)

    with monitor.mtime("chat", "Omni apply_chat_template + processor"):
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=text, audio=[y], return_tensors="pt", padding=True)

    dev = next(model.parameters()).device
    inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inputs.items()}
    inputs["use_audio_in_video"] = False

    gen_kw = dict(max_new_tokens=int(getattr(config, "OMNI_MAX_NEW_TOKENS", 512)))
    temp = config.GEN_TEMPERATURE
    use_sample = config.GEN_DO_SAMPLE and temp is not None and temp > 0
    if use_sample:
        gen_kw["do_sample"] = True
        gen_kw["temperature"] = temp
        gen_kw["top_p"] = config.GEN_TOP_P
        gen_kw["top_k"] = config.GEN_TOP_K
    else:
        gen_kw["do_sample"] = False
    tok = processor.tokenizer
    pad_id = getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None)
    if pad_id is not None:
        gen_kw["pad_token_id"] = pad_id

    with monitor.mtime("chat", "Omni thinker.generate"):
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kw)
    in_len = inputs["input_ids"].shape[1]
    trimmed = out[:, in_len:]
    raw = tok.decode(trimmed[0], skip_special_tokens=False)
    parsed = parse_response(raw, strip_answer=True)
    if parsed["thinking"] and getattr(config, "THINKING_PREVIEW_MAX_CHARS", 0):
        prev = parsed["thinking"][: config.THINKING_PREVIEW_MAX_CHARS]
        print(
            f"\n{config.THINKING_SEPARATOR_LINE}\n"
            f"{config.THINKING_PREVIEW_LABEL}\n{prev}...\n"
            f"{config.THINKING_SEPARATOR_LINE}"
        )
    return parsed["answer"]


def _messages_have_video(messages: list) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") in ("video", "video_url"):
                    return True
    return False


def _image_to_base64(path_or_url: str) -> str:
    p = Path(path_or_url)
    if p.is_file():
        return base64.b64encode(p.read_bytes()).decode("utf-8")
    return ""


def _normalize_tool_calls_openai(raw_calls: list | None) -> list[dict] | None:
    """Normalize tool calls into strict OpenAI shape (unique id, type='function', arguments=JSON str)."""
    if not raw_calls:
        return None
    out: list[dict] = []
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        if not name:
            continue
        args = fn.get("arguments", "{}")
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"
        out.append({
            "id": str(tc_id),
            "type": "function",
            "function": {
                "name": name,
                "arguments": args,
            },
        })
    return out or None


def _parse_qwen_xml_tool_calls(text: str) -> tuple[str, list[dict] | None]:
    """Extract <tool_call> blocks emitted by Qwen4 transformers output into OpenAI tool_calls."""
    if not text or "<tool_call>" not in text:
        return text, None
    calls: list[dict] = []
    pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
    for block in pattern.findall(text):
        fn_match = re.search(r"<function=([^>]+)>(.*?)</function>", block, re.DOTALL)
        if fn_match:
            fn_name = fn_match.group(1).strip()
            body = fn_match.group(2)
            params: dict[str, object] = {}
            for p_name, p_val in re.findall(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", body, re.DOTALL):
                val_str = p_val.strip()
                try:
                    params[p_name.strip()] = json.loads(val_str)
                except Exception:
                    params[p_name.strip()] = val_str
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(params, ensure_ascii=False)},
            })
        else:
            try:
                parsed_json = json.loads(block.strip())
                if isinstance(parsed_json, dict) and parsed_json.get("name"):
                    args = parsed_json.get("arguments", {})
                    calls.append({
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": str(parsed_json["name"]),
                            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                        },
                    })
            except Exception:
                pass
    remaining = pattern.sub("", text).strip()
    return remaining, (calls or None)


def _messages_to_openai_format(messages: list) -> list[dict]:
    """Convert internal or OpenAI messages into OpenAI-compatible payloads preserving tool_calls/tool_call_id."""
    out: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")
        msg_obj: dict = {"role": role}
        if isinstance(content, list):
            parts: list[dict] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                t = item.get("type")
                if t == "text":
                    parts.append({"type": "text", "text": item.get("text", "")})
                elif t == "image":
                    src = str(item.get("image") or "")
                    b64 = _image_to_base64(src)
                    url = f"data:image/png;base64,{b64}" if b64 else src
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                elif t == "image_url":
                    parts.append(item)
                elif t in ("video", "video_url"):
                    src = str(item.get("video") or item.get("video_url") or "")
                    parts.append({"type": "video_url", "video_url": {"url": src}})
            if len(parts) == 1 and parts[0].get("type") == "text":
                msg_obj["content"] = parts[0]["text"]
            else:
                msg_obj["content"] = parts
        else:
            msg_obj["content"] = content

        if m.get("tool_calls"):
            msg_obj["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            msg_obj["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            msg_obj["name"] = m["name"]
        out.append(msg_obj)
    return out


def _messages_to_ollama_format(messages: list) -> list[dict]:
    """Convert messages (including role='tool' and assistant tool_calls) into Ollama /api/chat format."""
    ollama_msgs: list[dict] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")
        msg_obj: dict = {"role": role}
        if isinstance(content, list):
            texts: list[str] = []
            images: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        texts.append(item.get("text", ""))
                    elif item.get("type") == "image":
                        b64 = _image_to_base64(str(item.get("image") or ""))
                        if b64:
                            images.append(b64)
            msg_obj["content"] = "\n".join(texts)
            if images:
                msg_obj["images"] = images
        else:
            msg_obj["content"] = "" if content is None else str(content)

        if m.get("tool_calls"):
            ollama_calls: list[dict] = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        parsed_args = {"raw": raw_args}
                else:
                    parsed_args = raw_args or {}
                tc_item: dict = {
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": parsed_args,
                    }
                }
                if tc.get("id"):
                    tc_item["id"] = tc["id"]
                ollama_calls.append(tc_item)
            if ollama_calls:
                msg_obj["tool_calls"] = ollama_calls
        if m.get("tool_call_id"):
            msg_obj["tool_call_id"] = m["tool_call_id"]
        if m.get("name"):
            msg_obj["tool_name"] = m["name"]
        ollama_msgs.append(msg_obj)
    return ollama_msgs


def _chat_via_external_backend(
    backend: str,
    messages: list,
    *,
    max_new_tokens: int,
    sampling: dict,
    preserve_thinking: bool,
    strip_answer: bool,
    tools: list | None = None,
    tool_choice: str | dict | None = None,
) -> dict:
    """Dispatch Qwen4 chat to local Ollama or OpenAI-compatible server (vLLM/SGLang/llama.cpp)."""
    import httpx

    effort = sampling["reasoning_effort"]
    if backend == "ollama":
        url = f"{getattr(config, 'QWEN_OLLAMA_BASE_URL', 'http://127.0.0.1:11434').rstrip('/')}/api/chat"
        ollama_msgs = _messages_to_ollama_format(messages)

        # If tool_choice forces a specific function, append a clear hint for Ollama chatml
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            forced_name = (tool_choice.get("function") or {}).get("name")
            if forced_name:
                ollama_msgs.append({
                    "role": "system",
                    "content": f"You must call the function '{forced_name}' now.",
                })

        payload: dict = {
            "model": getattr(config, "QWEN_OLLAMA_MODEL", "qwen4:35b-a3b"),
            "messages": ollama_msgs,
            "stream": False,
            "think": effort != "off",
            "options": {
                "num_ctx": int(getattr(config, "OLLAMA_NUM_CTX", 65536)),
                "temperature": sampling["temperature"],
                "top_p": sampling["top_p"],
                "top_k": sampling["top_k"],
                "min_p": sampling["min_p"],
                "repeat_penalty": sampling["repetition_penalty"],
                "presence_penalty": sampling["presence_penalty"],
                "num_predict": int(max_new_tokens),
            },
        }
        if tools and tool_choice != "none":
            payload["tools"] = tools
        with httpx.Client(timeout=300.0) as client:
            resp = client.post(url, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"Ollama Qwen4 error ({resp.status_code}): {resp.text}")
            data = resp.json()
            msg = data.get("message", {})
            raw = msg.get("content") or ""
            tool_calls = _normalize_tool_calls_openai(msg.get("tool_calls"))
            if not tool_calls and "<tool_call>" in raw:
                raw, tool_calls = _parse_qwen_xml_tool_calls(raw)
            content_out: str | None = raw.strip() if strip_answer else raw
            if tool_calls and not content_out:
                content_out = None
            p_toks = int(data.get("prompt_eval_count") or 0)
            c_toks = int(data.get("eval_count") or 0)
            return {
                "content": content_out,
                "tool_calls": tool_calls,
                "finish_reason": "tool_calls" if tool_calls else "stop",
                "usage": {
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "total_tokens": p_toks + c_toks,
                },
            }

    # openai_compatible (vLLM / SGLang / llama-server / Qwen Cloud)
    base_url = getattr(config, "QWEN_OPENAI_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
    api_key = getattr(config, "QWEN_OPENAI_API_KEY", "EMPTY")
    payload = {
        "model": config.MODEL_NAME,
        "messages": _messages_to_openai_format(messages),
        "max_tokens": int(max_new_tokens),
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "presence_penalty": sampling["presence_penalty"],
        "extra_body": {
            "top_k": sampling["top_k"],
            "min_p": sampling["min_p"],
            "repetition_penalty": sampling["repetition_penalty"],
            "chat_template_kwargs": {
                "reasoning_effort": effort,
                "preserve_thinking": preserve_thinking,
            },
        },
    }
    if _messages_have_video(messages):
        payload["extra_body"]["mm_processor_kwargs"] = {
            "fps": int(getattr(config, "VIDEO_FPS", 2)),
            "do_sample_frames": bool(getattr(config, "VIDEO_DO_SAMPLE_FRAMES", True)),
        }
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    with httpx.Client(timeout=300.0) as client:
        resp = client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"OpenAI-compatible Qwen4 error ({resp.status_code}): {resp.text}")
        data = resp.json()
        choice = data["choices"][0]
        msg = choice["message"]
        tool_calls = _normalize_tool_calls_openai(msg.get("tool_calls"))
        raw = msg.get("content")
        if raw is not None:
            parsed = parse_response(raw, strip_answer=strip_answer)
            content_out = parsed["answer"]
        else:
            content_out = None
        if tool_calls and not content_out:
            content_out = None
        usage_raw = data.get("usage") or {}
        p_toks = int(usage_raw.get("prompt_tokens") or 0)
        c_toks = int(usage_raw.get("completion_tokens") or 0)
        return {
            "content": content_out,
            "tool_calls": tool_calls,
            "finish_reason": choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop"),
            "usage": {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": int(usage_raw.get("total_tokens") or (p_toks + c_toks)),
            },
        }


def chat_completion_result(
    messages: list,
    session_id: str,
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
    tools: list | None = None,
    tool_choice: str | dict | None = None,
    use_eqraa_pdf_path: bool = False,
    max_new_tokens: int | None = None,
    decode_skip_special_tokens: bool | None = None,
    strip_answer: bool | None = None,
    num_beams: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None,
    stream_stdout: bool | None = None,
) -> dict:
    """Run Qwen4 completion and return structured OpenAI-compatible content/tool_calls/usage."""
    sampling = resolve_qwen4_sampling_params(
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
    )
    eff_effort = sampling["reasoning_effort"]
    think = sampling["is_thinking"]
    eff_preserve = (
        bool(preserve_thinking)
        if preserve_thinking is not None
        else bool(getattr(config, "PRESERVE_THINKING", True))
    )
    mtoks = int(max_new_tokens) if max_new_tokens is not None else int(config.MAX_NEW_TOKENS)
    strip_ans = True if strip_answer is None else bool(strip_answer)

    backend = (getattr(config, "QWEN_BACKEND", "transformers") or "transformers").strip().lower()
    if backend in ("ollama", "openai_compatible"):
        monitor.mlog(
            "chat",
            f"session={session_id!r} backend={backend} effort={eff_effort} messages={_summarize_messages(messages)}",
        )
        return _chat_via_external_backend(
            backend,
            messages,
            max_new_tokens=mtoks,
            sampling=sampling,
            preserve_thinking=eff_preserve,
            strip_answer=strip_ans,
            tools=tools,
            tool_choice=tool_choice,
        )

    monitor.mlog(
        "chat",
        f"session={session_id!r} effort={eff_effort} messages={_summarize_messages(messages)}",
    )

    with monitor.mtime("chat", "ensure_loaded()"):
        model_loader.ensure_loaded()

    skip_spec = (
        bool(decode_skip_special_tokens)
        if decode_skip_special_tokens is not None
        else False
    )

    global _EQRAA_VL_INCOMPAT_MODEL_LOGGED
    use_vl_eff = bool(use_eqraa_pdf_path) and _model_supports_eqraa_qwen_vl_utils()
    if use_eqraa_pdf_path and not use_vl_eff:
        if not _EQRAA_VL_INCOMPAT_MODEL_LOGGED:
            monitor.mlog(
                "chat",
                "Eqraa qwen_vl_utils path skipped for this MODEL_NAME "
                f"({config.MODEL_NAME!r}): only Qwen2.5-VL-style IDs match Eqraa vision prep; "
                "Qwen4 uses native Qwen4VLProcessor multimodal chat.",
            )
            _EQRAA_VL_INCOMPAT_MODEL_LOGGED = True

    if use_vl_eff:
        try:
            import qwen_vl_utils  # noqa: F401
        except ImportError as e:
            monitor.mlog("chat", f"Eqraa PDF path skipped (qwen_vl_utils): {e!r}")
        else:
            try:
                return _chat_via_qwen_vl_utils(
                    messages,
                    session_id,
                    think=think,
                    max_new_tokens=mtoks,
                    num_beams=num_beams,
                    repetition_penalty=sampling["repetition_penalty"],
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    decode_skip_special_tokens=skip_spec,
                    strip_answer=strip_ans,
                )
            except Exception as e:
                monitor.mlog("chat", f"Eqraa PDF path failed ({e!r}); using standard chat path")

    model = model_loader.get_model()
    processor = model_loader.get_processor()

    proc_kw: dict = {}
    if _messages_have_video(messages):
        nf = getattr(config, "MULTIMODAL_VIDEO_NUM_FRAMES", None)
        if nf is not None:
            proc_kw["num_frames"] = int(nf)
            proc_kw["fps"] = None
            monitor.mlog(
                "chat",
                f"processor_kwargs num_frames={nf} fps=None",
            )
        else:
            proc_kw["fps"] = int(getattr(config, "VIDEO_FPS", 2))
            proc_kw["do_sample_frames"] = bool(getattr(config, "VIDEO_DO_SAMPLE_FRAMES", True))

    template_kw: dict = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "return_tensors": "pt",
        "reasoning_effort": eff_effort,
        "preserve_thinking": eff_preserve,
    }
    if tools:
        template_kw["tools"] = tools
    if proc_kw:
        template_kw["processor_kwargs"] = proc_kw

    with monitor.mtime("chat", "processor.apply_chat_template (tokenize + multimodal)"):
        try:
            inputs = processor.apply_chat_template(messages, **template_kw)
        except TypeError:
            # Fallback for processors/mocks using enable_thinking instead of reasoning_effort
            fallback_kw = {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_dict": True,
                "return_tensors": "pt",
                "enable_thinking": think,
            }
            if proc_kw:
                fallback_kw["processor_kwargs"] = proc_kw
            try:
                inputs = processor.apply_chat_template(messages, **fallback_kw)
            except TypeError:
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                )

    dev = next(model.parameters()).device
    if hasattr(inputs, "to"):
        inputs = inputs.to(dev)
    else:
        inputs = {k: v.to(dev) if hasattr(v, "to") else v for k, v in inputs.items()}

    if "input_ids" in inputs:
        monitor.mlog(
            "chat",
            f"input_ids shape={tuple(inputs['input_ids'].shape)} device={inputs['input_ids'].device}",
        )
        thr = getattr(config, "INPUT_IDS_WARN_THRESHOLD", None)
        if thr is not None and inputs["input_ids"].shape[1] > thr:
            monitor.mlog(
                "chat",
                f"WARNING: input length {inputs['input_ids'].shape[1]} > INPUT_IDS_WARN_THRESHOLD={thr}",
            )

    gen_kw: dict = {"max_new_tokens": mtoks}
    temp = sampling["temperature"]
    use_sample = getattr(config, "GEN_DO_SAMPLE", True) and temp is not None and temp > 0
    if use_sample:
        gen_kw["do_sample"] = True
        gen_kw["temperature"] = temp
        gen_kw["top_p"] = sampling["top_p"]
        gen_kw["top_k"] = sampling["top_k"]
        if sampling["min_p"] > 0:
            gen_kw["min_p"] = sampling["min_p"]
    else:
        gen_kw["do_sample"] = False

    if num_beams is not None:
        gen_kw["num_beams"] = int(num_beams)
    gen_kw["repetition_penalty"] = sampling["repetition_penalty"]
    if no_repeat_ngram_size is not None and int(no_repeat_ngram_size) > 0:
        gen_kw["no_repeat_ngram_size"] = int(no_repeat_ngram_size)

    tok = processor.tokenizer
    pad_id = getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None)
    if pad_id is not None:
        gen_kw["pad_token_id"] = pad_id

    use_stream = (
        bool(stream_stdout)
        if stream_stdout is not None
        else bool(getattr(config, "STREAM_GENERATION_STDOUT", False))
    )
    if use_stream:
        gen_kw["streamer"] = TextStreamer(
            tok, skip_prompt=True, skip_special_tokens=True
        )

    with monitor.mtime("chat", "model.generate"):
        with torch.inference_mode():
            generated_ids = model.generate(**inputs, **gen_kw)

    in_len = inputs["input_ids"].shape[1]
    trimmed = generated_ids[:, in_len:]
    raw = processor.batch_decode(
        trimmed,
        skip_special_tokens=skip_spec,
        clean_up_tokenization_spaces=False,
    )[0]
    parsed = parse_response(raw, strip_answer=strip_ans)
    if parsed["thinking"]:
        prev = parsed["thinking"][: config.THINKING_PREVIEW_MAX_CHARS]
        print(
            f"\n{config.THINKING_SEPARATOR_LINE}\n{config.THINKING_PREVIEW_LABEL}\n{prev}...\n"
            f"{config.THINKING_SEPARATOR_LINE}"
        )
    answer_text, tool_calls = _parse_qwen_xml_tool_calls(parsed["answer"])
    out_content: str | None = answer_text
    if tool_calls and not out_content:
        out_content = None
    out_len = int(trimmed.shape[1]) if hasattr(trimmed, "shape") else 0
    return {
        "content": out_content,
        "tool_calls": tool_calls,
        "finish_reason": "tool_calls" if tool_calls else "stop",
        "usage": {
            "prompt_tokens": int(in_len),
            "completion_tokens": out_len,
            "total_tokens": int(in_len) + out_len,
        },
    }


def chat(
    messages: list,
    session_id: str,
    *,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    preserve_thinking: bool | None = None,
    tools: list | None = None,
    tool_choice: str | dict | None = None,
    use_eqraa_pdf_path: bool = False,
    max_new_tokens: int | None = None,
    decode_skip_special_tokens: bool | None = None,
    strip_answer: bool | None = None,
    num_beams: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
    no_repeat_ngram_size: int | None = None,
    stream_stdout: bool | None = None,
) -> str:
    res = chat_completion_result(
        messages,
        session_id,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        tools=tools,
        tool_choice=tool_choice,
        use_eqraa_pdf_path=use_eqraa_pdf_path,
        max_new_tokens=max_new_tokens,
        decode_skip_special_tokens=decode_skip_special_tokens,
        strip_answer=strip_answer,
        num_beams=num_beams,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        stream_stdout=stream_stdout,
    )
    return res.get("content") or ""


def ocr_chat_kwargs(
    *,
    max_new_tokens: int | None = None,
    strip_answer: bool | None = None,
    use_eqraa_pdf_path: bool | None = None,
) -> dict:
    """Central OCR decode profile using Qwen4 non-thinking ('off') best practices."""
    mtoks = int(max_new_tokens) if max_new_tokens is not None else None
    return dict(
        enable_thinking=False,
        reasoning_effort="off",
        use_eqraa_pdf_path=(
            bool(use_eqraa_pdf_path)
            if use_eqraa_pdf_path is not None
            else bool(getattr(config, "PDF_USE_QWEN_VL_UTILS_PATH", False))
        ),
        max_new_tokens=mtoks,
        decode_skip_special_tokens=bool(
            getattr(config, "OCR_DECODE_SKIP_SPECIAL_TOKENS", True)
        ),
        strip_answer=(
            bool(strip_answer)
            if strip_answer is not None
            else bool(getattr(config, "OCR_STRIP_ANSWER", False))
        ),
        num_beams=int(getattr(config, "OCR_NUM_BEAMS", 1)),
        temperature=float(getattr(config, "OCR_TEMPERATURE", 0.7)),
        top_p=float(getattr(config, "OCR_TOP_P", 0.80)),
        top_k=int(getattr(config, "OCR_TOP_K", 20)),
        min_p=float(getattr(config, "OCR_MIN_P", 0.0)),
        presence_penalty=float(getattr(config, "OCR_PRESENCE_PENALTY", 1.5)),
        repetition_penalty=float(getattr(config, "OCR_REPETITION_PENALTY", 1.0)),
        no_repeat_ngram_size=int(getattr(config, "OCR_NO_REPEAT_NGRAM_SIZE", 0)) or None,
        stream_stdout=bool(getattr(config, "OCR_STREAM_STDOUT", False)),
    )


def chat_ocr(
    messages: list,
    session_id: str,
    *,
    max_new_tokens: int | None = None,
    strip_answer: bool | None = None,
    use_eqraa_pdf_path: bool | None = None,
) -> str:
    """
    OCR-specialized chat with retry-on-OOM token backoff and optional cleanup.
    """
    base = int(max_new_tokens) if max_new_tokens is not None else int(config.MAX_NEW_TOKENS)
    factors = tuple(getattr(config, "OCR_MAX_NEW_TOKENS_RETRY_FACTORS", (1.0, 0.75, 0.5)))
    budgets: list[int] = []
    for f in factors:
        try:
            cand = max(64, int(base * float(f)))
        except (TypeError, ValueError):
            continue
        if cand not in budgets:
            budgets.append(cand)
    if not budgets:
        budgets = [base]

    last_err = None
    for i, budget in enumerate(budgets):
        try:
            out = chat(
                messages,
                session_id if i == 0 else f"{session_id}_retry{i}",
                **ocr_chat_kwargs(
                    max_new_tokens=budget,
                    strip_answer=strip_answer,
                    use_eqraa_pdf_path=use_eqraa_pdf_path,
                ),
            )
            if bool(getattr(config, "OCR_ENABLE_POSTPROCESS", True)):
                out, _sanitize_meta = sanitize_ocr_text(out)
            return out
        except RuntimeError as e:
            msg = str(e).lower()
            is_oom = "out of memory" in msg or "cuda error: out of memory" in msg
            if not is_oom or i == len(budgets) - 1:
                last_err = e
                break
            monitor.mlog(
                "chat",
                f"OCR OOM retry {i + 1}/{len(budgets)} session={session_id!r} "
                f"next_max_new_tokens={budgets[i + 1]}",
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            last_err = e
    if last_err is not None:
        raise last_err
    raise RuntimeError("OCR chat failed without a captured exception.")