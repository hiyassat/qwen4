"""Unit tests verifying Qwen4-35B-A3B migration and Hugging Face best practices."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

import config
import generation
import model_loader


def test_qwen4_config_defaults():
    assert "Qwen4-35B-A3B" in config.MODEL_NAME
    assert config.NATIVE_CONTEXT_LENGTH == 1048576
    assert config.REASONING_MAX_TOKENS_CAP == 262144
    assert config.FINAL_RESPONSE_MAX_TOKENS_CAP == 131072
    assert config.REASONING_EFFORT in ("xhigh", "high", "low", "off")
    assert config.PRESERVE_THINKING is True

    # Thinking mode sampling defaults
    assert config.GEN_TEMPERATURE == 1.0
    assert config.GEN_TOP_P == 0.95
    assert config.GEN_TOP_K == 20
    assert config.GEN_MIN_P == 0.0
    assert config.GEN_PRESENCE_PENALTY == 0.0
    assert config.GEN_REPETITION_PENALTY == 1.0

    # Non-thinking mode sampling defaults
    assert config.NON_THINKING_TEMPERATURE == 0.7
    assert config.NON_THINKING_TOP_P == 0.80
    assert config.NON_THINKING_TOP_K == 20
    assert config.NON_THINKING_MIN_P == 0.0
    assert config.NON_THINKING_PRESENCE_PENALTY == 1.5
    assert config.NON_THINKING_REPETITION_PENALTY == 1.0

    # Qwen4 vision 32x32 patch factor (16x16 patches + 2x2 merge)
    assert config.PROCESSOR_MIN_PIXELS % (32 * 32) == 0
    assert config.PROCESSOR_MAX_PIXELS % (32 * 32) == 0


def test_model_loader_uses_automodel_for_multimodal_lm():
    from transformers import AutoModelForMultimodalLM

    assert model_loader._AutoMultimodalModel is AutoModelForMultimodalLM


def test_resolve_reasoning_effort():
    assert generation.resolve_reasoning_effort("xhigh", None) == "xhigh"
    assert generation.resolve_reasoning_effort("LOW", None) == "low"
    assert generation.resolve_reasoning_effort(None, False) == "off"
    assert generation.resolve_reasoning_effort(None, True) == "high"
    with pytest.raises(ValueError):
        generation.resolve_reasoning_effort("invalid_level", None)


def test_qwen4_sampling_presets():
    thinking = generation.resolve_qwen4_sampling_params(reasoning_effort="high")
    assert thinking["is_thinking"] is True
    assert thinking["temperature"] == 1.0
    assert thinking["top_p"] == 0.95
    assert thinking["top_k"] == 20
    assert thinking["min_p"] == 0.0
    assert thinking["presence_penalty"] == 0.0
    assert thinking["repetition_penalty"] == 1.0

    non_thinking = generation.resolve_qwen4_sampling_params(reasoning_effort="off")
    assert non_thinking["is_thinking"] is False
    assert non_thinking["temperature"] == 0.7
    assert non_thinking["top_p"] == 0.80
    assert non_thinking["top_k"] == 20
    assert non_thinking["min_p"] == 0.0
    assert non_thinking["presence_penalty"] == 1.5
    assert non_thinking["repetition_penalty"] == 1.0


def test_ocr_chat_kwargs_use_non_thinking_mode():
    kw = generation.ocr_chat_kwargs(max_new_tokens=768)
    assert kw["reasoning_effort"] == "off"
    assert kw["enable_thinking"] is False
    assert kw["temperature"] == 0.7
    assert kw["top_p"] == 0.80
    assert kw["top_k"] == 20
    assert kw["presence_penalty"] == 1.5
    assert kw["max_new_tokens"] == 768


def test_chat_passes_qwen4_template_and_generate_kwargs(monkeypatch):
    monkeypatch.setattr(config, "QWEN_BACKEND", "transformers")
    monkeypatch.setattr(config, "STREAM_GENERATION_STDOUT", False)

    fake_model = MagicMock()
    param = torch.nn.Parameter(torch.zeros(1))
    fake_model.parameters.return_value = iter([param])
    fake_model.generate.return_value = torch.tensor([[1, 2, 3, 10, 11]])

    fake_proc = MagicMock()
    fake_proc.apply_chat_template.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
    fake_proc.batch_decode.return_value = ["<think>reason</think>Final answer"]
    fake_proc.tokenizer.pad_token_id = 0

    with (
        patch("model_loader.ensure_loaded"),
        patch("model_loader.get_model", return_value=fake_model),
        patch("model_loader.get_processor", return_value=fake_proc),
    ):
        ans = generation.chat(
            [{"role": "user", "content": "Hi"}],
            "test_sess",
            reasoning_effort="low",
            preserve_thinking=True,
        )

    assert ans == "Final answer"
    tpl_kwargs = fake_proc.apply_chat_template.call_args.kwargs
    assert tpl_kwargs["reasoning_effort"] == "low"
    assert tpl_kwargs["preserve_thinking"] is True

    gen_kwargs = fake_model.generate.call_args.kwargs
    assert gen_kwargs["do_sample"] is True
    assert gen_kwargs["temperature"] == 1.0
    assert gen_kwargs["top_p"] == 0.95
    assert gen_kwargs["top_k"] == 20
    assert "presence_penalty" not in gen_kwargs
