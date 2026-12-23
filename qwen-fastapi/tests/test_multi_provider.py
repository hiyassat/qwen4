"""Comprehensive test suite for multi-provider multimodal FastAPI server.
Covers all 9 modes, unified endpoints (/all, /multimodal, /process),
credentials resolution, error conditions, file limits, and Swagger UI empty inputs.
"""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.llm_provider import (
    normalize_provider,
    resolve_credentials,
)


@pytest.fixture
def client():
    return TestClient(app)


# ==============================================================================
# 1. Provider Normalization & Credential Resolution Tests
# ==============================================================================

def test_normalize_provider():
    assert normalize_provider("gemini") == "gemini"
    assert normalize_provider("Claude") == "claude"
    assert normalize_provider("ANTHROPIC") == "claude"
    assert normalize_provider("openai") == "openai"
    assert normalize_provider("qwen") == "qwen"
    assert normalize_provider("qwen4") == "qwen"
    assert normalize_provider("Qwen-4") == "qwen"
    assert normalize_provider("LOCAL") == "qwen"
    assert normalize_provider("") == ""


def test_resolve_credentials_explicit():
    prov, key, model = resolve_credentials(provider="gemini", api_key="test-key-123", model="gemini-2.5-flash")
    assert prov == "gemini"
    assert key == "test-key-123"
    assert model == "gemini-2.5-flash"


def test_resolve_credentials_headers():
    prov, key, model = resolve_credentials(
        header_provider="claude",
        header_claude_key="claude-secret-key",
    )
    assert prov == "claude"
    assert key == "claude-secret-key"
    assert "claude" in model


def test_resolve_credentials_auto_detect_gemini_key():
    # Key prefix AIza should automatically select gemini
    prov, key, _ = resolve_credentials(api_key="AIzaSyDummyKey123")
    assert prov == "gemini"
    assert key == "AIzaSyDummyKey123"


def test_resolve_credentials_auto_detect_claude_key():
    # Key prefix sk-ant- should automatically select claude
    prov, key, _ = resolve_credentials(api_key="sk-ant-api03-dummy-key")
    assert prov == "claude"
    assert key == "sk-ant-api03-dummy-key"


def test_resolve_credentials_auto_detect_openai_key():
    # Key prefix sk- (non-ant) should automatically select openai
    prov, key, _ = resolve_credentials(api_key="sk-proj-dummy-openai-key")
    assert prov == "openai"
    assert key == "sk-proj-dummy-openai-key"


def test_resolve_credentials_missing_error():
    with pytest.raises(ValueError) as exc:
        resolve_credentials(provider="claude", api_key="")
    assert "Claude / Anthropic API key is required" in str(exc.value)


# ==============================================================================
# 2. System Status & Discovery Endpoints
# ==============================================================================

def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "modes" in data
    assert "providers" in data
    assert data["docs"] == "/docs"


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "providers_configured" in data


def test_providers_endpoint(client):
    response = client.get("/providers")
    assert response.status_code == 200
    providers = response.json()
    names = [p["name"] for p in providers]
    assert "gemini" in names
    assert "claude" in names
    assert "openai" in names
    assert "qwen" in names


def test_modes_catalog(client):
    response = client.get("/modes")
    assert response.status_code == 200
    modes = response.json()
    assert len(modes) == 10
    assert any(m["mode"] == "all" for m in modes)
    assert any(m["mode"] == "1" for m in modes)
    assert any(m["mode"] == "9" for m in modes)


def test_modes_status(client):
    response = client.get("/modes/status")
    assert response.status_code == 200
    data = response.json()
    assert "providers" in data
    assert "gemini" in data["providers"]
    assert "claude" in data["providers"]


@patch("app.services.llm_provider._call_gemini_api", return_value="CONNECTED")
def test_provider_test_success(mock_gemini, client):
    payload = {"provider": "gemini", "api_key": "AIzaSyTest123"}
    response = client.post("/providers/test", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["reply"] == "CONNECTED"


def test_provider_test_missing_key_failure(client):
    payload = {"provider": "gemini", "api_key": ""}
    response = client.post("/providers/test", json=payload)
    assert response.status_code == 400


# ==============================================================================
# 3. JSON Chat Endpoint (/chat)
# ==============================================================================

@patch("app.services.llm_provider._call_gemini_api", return_value="Hello from Gemini mock!")
def test_chat_json_gemini(mock_gemini, client):
    payload = {
        "message": "Hello!",
        "provider": "gemini",
        "api_key": "dummy-gemini-key",
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Hello from Gemini mock!"
    assert data["meta"]["provider"] == "gemini"


@patch("app.services.llm_provider._call_openai_api", return_value="Hello from OpenAI mock!")
def test_chat_json_openai(mock_openai, client):
    payload = {
        "message": "Hello OpenAI!",
        "provider": "openai",
        "api_key": "dummy-openai-key",
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Hello from OpenAI mock!"
    assert data["meta"]["provider"] == "openai"


def test_chat_json_empty_message(client):
    payload = {"message": "   ", "provider": "gemini", "api_key": "dummy"}
    response = client.post("/chat", json=payload)
    assert response.status_code == 400
    assert "cannot be empty" in response.json()["detail"]


# ==============================================================================
# 4. Mode 1: Text Chat
# ==============================================================================

@patch("app.services.llm_provider._call_claude_api", return_value="Hello from Claude mock!")
def test_mode_1_text_claude(mock_claude, client):
    data = {
        "message": "Test message",
        "provider": "claude",
        "api_key": "dummy-claude-key",
    }
    response = client.post("/modes/1/text", data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["answer"] == "Hello from Claude mock!"
    assert res["meta"]["provider"] == "claude"


def test_mode_1_text_empty_message(client):
    response = client.post("/modes/1/text", data={"message": "   ", "provider": "gemini", "api_key": "k"})
    assert response.status_code == 400
    assert "cannot be empty" in response.json()["detail"]


# ==============================================================================
# 5. Mode 2 & 3: Audio (Microphone / File)
# ==============================================================================

def test_mode_2_microphone_missing_file(client):
    response = client.post("/modes/2/microphone", data={"audio": ""})
    assert response.status_code == 400
    assert "Audio file is required" in response.json()["detail"]


@patch("app.services.llm_provider._call_gemini_api", return_value="Audio transcription result")
def test_mode_2_microphone_gemini(mock_gemini, client):
    files = {"audio": ("mic.wav", io.BytesIO(b"fake-wav-bytes"), "audio/wav")}
    data = {"provider": "gemini", "api_key": "dummy-key"}
    response = client.post("/modes/2/microphone", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "2"
    assert res["answer"] == "Audio transcription result"


def test_mode_3_audio_missing_file(client):
    response = client.post("/modes/3/audio", data={"audio": ""})
    assert response.status_code == 400
    assert "Audio file is required" in response.json()["detail"]


@patch("app.services.llm_provider._call_openai_api", return_value="OpenAI audio analysis")
@patch("app.services.llm_provider._transcribe_audio_openai", return_value="Spoken words here")
def test_mode_3_audio_openai(mock_transcribe, mock_openai, client):
    files = {"audio": ("recording.mp3", io.BytesIO(b"fake-mp3-bytes"), "audio/mp3")}
    data = {"provider": "openai", "api_key": "dummy-openai-key"}
    response = client.post("/modes/3/audio", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "3"
    assert res["answer"] == "OpenAI audio analysis"


# ==============================================================================
# 6. Mode 4: Image Analysis / OCR
# ==============================================================================

def test_mode_4_image_missing_file(client):
    response = client.post("/modes/4/image", data={"image": ""})
    assert response.status_code == 400
    assert "Image file is required" in response.json()["detail"]


@patch("app.services.llm_provider._call_gemini_api", return_value="OCR mock text output")
def test_mode_4_image_gemini(mock_gemini, client):
    files = {"image": ("test.jpg", io.BytesIO(b"fake-jpeg-bytes"), "image/jpeg")}
    data = {"provider": "gemini", "api_key": "dummy-gemini-key"}
    response = client.post("/modes/4/image", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["answer"] == "OCR mock text output"
    assert res["meta"]["provider"] == "gemini"


@patch("app.services.llm_provider._call_claude_api", return_value="Claude vision OCR output")
def test_mode_4_image_claude(mock_claude, client):
    files = {"image": ("chart.png", io.BytesIO(b"fake-png-bytes"), "image/png")}
    data = {"provider": "claude", "api_key": "dummy-claude-key"}
    response = client.post("/modes/4/image", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["answer"] == "Claude vision OCR output"


# ==============================================================================
# 7. Mode 5: Combined Multimodal (Audio + Image + Transcript + Text)
# ==============================================================================

def test_mode_5_combined_missing_all_inputs(client):
    response = client.post("/modes/5/combined", data={"user_text": "", "audio": "", "image": ""})
    assert response.status_code == 400
    assert "Provide at least one input" in response.json()["detail"]


@patch("app.services.llm_provider._call_gemini_api", return_value="Combined multimodal answer")
def test_mode_5_combined_gemini(mock_gemini, client):
    files = {
        "audio": ("voice.wav", io.BytesIO(b"fake-wav"), "audio/wav"),
        "image": ("screen.png", io.BytesIO(b"fake-png"), "image/png"),
    }
    data = {
        "user_text": "Analyze both inputs together",
        "provider": "gemini",
        "api_key": "dummy-key",
    }
    response = client.post("/modes/5/combined", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "5"
    assert res["answer"] == "Combined multimodal answer"


@patch("app.services.llm_provider._call_claude_api", return_value="Claude combined transcript answer")
def test_mode_5_combined_transcript_file(mock_claude, client):
    files = {
        "transcript_file": ("notes.txt", io.BytesIO(b"Meeting transcript notes"), "text/plain"),
    }
    data = {
        "user_text": "Summarize key points",
        "provider": "claude",
        "api_key": "dummy-key",
    }
    response = client.post("/modes/5/combined", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["answer"] == "Claude combined transcript answer"


# ==============================================================================
# 8. Mode 6: PDF OCR
# ==============================================================================

def test_mode_6_pdf_missing_file(client):
    response = client.post("/modes/6/pdf", data={"pdf": ""})
    assert response.status_code == 400
    assert "PDF file is required" in response.json()["detail"]


@patch("app.services.llm_provider._call_claude_api", return_value="PDF mock extracted text")
def test_mode_6_pdf_claude_native(mock_claude, client):
    files = {"pdf": ("doc.pdf", io.BytesIO(b"%PDF-1.4 fake pdf"), "application/pdf")}
    data = {"provider": "claude", "api_key": "dummy-claude-key", "user_text": "Extract all"}
    response = client.post("/modes/6/pdf", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["answer"] == "PDF mock extracted text"
    assert res["meta"]["provider"] == "claude"


@patch("app.services.llm_provider._call_gemini_api", return_value="Gemini PDF text")
def test_mode_6_pdf_gemini_direct(mock_gemini, client):
    files = {"pdf": ("report.pdf", io.BytesIO(b"%PDF-1.4 report content"), "application/pdf")}
    data = {"provider": "gemini", "api_key": "dummy-gemini-key"}
    response = client.post("/modes/6/pdf", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["answer"] == "Gemini PDF text"


# ==============================================================================
# 9. Mode 7: Video Analysis
# ==============================================================================

def test_mode_7_video_missing_file(client):
    response = client.post("/modes/7/video", data={"video": ""})
    assert response.status_code == 400
    assert "Video file is required" in response.json()["detail"]


@patch("app.services.llm_provider._call_gemini_api", return_value="Video action description")
def test_mode_7_video_gemini(mock_gemini, client):
    files = {"video": ("clip.mp4", io.BytesIO(b"fake-mp4-data"), "video/mp4")}
    data = {"provider": "gemini", "api_key": "dummy-key", "user_text": "What happens?"}
    response = client.post("/modes/7/video", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "7"
    assert res["answer"] == "Video action description"


@patch("app.services.llm_provider.extract_video_frames_base64", return_value=["frame1b64", "frame2b64"])
@patch("app.services.llm_provider._call_claude_api", return_value="Claude video description")
def test_mode_7_video_claude_frames(mock_claude, mock_frames, client):
    files = {"video": ("scene.mp4", io.BytesIO(b"fake-mp4-data"), "video/mp4")}
    data = {"provider": "claude", "api_key": "dummy-key"}
    response = client.post("/modes/7/video", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["answer"] == "Claude video description"


# ==============================================================================
# 10. Mode 8: Government Policy Check
# ==============================================================================

def test_mode_8_government_check_missing_files(client):
    response = client.post("/modes/8/government-check", data={"document": "", "public_policies": "", "private_policies": ""})
    assert response.status_code == 400


@patch("app.services.llm_provider._call_gemini_api")
def test_mode_8_government_check_success(mock_gemini, client):
    # Mock valid JSON verification output
    mock_gemini.return_value = json.dumps({
        "overall_pass": True,
        "summary": "Document fully complies with all public and private policies.",
        "findings": [
            {
                "pass": True,
                "topic": "Confidentiality",
                "source": "public_policy",
                "document_where": "Section 1",
                "policy_where": "Rule 4.1",
                "reason": "Standard disclosure notice found.",
            }
        ]
    })
    files = [
        ("document", ("doc.txt", io.BytesIO(b"Document to verify text"), "text/plain")),
        ("public_policies", ("pub1.txt", io.BytesIO(b"Public policy text"), "text/plain")),
        ("private_policies", ("priv1.txt", io.BytesIO(b"Private policy text"), "text/plain")),
    ]
    data = {"provider": "gemini", "api_key": "dummy-key"}
    response = client.post("/modes/8/government-check", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "8"
    assert res["result"]["overall_pass"] is True
    assert "findings" in res["result"]


@patch("app.services.llm_provider._call_gemini_api")
def test_mode_8_government_check_non_json_fallback(mock_gemini, client):
    # If LLM returns free-form text instead of JSON, server should not crash
    mock_gemini.return_value = "The document looks good and meets all criteria."
    files = [
        ("document", ("doc.txt", io.BytesIO(b"Doc content"), "text/plain")),
        ("public_policies", ("pub.txt", io.BytesIO(b"Pub content"), "text/plain")),
        ("private_policies", ("priv.txt", io.BytesIO(b"Priv content"), "text/plain")),
    ]
    data = {"provider": "gemini", "api_key": "dummy-key"}
    response = client.post("/modes/8/government-check", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "8"
    assert res["result"]["overall_pass"] is False
    assert "parse_error" in res["result"]


# ==============================================================================
# 11. Mode 9: Custom Image / PDF + Dynamic Prompt
# ==============================================================================

def test_mode_9_custom_missing_file(client):
    response = client.post("/modes/9/custom", data={"file": "", "user_prompt": "Analyze"})
    assert response.status_code == 400
    assert "Image or PDF file is required" in response.json()["detail"]


def test_mode_9_custom_missing_prompt(client):
    files = {"file": ("img.png", io.BytesIO(b"fake-bytes"), "image/png")}
    response = client.post("/modes/9/custom", files=files, data={"user_prompt": ""})
    assert response.status_code == 400
    assert "user_prompt or prompt_file is required" in response.json()["detail"]


@patch("app.services.llm_provider._call_gemini_api", return_value="Custom prompt mock output")
def test_mode_9_custom_gemini(mock_gemini, client):
    files = {"file": ("sample.png", io.BytesIO(b"fake-image-bytes"), "image/png")}
    data = {"provider": "gemini", "api_key": "dummy-gemini-key", "user_prompt": "Analyze this"}
    response = client.post("/modes/9/custom", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["answer"] == "Custom prompt mock output"
    assert res["meta"]["provider"] == "gemini"


@patch("app.services.llm_provider._call_claude_api", return_value="Prompt file analyzed")
def test_mode_9_custom_prompt_file(mock_claude, client):
    files = {
        "file": ("doc.pdf", io.BytesIO(b"%PDF-1.4 test"), "application/pdf"),
        "prompt_file": ("instruction.txt", io.BytesIO(b"Extract all tables into CSV"), "text/plain"),
    }
    data = {"provider": "claude", "api_key": "dummy-claude-key"}
    response = client.post("/modes/9/custom", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["answer"] == "Prompt file analyzed"


# ==============================================================================
# 12. Unified All-in-One Endpoint (/all, /multimodal, /process)
# ==============================================================================

@patch("app.services.llm_provider._call_gemini_api", return_value="Unified text response")
def test_unified_endpoint_text(mock_gemini, client):
    data = {
        "message": "Explain quantum computing",
        "provider": "gemini",
        "api_key": "dummy-gemini-key",
    }
    response = client.post("/all", data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "1"
    assert res["answer"] == "Unified text response"
    assert res["meta"]["unified_route"] == "/all"


@patch("app.services.llm_provider._call_claude_api", return_value="Unified image OCR response")
def test_unified_endpoint_image(mock_claude, client):
    files = {"file": ("chart.png", io.BytesIO(b"fake-png-bytes"), "image/png")}
    data = {
        "provider": "claude",
        "api_key": "dummy-claude-key",
    }
    response = client.post("/all", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "4"
    assert res["answer"] == "Unified image OCR response"


@patch("app.services.llm_provider._call_gemini_api", return_value="Unified PDF custom prompt response")
def test_unified_endpoint_pdf_with_prompt(mock_gemini, client):
    files = {"file": ("report.pdf", io.BytesIO(b"%PDF-1.4 test"), "application/pdf")}
    data = {
        "message": "Summarize this report in 3 points",
        "provider": "gemini",
        "api_key": "dummy-gemini-key",
    }
    response = client.post("/all", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "9"
    assert res["answer"] == "Unified PDF custom prompt response"


@patch("app.services.llm_provider._call_gemini_api", return_value="Unified audio transcription")
def test_unified_endpoint_audio(mock_gemini, client):
    files = {"file": ("voice.wav", io.BytesIO(b"fake-wav"), "audio/wav")}
    data = {"provider": "gemini", "api_key": "dummy-key"}
    response = client.post("/all", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "3"


@patch("app.services.llm_provider._call_gemini_api", return_value="Unified video response")
def test_unified_endpoint_video(mock_gemini, client):
    files = {"file": ("clip.mp4", io.BytesIO(b"fake-mp4"), "video/mp4")}
    data = {"provider": "gemini", "api_key": "dummy-key"}
    response = client.post("/all", files=files, data=data)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "7"


def test_unified_endpoint_empty_inputs_raises_400(client):
    response = client.post("/all", data={"message": "", "file": ""})
    assert response.status_code == 400
    assert "Could not determine modality" in response.json()["detail"]


@patch("app.services.llm_provider._call_gemini_api", return_value="Swagger image OCR success")
def test_swagger_empty_file_inputs(mock_gemini, client):
    """
    Exact simulation of Swagger UI multipart submission when user selects
    only the 'image' field and leaves all other file/text fields untouched.
    Swagger transmits all unselected form/file fields as empty strings: -F 'file=' etc.
    This must NEVER return 422 Unprocessable Entity.
    """
    form_data = {
        "mode": "auto",
        "session_id": "",
        "public_policies": "",
        "message": "",
        "page_by_page": "",
        "model": "",
        "private_policies": "",
        "provider": "gemini",
        "pdf": "",
        "system_prompt": "",
        "audio": "",
        "files": "",
        "api_key": "dummy-key",
        "video": "",
        "document": "",
        "file": "",
    }
    files = {
        "image": ("Screenshot.png", io.BytesIO(b"fake-image-bytes"), "image/png"),
    }
    response = client.post("/all", data=form_data, files=files)
    assert response.status_code == 200
    res = response.json()
    assert res["mode"] == "4"
    assert res["answer"] == "Swagger image OCR success"


@patch("app.services.llm_provider._call_gemini_api", return_value="Multimodal alias success")
def test_multimodal_alias_endpoint(mock_gemini, client):
    data = {"message": "Test via /multimodal", "provider": "gemini", "api_key": "k"}
    response = client.post("/multimodal", data=data)
    assert response.status_code == 200
    assert response.json()["answer"] == "Multimodal alias success"


@patch("app.services.llm_provider._call_gemini_api", return_value="Process alias success")
def test_process_alias_endpoint(mock_gemini, client):
    data = {"message": "Test via /process", "provider": "gemini", "api_key": "k"}
    response = client.post("/process", data=data)
    assert response.status_code == 200
    assert response.json()["answer"] == "Process alias success"


# ==============================================================================
# 13. File Size Limit & Multi-Port Parsing
# ==============================================================================

def test_file_size_limit_exceeded(client):
    with patch("app.config.settings.max_upload_bytes", 10):
        files = {"image": ("huge.jpg", io.BytesIO(b"01234567890123456789"), "image/jpeg")}
        response = client.post("/modes/4/image", files=files, data={"provider": "gemini", "api_key": "k"})
        assert response.status_code == 413
        assert "exceeds max size" in response.json()["detail"]


def test_multi_port_parsing():
    from multi_port import parse_ports
    assert parse_ports("2010,8000,8080") == [2010, 8000, 8080]
    assert parse_ports(["2010", "8000"]) == [2010, 8000]
    assert parse_ports("3000") == [3000]
    assert parse_ports(9000) == [9000]


# ==============================================================================
# 14. Conversational History, Custom System Prompt & OpenAI Compatibility
# ==============================================================================

@patch("app.services.llm_provider._call_gemini_api", return_value="Turn response from Gemini")
def test_conversation_multi_turn_history_persistence(mock_gemini, client):
    import time
    from app.services.session_store import delete_session
    session_id = f"test-session-history-{int(time.time() * 1000)}"
    delete_session(session_id)

    # Turn 1: Introduce user
    payload1 = {
        "message": "Hello, my name is Alex.",
        "session_id": session_id,
        "system_prompt": "You are a helpful and polite assistant.",
        "provider": "gemini",
        "api_key": "AIzaSyTest123",
    }
    resp1 = client.post("/chat", json=payload1)
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["answer"] == "Turn response from Gemini"
    assert len(data1["history"]) == 2  # 1 user + 1 assistant
    assert data1["history"][0]["role"] == "user"
    assert data1["history"][0]["content"] == "Hello, my name is Alex."
    assert data1["history"][1]["role"] == "assistant"

    # Turn 2: Follow-up question in the same session
    payload2 = {
        "message": "What is my name?",
        "session_id": session_id,
        "provider": "gemini",
        "api_key": "AIzaSyTest123",
    }
    resp2 = client.post("/chat", json=payload2)
    assert resp2.status_code == 200
    data2 = resp2.json()
    # History now includes 4 messages (2 user, 2 assistant)
    assert len(data2["history"]) == 4
    assert data2["history"][2]["role"] == "user"
    assert data2["history"][2]["content"] == "What is my name?"

    # Verify session retrieval endpoint (requires /v1 Bearer auth)
    from app.config import settings
    v1_key = settings.get_effective_v1_key() or "test-key"
    sess_resp = client.get(f"/v1/chat/sessions/{session_id}", headers={"Authorization": f"Bearer {v1_key}"})
    assert sess_resp.status_code == 200
    sess_data = sess_resp.json()
    assert sess_data["session_id"] == session_id
    assert sess_data["system_prompt"] == "You are a helpful and polite assistant."
    assert len(sess_data["messages"]) == 4


@patch("app.services.llm_provider._call_claude_api", return_value="Claude custom prompt response")
def test_conversation_with_custom_system_prompt_and_messages_list(mock_claude, client):
    payload = {
        "system_prompt": "You are a senior Python software architect.",
        "messages": [
            {"role": "user", "content": "How should I structure a FastAPI app?"},
            {"role": "assistant", "content": "Use routers, services, and dependency injection."},
            {"role": "user", "content": "Can you give me an example config module?"},
        ],
        "provider": "claude",
        "api_key": "sk-ant-api03-test-key",
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Claude custom prompt response"
    assert data["provider"] == "claude"
    assert data["meta"]["has_system_prompt"] is True


def test_v1_models_discovery(client):
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    ids = [m["id"] for m in data["data"]]
    assert "gemini-2.5-flash" in ids
    assert "claude-3-5-sonnet-20241022" in ids
    assert "gpt-4o" in ids
    assert "Qwen4-35B-A3B" in ids
    assert "Qwen/Qwen4-35B-A3B" in ids


@patch("app.services.llm_provider._call_gemini_api", return_value="OpenAI-compatible Gemini answer")
def test_v1_chat_completions_gemini(mock_gemini, client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "v1_api_key", "")
    monkeypatch.setattr(settings, "qwen_api_key", "")
    payload = {
        "model": "gemini-2.5-flash",
        "messages": [
            {"role": "system", "content": "You are a science communicator."},
            {"role": "user", "content": "Explain relativity briefly."},
        ],
        "temperature": 0.5,
    }
    headers = {"Authorization": "Bearer AIzaSyTestKey123"}
    response = client.post("/v1/chat/completions", json=payload, headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"
    assert len(data["choices"]) == 1
    assert data["choices"][0]["message"]["content"] == "OpenAI-compatible Gemini answer"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert "usage" in data


@patch("app.services.llm_provider._call_openai_api", return_value="OpenAI completions response")
def test_v1_chat_completions_openai(mock_openai, client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "v1_api_key", "")
    monkeypatch.setattr(settings, "qwen_api_key", "")
    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "Hello GPT-4o!"},
        ],
    }
    headers = {"Authorization": "Bearer sk-proj-dummy-key"}
    response = client.post("/v1/chat/completions", json=payload, headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data["choices"][0]["message"]["content"] == "OpenAI completions response"


def test_session_management_endpoints(client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "v1_api_key", "test-secret-v1-key")
    headers = {"Authorization": "Bearer test-secret-v1-key"}
    sid = "mgmt-session-test"

    # Without auth -> 401
    assert client.get("/v1/chat/sessions").status_code == 401

    # Seed session with system prompt
    update_resp = client.put(
        f"/v1/chat/sessions/{sid}/system-prompt",
        json={"system_prompt": "You are an accountant."},
        headers=headers,
    )
    assert update_resp.status_code == 200
    assert update_resp.json()["system_prompt"] == "You are an accountant."

    # List sessions
    list_resp = client.get("/v1/chat/sessions", headers=headers)
    assert list_resp.status_code == 200
    session_ids = [s["session_id"] for s in list_resp.json()]
    assert sid in session_ids

    # Delete session
    del_resp = client.delete(f"/v1/chat/sessions/{sid}", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "ok"


def test_v1_auth_requires_bearer_key(client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "v1_api_key", "secret-nqa-key")

    # Missing header -> 401
    r1 = client.post("/v1/chat/completions", json={"model": "qwen4", "messages": [{"role": "user", "content": "hi"}]})
    assert r1.status_code == 401

    # Wrong key -> 401
    r2 = client.post(
        "/v1/chat/completions",
        json={"model": "qwen4", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert r2.status_code == 401

    # GET /v1/models remains open -> 200
    assert client.get("/v1/models").status_code == 200


@patch("generation.chat_completion_result")
def test_v1_chat_completions_tool_calling_roundtrip(mock_chat_res, client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "v1_api_key", "secret-nqa-key")

    mock_chat_res.return_value = {
        "content": None,
        "tool_calls": [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {"name": "qa_open", "arguments": '{"path": "/login"}'},
            }
        ],
        "finish_reason": "tool_calls",
        "usage": {"prompt_tokens": 1200, "completion_tokens": 40, "total_tokens": 1240},
    }

    payload = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": "You are NQa."},
            {"role": "user", "content": "Open /login"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "qa_open", "arguments": '{"path": "/home"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "page opened /home"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "qa_open",
                    "description": "Open path",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "qa_open"}},
    }
    resp = client.post(
        "/v1/chat/completions",
        json=payload,
        headers={"Authorization": "Bearer secret-nqa-key"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["finish_reason"] == "tool_calls"
    msg = data["choices"][0]["message"]
    assert msg["role"] == "assistant"
    assert msg["content"] is None
    assert msg["tool_calls"][0]["id"] == "call_abc123"
    assert msg["tool_calls"][0]["function"]["name"] == "qa_open"
    assert isinstance(msg["tool_calls"][0]["function"]["arguments"], str)
    assert data["usage"]["prompt_tokens"] == 1200
    assert data["usage"]["completion_tokens"] == 40

    # Verify tools, tool_choice, tool_calls, and role='tool' were forwarded intact
    fwd_msgs = mock_chat_res.call_args.args[0]
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_1" for m in fwd_msgs)
    assert any(m.get("role") == "assistant" and m.get("content") is None and m.get("tool_calls") for m in fwd_msgs)
    assert mock_chat_res.call_args.kwargs["tools"] == payload["tools"]
    assert mock_chat_res.call_args.kwargs["tool_choice"] == payload["tool_choice"]


@patch("app.services.llm_provider.chat_conversation", return_value=("Qwen4 reply", {"provider": "qwen", "model": "Qwen4-35B-A3B", "elapsed_seconds": 0.1, "turns": 1, "has_system_prompt": True}))
def test_chat_json_qwen4_reasoning_effort_and_sampling(mock_conv, client):
    payload = {
        "message": "Analyze this algorithm complexity.",
        "system_prompt": "Be concise.",
        "provider": "qwen4",
        "reasoning_effort": "xhigh",
        "preserve_thinking": True,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "qwen"
    assert data["model"] == "Qwen4-35B-A3B"
    assert mock_conv.call_args.kwargs["reasoning_effort"] == "xhigh"
    assert mock_conv.call_args.kwargs["preserve_thinking"] is True
    assert mock_conv.call_args.kwargs["top_k"] == 20

