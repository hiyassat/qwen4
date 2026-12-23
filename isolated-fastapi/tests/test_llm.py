from app.agent.llm import LLMClient


def test_provider_rule_based_when_qwen_disabled(isolated_paths, monkeypatch):
    monkeypatch.setattr("app.config.settings.llm_provider", "qwen")
    monkeypatch.setattr("app.config.settings.llm_api_key", "")
    client = LLMClient()
    client.reset_provider_cache()
    assert client.provider == "rule_based"


def test_provider_openai_when_configured(isolated_paths, monkeypatch):
    monkeypatch.setattr("app.config.settings.llm_provider", "openai")
    monkeypatch.setattr("app.config.settings.llm_api_key", "sk-test")
    client = LLMClient()
    client.reset_provider_cache()
    assert client.provider == "openai"
