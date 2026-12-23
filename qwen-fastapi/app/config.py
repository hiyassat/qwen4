from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "Qwen4 & Multi-LLM Multimodal API"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 2010
    ports: str = "2010"  # Comma-separated or space-separated list of ports (e.g. "2010,8000,8080")

    qwen_project_root: Path = BASE_DIR.parent
    qwen_enabled: bool = True
    # Fail API requests if CUDA is not available (only enforced when local Qwen provider is used).
    require_cuda: bool = False
    upload_dir: Path = BASE_DIR / "data" / "uploads"
    sessions_dir: Path = BASE_DIR / "data" / "sessions"
    max_upload_bytes: int = 104_857_600  # 100 MB
    gpu_max_concurrent: int = 1

    # Multi-provider settings: qwen (default local) | gemini | claude | openai | auto
    default_provider: str = "qwen"

    # Google Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    # Anthropic Claude
    anthropic_api_key: str = ""
    claude_api_key: str = ""  # alias for anthropic_api_key
    claude_model: str = "claude-3-5-sonnet-20241022"
    anthropic_base_url: str = "https://api.anthropic.com/v1"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    openai_base_url: str = "https://api.openai.com/v1"

    # API Key for /v1/* endpoints (Authorization: Bearer <KEY>)
    v1_api_key: str = ""
    qwen_api_key: str = ""

    request_timeout_seconds: float = 300.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def ensure_dirs(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def get_ports(self) -> list[int]:
        raw = str(self.ports).replace(" ", ",").split(",")
        result: list[int] = []
        for p in raw:
            p = p.strip()
            if p.isdigit():
                val = int(p)
                if val not in result:
                    result.append(val)
        if self.port not in result:
            result.insert(0, self.port)
        return result or [2010]

    def get_effective_claude_key(self) -> str:
        return self.anthropic_api_key or self.claude_api_key

    def get_effective_v1_key(self) -> str:
        return (self.v1_api_key or self.qwen_api_key or "").strip()


settings = Settings()
