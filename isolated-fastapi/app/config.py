from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "Agentic System & AI Orchestration"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000

    # LLM: qwen = local Qwen3.5-9B (parent project) | openai = external API | rule_based = offline demo
    llm_provider: str = "qwen"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: int = 60

    # Agent limits
    max_react_steps: int = 10
    max_plan_subtasks: int = 8

    # Sandbox
    sandbox_root: Path = BASE_DIR / "sandbox" / "workspace"
    sandbox_db_path: Path = BASE_DIR / "sandbox" / "agent.db"

    # Memory & audit
    data_dir: Path = BASE_DIR / "data"
    audit_dir: Path = BASE_DIR / "data" / "audit"
    memory_db_path: Path = BASE_DIR / "data" / "memory.db"
    vector_dim: int = 128

    # Qwen parent project (OCR + multimodal inference)
    qwen_project_root: Path = BASE_DIR.parent
    qwen_enabled: bool = True
    qwen_model_name: str = "Qwen3.5-9B"
    qwen_image_ocr_max_tokens: int = 1024
    qwen_agent_max_new_tokens: int = 2048
    evaluator_image_ocr_max_attempts: int = 3
    evaluator_ocr_cache_version: str = "2"

    # Evaluator engine
    evaluator_upload_dir: Path = BASE_DIR / "data" / "evaluator"
    evaluator_max_file_bytes: int = 52_428_800  # 50 MB
    evaluator_max_policy_chars: int = 20_000
    evaluator_max_policy_chars_extraction: int = 35_000
    evaluator_max_document_chars: int = 15_000
    evaluator_max_new_tokens: int = 4096
    evaluator_max_new_tokens_cap: int = 24_576
    evaluator_tokens_per_criterion: int = 160
    evaluator_criteria_batch_size: int = 18
    evaluator_runs_dir: Path = BASE_DIR / "data" / "evaluator" / "runs"
    evaluator_persist_runs: bool = True
    evaluator_ocr_workers: int = 2
    evaluator_ocr_cache_enabled: bool = True
    evaluator_ocr_cache_dir: Path = BASE_DIR / "data" / "evaluator" / "ocr_cache"
    evaluator_gpu_max_concurrent: int = 1  # keep 1 for deterministic scores on single GPU
    evaluator_prewarm_qwen: bool = True

    # FTP (embedded server + REST API share sandbox workspace)
    ftp_enabled: bool = True
    ftp_host: str = "0.0.0.0"  # bind address (listen on all interfaces)
    ftp_port: int = 2121
    ftp_user: str = "agent"
    ftp_password: str = "agentftp"
    ftp_passive_port_min: int = 60000
    ftp_passive_port_max: int = 60010
    # LAN IP clients use for passive data + FileZilla host (this machine: 192.168.1.88)
    ftp_masquerade_address: str = "192.168.1.88"
    ftp_max_upload_bytes: int | None = None  # None = unlimited

    # Safety
    http_allowed_hosts: str = "api.github.com,httpbin.org,jsonplaceholder.typicode.com"
    require_approval_for_writes: bool = True
    require_approval_for_sql_write: bool = True

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    @property
    def allowed_http_hosts(self) -> set[str]:
        return {h.strip().lower() for h in self.http_allowed_hosts.split(",") if h.strip()}

    def ensure_dirs(self) -> None:
        self.sandbox_root.mkdir(parents=True, exist_ok=True)
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.evaluator_upload_dir.mkdir(parents=True, exist_ok=True)
        self.evaluator_runs_dir.mkdir(parents=True, exist_ok=True)
        self.evaluator_ocr_cache_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
