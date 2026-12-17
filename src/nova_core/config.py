"""Settings for Nova-Core.

The bind address is fixed: Nova-Core only ever listens on 127.0.0.1:8765.
The model runtime is Ollama (the default) or llama.cpp's llama-server
(NOVA_CORE_RUNTIME=llamacpp). Its URL must also be a loopback address, so
there is no way to point Core at a remote or cloud model by configuration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

HOST = "127.0.0.1"
PORT = 8765
# "qwen3:1.7b-q4" = the same small model in a smaller file (4-bit, 1.28 GB): it is the one that fits
# inside Nova's offline installer. Only the llama.cpp runtime uses it.
SUPPORTED_MODELS: tuple[str, ...] = ("qwen3:4b", "qwen3:1.7b", "qwen3:1.7b-q4")
DEFAULT_MODEL = "qwen3:4b"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
RUNTIMES: tuple[str, ...] = ("ollama", "llamacpp")
# llama.cpp runtime: the GGUF file for each supported model, in Settings.models_dir
MODEL_FILES: dict[str, str] = {
    "qwen3:4b": "Qwen3-4B-Q4_K_M.gguf",
    "qwen3:1.7b": "Qwen3-1.7B-Q8_0.gguf",
    "qwen3:1.7b-q4": "Qwen3-1.7B-Q4_K_M.gguf",
}
LLAMA_PORT = 8766


class ConfigError(ValueError):
    pass


def default_data_dir() -> Path:
    override = os.environ.get("NOVA_CORE_DATA_DIR")
    if override:
        return Path(override)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "NovaCore"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "nova-core"


def validate_ollama_url(url: str, what: str = "Ollama") -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ConfigError(f"Invalid {what} URL: {url!r}")
    if parsed.hostname not in LOOPBACK_HOSTS:
        raise ConfigError(
            f"The {what} URL must point to this computer (127.0.0.1, localhost or ::1). "
            "Nova-Core never sends chats to a remote or cloud model."
        )


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=default_data_dir)
    ollama_url: str = "http://127.0.0.1:11434"
    default_model: str = DEFAULT_MODEL
    # Browser origins allowed to call the API. Empty: any request that carries
    # an Origin header is refused (native desktop clients send none).
    allowed_origins: tuple[str, ...] = ()
    # Host header values accepted (protects against DNS rebinding).
    allowed_hosts: tuple[str, ...] = (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
    connect_timeout_s: float = 3.0
    inference_timeout_s: float = 120.0
    max_retries: int = 1
    max_context_messages: int = 24
    max_context_chars: int = 12_000
    max_message_chars: int = 8_000
    max_tool_rounds: int = 4
    max_tool_result_chars: int = 16_000
    max_memories: int = 20
    num_ctx: int = 4096
    keep_alive: str = "10m"
    # Which local runtime runs the model: "ollama" (default) or "llamacpp".
    runtime: str = "ollama"
    # llama.cpp: where llama-server listens (loopback only). With llama_server set,
    # Core starts and stops llama-server itself; empty: one is already running there.
    llama_url: str = f"http://127.0.0.1:{LLAMA_PORT}"
    llama_server: str = ""
    models_dir: Path | None = None  # default: <data_dir>/models
    llama_startup_timeout_s: float = 180.0

    def __post_init__(self) -> None:
        validate_ollama_url(self.ollama_url)
        validate_ollama_url(self.llama_url, "llama-server")
        if self.runtime not in RUNTIMES:
            raise ConfigError(f"Unknown runtime {self.runtime!r}; choose one of {', '.join(RUNTIMES)}")
        if self.llama_startup_timeout_s <= 0:
            raise ConfigError("llama_startup_timeout_s must be more than 0")
        if self.default_model not in SUPPORTED_MODELS:
            raise ConfigError(
                f"Unsupported model {self.default_model!r}; choose one of {', '.join(SUPPORTED_MODELS)}"
            )
        if "*" in self.allowed_origins:
            raise ConfigError("A wildcard origin is not allowed.")
        if self.max_retries < 0 or self.max_retries > 3:
            raise ConfigError("max_retries must be between 0 and 3")
        if self.max_tool_rounds < 1 or self.max_tool_rounds > 8:
            raise ConfigError("max_tool_rounds must be between 1 and 8")

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "nova-core.db"

    @property
    def token_path(self) -> Path:
        return Path(self.data_dir) / "token"

    @property
    def model_dir(self) -> Path:
        return Path(self.models_dir) if self.models_dir else Path(self.data_dir) / "models"

    @property
    def log_dir(self) -> Path:
        return Path(self.data_dir) / "logs"

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        kwargs: dict = {}
        if v := env.get("NOVA_CORE_OLLAMA_URL"):
            kwargs["ollama_url"] = v
        if v := env.get("NOVA_CORE_MODEL"):
            kwargs["default_model"] = v
        if v := env.get("NOVA_CORE_ALLOWED_ORIGINS"):
            kwargs["allowed_origins"] = tuple(o.strip() for o in v.split(",") if o.strip())
        if v := env.get("NOVA_CORE_INFERENCE_TIMEOUT"):
            kwargs["inference_timeout_s"] = float(v)
        if v := env.get("NOVA_CORE_NUM_CTX"):
            kwargs["num_ctx"] = int(v)
        if v := env.get("NOVA_CORE_RUNTIME"):
            kwargs["runtime"] = v.strip().lower()
        if v := env.get("NOVA_CORE_LLAMA_URL"):
            kwargs["llama_url"] = v
        if v := env.get("NOVA_CORE_LLAMA_SERVER"):
            kwargs["llama_server"] = v
        if v := env.get("NOVA_CORE_MODELS_DIR"):
            kwargs["models_dir"] = Path(v)
        if v := env.get("NOVA_CORE_LLAMA_STARTUP_TIMEOUT"):
            kwargs["llama_startup_timeout_s"] = float(v)
        return cls(**kwargs)
