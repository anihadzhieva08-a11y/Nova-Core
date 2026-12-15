import pytest

from nova_core.config import HOST, PORT, ConfigError, Settings


def test_bind_address_is_fixed_loopback():
    assert (HOST, PORT) == ("127.0.0.1", 8765)


@pytest.mark.parametrize("url", ["http://api.example.com:11434", "https://10.0.0.5:11434", "http://0.0.0.0:11434"])
def test_remote_ollama_rejected(tmp_path, url):
    with pytest.raises(ConfigError):
        Settings(data_dir=tmp_path, ollama_url=url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"])
def test_loopback_ollama_accepted(tmp_path, url):
    Settings(data_dir=tmp_path, ollama_url=url)


def test_wildcard_origin_rejected(tmp_path):
    with pytest.raises(ConfigError):
        Settings(data_dir=tmp_path, allowed_origins=("*",))


def test_unsupported_default_model_rejected(tmp_path):
    with pytest.raises(ConfigError):
        Settings(data_dir=tmp_path, default_model="llama3:70b")


def test_small_model_allowed(tmp_path):
    assert Settings(data_dir=tmp_path, default_model="qwen3:1.7b").default_model == "qwen3:1.7b"


def test_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_CORE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("NOVA_CORE_MODEL", "qwen3:1.7b")
    monkeypatch.setenv("NOVA_CORE_ALLOWED_ORIGINS", "tauri://localhost, http://localhost:1420")
    s = Settings.from_env()
    assert s.data_dir == tmp_path
    assert s.default_model == "qwen3:1.7b"
    assert s.allowed_origins == ("tauri://localhost", "http://localhost:1420")
