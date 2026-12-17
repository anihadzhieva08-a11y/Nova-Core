"""`nova-core setup --engine llamacpp` with fake downloads: only checked files are used, an
interrupted or wrong download never breaks a working install, and Ollama stays the default."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import zipfile
from collections import namedtuple
from pathlib import Path

import httpx
import pytest

from nova_core import cli, pins, setup_engine
from nova_core.app import make_backend
from nova_core.config import Settings
from nova_core.setup_engine import SetupError, installed_llama_server, setup_llamacpp

ENGINE_URL = "https://github.com/ggml-org/llama.cpp/releases/download/bTEST/llama-bTEST-bin-win-cpu-x64.zip"
MODEL_URL = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/abc/Qwen3-4B-Q4_K_M.gguf"


def make_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


GOOD_ZIP = make_zip({"llama-server.exe": b"MZ fake server", "ggml.dll": b"dll", "LICENSE-LLVM-OpenMP": b"lic"})
GOOD_MODEL = b"GGUF" + bytes(range(256)) * 40


class Broken(httpx.SyncByteStream):
    """A download that stops halfway (the connection drops)."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    def __iter__(self):
        yield self.data[: len(self.data) // 2]
        raise httpx.ReadError("connection reset")


@pytest.fixture
def pinned(monkeypatch):
    """Pins for small fake files, and a fake internet that serves them (changeable per test)."""
    web = {ENGINE_URL: GOOD_ZIP, MODEL_URL: GOOD_MODEL}
    state = {"broken": set(), "broken_once": set(), "requests": [], "redirect": {}}
    monkeypatch.setattr(setup_engine, "RETRY_WAITS", (0, 0))  # no real waiting in the tests
    monkeypatch.setattr(pins, "LLAMA_CPP_TAG", "bTEST")
    monkeypatch.setattr(pins, "ENGINES", {"cpu": {"url": ENGINE_URL, "size": len(GOOD_ZIP), "sha256": sha(GOOD_ZIP)},
                                          "vulkan": {"url": ENGINE_URL, "size": 0, "sha256": "TBD"}})
    monkeypatch.setattr(pins, "MODELS", {"qwen3:4b": {"file": "Qwen3-4B-Q4_K_M.gguf", "url": MODEL_URL,
                                                      "size": len(GOOD_MODEL), "sha256": sha(GOOD_MODEL),
                                                      "license": "Apache-2.0"}})

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        state["requests"].append(url)
        if url in state["redirect"]:
            return httpx.Response(302, headers={"location": state["redirect"][url]})
        if url not in web:
            return httpx.Response(404)
        if url in state["broken_once"]:
            state["broken_once"].discard(url)
            raise httpx.ReadTimeout("no data for 60 s", request=request)
        if url in state["broken"]:
            return httpx.Response(200, stream=Broken(web[url]))
        return httpx.Response(200, content=web[url])

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)
    yield {"web": web, "state": state, "client": client}
    client.close()


def run(tmp_path, pinned, **kw):
    return setup_llamacpp(tmp_path / "data", tmp_path / "data" / "models", client=pinned["client"],
                          say=lambda line: None, **kw)


def leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.rglob("*") if p.name.endswith(".part") or p.name.startswith((".new-", ".old-", ".bad-", ".download-")))


def test_setup_installs_checked_files_and_keeps_ollama_default(tmp_path, pinned):
    info = run(tmp_path, pinned)
    data = tmp_path / "data"
    server = Path(info["llama_server"])
    assert server == data / "engine" / "llama-bTEST-cpu" / "llama-server.exe" and server.read_bytes() == b"MZ fake server"
    assert (data / "models" / "Qwen3-4B-Q4_K_M.gguf").read_bytes() == GOOD_MODEL
    assert json.loads((data / "engine" / "installed.json").read_text())["sha256"] == sha(GOOD_ZIP)
    assert installed_llama_server(data) == str(server)
    assert leftovers(data) == []
    # Ollama stays the default; with NOVA_CORE_RUNTIME=llamacpp the installed llama-server is used
    assert Settings(data_dir=data).runtime == "ollama"
    backend = make_backend(Settings(data_dir=data, runtime="llamacpp"))
    assert backend.process is not None and backend.process.command == [str(server)]
    # a second run finds everything checked and downloads nothing
    pinned["state"]["requests"].clear()
    run(tmp_path, pinned)
    assert pinned["state"]["requests"] == []


def test_interrupted_model_download_changes_nothing_and_can_be_retried(tmp_path, pinned):
    pinned["state"]["broken"].add(MODEL_URL)
    with pytest.raises(SetupError, match="interrupted"):
        run(tmp_path, pinned)
    data = tmp_path / "data"
    assert not (data / "models" / "Qwen3-4B-Q4_K_M.gguf").exists() and leftovers(data) == []
    assert not (data / "engine" / "installed.json").exists()
    pinned["state"]["broken"].clear()
    run(tmp_path, pinned)  # the next try works
    assert (data / "models" / "Qwen3-4B-Q4_K_M.gguf").read_bytes() == GOOD_MODEL


def test_stalled_download_is_tried_again_and_setup_works(tmp_path, pinned):
    # Live Windows CI: github.com once gave a ReadTimeout right after the model download.
    pinned["state"]["broken_once"].update({MODEL_URL, ENGINE_URL})
    lines: list[str] = []
    info = setup_llamacpp(tmp_path / "data", tmp_path / "data" / "models", client=pinned["client"], say=lines.append)
    assert Path(info["llama_server"]).read_bytes() == b"MZ fake server"
    assert (tmp_path / "data" / "models" / "Qwen3-4B-Q4_K_M.gguf").read_bytes() == GOOD_MODEL
    assert sum("trying again" in line and "ReadTimeout" in line for line in lines) == 2
    assert leftovers(tmp_path / "data") == []


def test_download_that_keeps_failing_stops_after_three_tries(tmp_path, pinned):
    pinned["state"]["broken"].add(MODEL_URL)
    with pytest.raises(SetupError, match="interrupted 3 times"):
        run(tmp_path, pinned)
    assert pinned["state"]["requests"].count(MODEL_URL) == 3
    assert leftovers(tmp_path / "data") == []


def test_sha_mismatch_is_deleted_and_working_install_kept(tmp_path, pinned):
    run(tmp_path, pinned)  # a working install
    data = tmp_path / "data"
    model = data / "models" / "Qwen3-4B-Q4_K_M.gguf"
    model.write_bytes(b"GGUF changed by hand")  # the model must be downloaded again...
    pinned["web"][MODEL_URL] = GOOD_MODEL[:-1] + b"X"  # ...but the server now gives a different file
    with pytest.raises(SetupError, match="SHA-256 differs"):
        run(tmp_path, pinned)
    assert model.read_bytes() == b"GGUF changed by hand"  # the file on disk is untouched, not replaced
    assert leftovers(data) == []
    assert installed_llama_server(data)  # the engine install still works


def test_interrupted_engine_update_keeps_the_old_engine(tmp_path, pinned):
    run(tmp_path, pinned)
    data = tmp_path / "data"
    server = data / "engine" / "llama-bTEST-cpu" / "llama-server.exe"
    (data / "engine" / "llama-bTEST-cpu" / ".nova-pin").write_text("an older pin")  # setup wants to update it
    pinned["state"]["broken"].add(ENGINE_URL)
    with pytest.raises(SetupError, match="interrupted"):
        run(tmp_path, pinned)
    assert server.read_bytes() == b"MZ fake server" and installed_llama_server(data) == str(server)
    assert leftovers(data) == []


def test_zip_without_server_or_with_unsafe_path_is_refused(tmp_path, pinned, monkeypatch):
    for bad in (make_zip({"readme.txt": b"no server"}), make_zip({"llama-server.exe": b"x", "../evil.txt": b"x"})):
        pinned["web"][ENGINE_URL] = bad
        monkeypatch.setitem(pins.ENGINES, "cpu", {"url": ENGINE_URL, "size": len(bad), "sha256": sha(bad)})
        with pytest.raises(SetupError, match="no llama-server.exe|unsafe path"):
            run(tmp_path, pinned)
        data = tmp_path / "data"
        assert not (data / "engine" / "llama-bTEST-cpu").exists() and leftovers(data) == []
        assert not (tmp_path / "data" / "evil.txt").exists() and not (data / "evil.txt").exists()


def test_redirect_to_other_host_or_http_is_refused(tmp_path, pinned):
    for target in ("https://evil.example/model.gguf", "http://huggingface.co/model.gguf",
                   "https://hf.co.evil.example/model.gguf", "https://evilhf.co/model.gguf"):
        pinned["state"]["redirect"][MODEL_URL] = target
        with pytest.raises(SetupError, match="not an official source"):
            run(tmp_path, pinned)
        assert target not in pinned["state"]["requests"]
    # a redirect to Hugging Face's regional download server is followed (seen in the real run)
    cdn = "https://us.aws.cdn.hf.co/repos/x/Qwen3-4B-Q4_K_M.gguf"
    pinned["web"][cdn] = GOOD_MODEL
    pinned["state"]["redirect"][MODEL_URL] = cdn
    run(tmp_path, pinned)
    assert cdn in pinned["state"]["requests"]


def test_not_enough_disk_space_downloads_nothing(tmp_path, pinned, monkeypatch):
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**9, 10**9, 1000))
    with pytest.raises(SetupError, match="Not enough free disk space"):
        run(tmp_path, pinned)
    assert pinned["state"]["requests"] == []


def test_unpinned_variant_is_refused(tmp_path, pinned):
    with pytest.raises(SetupError, match="no checked download"):
        run(tmp_path, pinned, variant="vulkan")
    assert pinned["state"]["requests"] == []


def test_real_pins_are_complete():
    """Every real pin has a size and a SHA-256 and only uses official https hosts."""
    from importlib import reload

    real = reload(pins)
    for pin in list(real.ENGINES.values()) + list(real.MODELS.values()):
        assert pin["size"] > 0 and len(pin["sha256"]) == 64
        assert pin["url"].startswith("https://") and real.is_allowed_host(httpx.URL(pin["url"]).host)
    assert real.MODELS["qwen3:4b"]["sha256"] == "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"


def test_cli_setup_reports_failure_plainly(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NOVA_CORE_DATA_DIR", str(tmp_path))

    def fail(*args, **kwargs):
        raise SetupError("The download of Qwen3-4B-Q4_K_M.gguf was interrupted (ReadError). Nothing was changed; run the setup again.")

    monkeypatch.setattr("nova_core.setup_engine.setup_llamacpp", fail)
    assert cli.main(["setup", "--engine", "llamacpp"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("[FAIL] The download of Qwen3-4B-Q4_K_M.gguf was interrupted")


# -- repair and rollback (ChatGPT's QA, 16 Dec 22:07Z) ------------------------------------------
def engine_dir(tmp_path) -> Path:
    return tmp_path / "data" / "engine" / "llama-bTEST-cpu"


def test_failed_swap_during_repair_restores_the_previous_engine(tmp_path, pinned, monkeypatch):
    """ChatGPT's repro: working setup, marker removed (forces a same-tag repair), and moving the
    new folder into place fails with PermissionError. The previous engine must be used again."""
    import nova_core.setup_engine as se

    run(tmp_path, pinned)
    data = tmp_path / "data"
    server = engine_dir(tmp_path) / "llama-server.exe"
    (engine_dir(tmp_path) / ".nova-pin").unlink()
    real_replace = se.os.replace

    def deny_new_folder(src, dst):
        if Path(src).name.startswith(".new-"):
            raise PermissionError("in use")
        return real_replace(src, dst)

    with monkeypatch.context() as m:
        m.setattr(se.os, "replace", deny_new_folder)
        with pytest.raises(SetupError, match="previous one is kept"):
            run(tmp_path, pinned)
    assert server.read_bytes() == b"MZ fake server"
    assert installed_llama_server(data) == str(server)  # empty before this fix
    assert leftovers(data) == []
    run(tmp_path, pinned)  # without the fault the repair finishes
    assert json.loads((engine_dir(tmp_path) / ".nova-pin").read_text())["zip_sha256"] == sha(GOOD_ZIP)


@pytest.mark.parametrize("new_in_place", [False, True])
def test_interrupted_swap_is_recovered_before_any_backup_is_deleted(tmp_path, pinned, new_in_place):
    """Setup stopped in the middle of a swap (power cut): the next run first puts the old engine back
    (or keeps the new one when it was already in place) and only then removes the backup."""
    run(tmp_path, pinned)
    data = tmp_path / "data"
    dest = engine_dir(tmp_path)
    old = data / "engine" / ".old-llama-bTEST-cpu"
    if new_in_place:
        shutil.copytree(dest, old)  # crash after the new folder moved in, before the backup was removed
    else:
        dest.rename(old)  # crash after the old folder moved away, before the new one moved in
        assert installed_llama_server(data) == ""
    pinned["state"]["broken"].add(ENGINE_URL)  # no engine download is needed (and none would work)
    pinned["state"]["requests"].clear()
    run(tmp_path, pinned)
    assert ENGINE_URL not in pinned["state"]["requests"]
    assert installed_llama_server(data) == str(dest / "llama-server.exe")
    assert (dest / "llama-server.exe").read_bytes() == b"MZ fake server" and not old.exists()


@pytest.mark.parametrize("damage", ["changed_server", "missing_dll", "extra_wrong_marker_files"])
def test_damaged_engine_is_repaired_even_when_the_marker_matches(tmp_path, pinned, damage):
    run(tmp_path, pinned)
    dest = engine_dir(tmp_path)
    if damage == "changed_server":
        (dest / "llama-server.exe").write_bytes(b"MZ damaged")
    elif damage == "missing_dll":
        (dest / "ggml.dll").unlink()
    else:  # a marker that names the pin but lists no files (old format or edited)
        (dest / ".nova-pin").write_text(json.dumps({"zip_sha256": sha(GOOD_ZIP), "files": {}}))
    pinned["state"]["requests"].clear()
    run(tmp_path, pinned)
    assert ENGINE_URL in pinned["state"]["requests"]  # it noticed and downloaded the engine again
    assert (dest / "llama-server.exe").read_bytes() == b"MZ fake server" and (dest / "ggml.dll").is_file()
    assert leftovers(tmp_path / "data") == []


def test_damaged_engine_with_checked_backup_keeps_the_backup_even_when_the_swap_fails(tmp_path, pinned, monkeypatch):
    """ChatGPT's combined case: a valid .old-* copy is still there (cleanup was interrupted), the engine in
    place is damaged, and moving a new folder in would fail. The checked backup must not be lost."""
    import nova_core.setup_engine as se

    run(tmp_path, pinned)
    data = tmp_path / "data"
    dest = engine_dir(tmp_path)
    old = data / "engine" / ".old-llama-bTEST-cpu"
    shutil.copytree(dest, old)  # a complete, checked backup
    (dest / "llama-server.exe").write_bytes(b"MZ damaged")
    real_replace = se.os.replace

    def deny_new_folder(src, dst):
        if Path(src).name.startswith(".new-"):
            raise PermissionError("in use")
        return real_replace(src, dst)

    pinned["state"]["requests"].clear()
    with monkeypatch.context() as m:
        m.setattr(se.os, "replace", deny_new_folder)
        run(tmp_path, pinned)  # no new folder is needed: the backup is used
    assert ENGINE_URL not in pinned["state"]["requests"]
    assert (dest / "llama-server.exe").read_bytes() == b"MZ fake server"
    assert installed_llama_server(data) == str(dest / "llama-server.exe")
    assert not old.exists() and leftovers(data) == []


def test_damaged_engine_and_damaged_backup_still_repairs_by_download(tmp_path, pinned):
    run(tmp_path, pinned)
    data = tmp_path / "data"
    dest = engine_dir(tmp_path)
    old = data / "engine" / ".old-llama-bTEST-cpu"
    shutil.copytree(dest, old)
    (old / "ggml.dll").unlink()  # the backup is not complete either
    (dest / "llama-server.exe").write_bytes(b"MZ damaged")
    pinned["state"]["requests"].clear()
    run(tmp_path, pinned)
    assert ENGINE_URL in pinned["state"]["requests"]
    assert (dest / "llama-server.exe").read_bytes() == b"MZ fake server" and leftovers(data) == []


def test_setup_models_option_refuses_unknown_model(tmp_path, capsys, monkeypatch):
    from nova_core.cli import main
    monkeypatch.setenv("NOVA_CORE_DATA_DIR", str(tmp_path))
    assert main(["setup", "--engine", "llamacpp", "--models", "qwen3:70b"]) == 1
    assert "unknown model qwen3:70b" in capsys.readouterr().out
