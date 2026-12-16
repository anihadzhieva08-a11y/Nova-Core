"""`nova-core setup --engine llamacpp`: the one online step of the llama.cpp runtime.

Downloads the pinned llama.cpp build and Qwen model (src/nova_core/pins.py), and
only uses a file when its size and SHA-256 match the pin. Safe to stop at any time:

* every download goes to a ``.part`` file first and only replaces the real file
  after the check passed, so a working install is never broken by a failed or
  interrupted download;
* the engine zip is unpacked into a new folder next to the old one and only then
  swapped in; entries that would land outside that folder are refused;
* downloads only come from (and are only redirected to) the pinned https hosts;
* there must be enough free disk space before anything is downloaded.

It does not switch Nova-Core to llama.cpp: Ollama stays the default until
NOVA_CORE_RUNTIME=llamacpp is set.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlparse

import httpx

from nova_core import pins

SERVER_EXE = "llama-server.exe"
MARKER = ".nova-pin"  # in the engine folder: the zip's SHA-256 and the SHA-256 of every unpacked file
INSTALLED = "installed.json"
CHUNK = 1 << 20


class SetupError(Exception):
    """A problem the user can fix; the message says how. Nothing working was changed."""


def _check_pin(name: str, pin: dict) -> None:
    if not pin.get("size") or len(str(pin.get("sha256", ""))) != 64:
        raise SetupError(f"{name} has no checked download yet (no SHA-256 pinned). Update Nova-Core.")


def _check_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not pins.is_allowed_host(parsed.hostname):
        raise SetupError(f"Refused to download from {parsed.scheme}://{parsed.hostname}: not an official source.")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(path: Path, pin: dict) -> bool:
    return path.is_file() and path.stat().st_size == pin["size"] and file_sha256(path) == pin["sha256"]


# Waits (seconds) before trying an interrupted download again: 3 tries in all. A real setup
# on a GitHub Windows runner once got a 60 s ReadTimeout from github.com right after the model
# download; a home connection can drop just as well. Every try starts again from the beginning.
RETRY_WAITS = (3.0, 10.0)


def _download_once(client: httpx.Client, url: str, part: Path, name: str, size: int,
                   say: Callable[[str], None]) -> tuple[int, str]:
    """One try: follow the allowed redirects and write the data to part.
    Gives (number of bytes, SHA-256). httpx errors go to the caller."""
    digest, got = hashlib.sha256(), 0
    for _ in range(6):  # follow at most 5 redirects, each to an allowed https host
        _check_url(url)
        with client.stream("GET", url) as resp:
            if resp.status_code in (301, 302, 303, 307, 308) and "location" in resp.headers:
                url = urljoin(url, resp.headers["location"])
                say(f"  {name}: download continues at {urlparse(url).hostname}")
                continue
            if resp.status_code != 200:
                raise SetupError(f"The download of {name} failed (HTTP {resp.status_code}). Try again later.")
            with open(part, "wb") as out:
                shown = 0
                for chunk in resp.iter_bytes(CHUNK):
                    got += len(chunk)
                    if got > size:
                        raise SetupError(f"{name} is bigger than the pinned file. Not used.")
                    digest.update(chunk)
                    out.write(chunk)
                    if got - shown >= size // 10 or got == size:
                        shown = got
                        say(f"  {name}: {got * 100 // size}%")
            return got, digest.hexdigest()
    raise SetupError(f"Too many redirects for {name}.")


def download_verified(client: httpx.Client, url: str, target: Path, size: int, sha256: str,
                      say: Callable[[str], None] = print) -> None:
    """Download url to target, but only if the result has exactly this size and SHA-256.
    Until then the data is in target + '.part'; on any problem that file is removed and
    target is left as it was. A dropped or stalled connection is tried again (3 tries)."""
    part = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    tries = len(RETRY_WAITS) + 1
    for attempt in range(1, tries + 1):
        try:
            got, digest = _download_once(client, url, part, target.name, size, say)
            break
        except httpx.TransportError as exc:  # timeout, connection reset, ...: try again
            part.unlink(missing_ok=True)
            if attempt == tries:
                raise SetupError(f"The download of {target.name} was interrupted {tries} times "
                                 f"({type(exc).__name__}). Nothing was changed; run the setup again.") from None
            wait = RETRY_WAITS[attempt - 1]
            say(f"  {target.name}: the connection was interrupted ({type(exc).__name__}); "
                f"trying again in {wait:g} s ({attempt + 1} of {tries}).")
            time.sleep(wait)
        except httpx.HTTPError as exc:  # any other httpx problem: no new try
            part.unlink(missing_ok=True)
            raise SetupError(f"The download of {target.name} was interrupted ({type(exc).__name__}). "
                             "Nothing was changed; run the setup again.") from None
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    if got != size or digest != sha256:
        part.unlink(missing_ok=True)
        what = "incomplete" if got != size else "not the pinned file (SHA-256 differs)"
        raise SetupError(f"{target.name} is {what}. It was deleted and nothing was changed; run the setup again.")
    os.replace(part, target)


def _safe_extract(archive: Path, folder: Path) -> None:
    """Unpack the zip into folder; refuse any entry that would land outside it."""
    root = folder.resolve()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            dest = (folder / info.filename).resolve()
            if dest != root and root not in dest.parents:
                raise SetupError(f"The llama.cpp zip has an unsafe path ({info.filename!r}). Not installed.")
        zf.extractall(folder)


def _engine_files(folder: Path) -> dict[str, str]:
    """SHA-256 of every file in the engine folder (except the marker), by its path inside the folder."""
    return {p.relative_to(folder).as_posix(): file_sha256(p)
            for p in sorted(folder.rglob("*")) if p.is_file() and p.name != MARKER}


def _write_marker(folder: Path, zip_sha256: str) -> None:
    (folder / MARKER).write_text(json.dumps({"zip_sha256": zip_sha256, "files": _engine_files(folder)}, indent=1))


def _engine_ok(folder: Path, zip_sha256: str) -> bool:
    """True when the folder is the pinned build AND every file is still exactly as unpacked
    (a damaged or missing llama-server.exe or DLL is found, even when the marker still matches)."""
    try:
        marker = json.loads((folder / MARKER).read_text())
        files = marker["files"]
        if marker["zip_sha256"] != zip_sha256 or SERVER_EXE not in files:
            return False
        return all((folder / name).is_file() and file_sha256(folder / name) == digest for name, digest in files.items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _recover_swap(dest: Path, old: Path, say: Callable[[str], None]) -> None:
    """An earlier swap was interrupted between moving the old engine away and putting the new one
    in place: put the old engine back before anything else (never delete it first)."""
    if old.exists() and not dest.exists():
        os.replace(old, dest)
        say(f"Put back the llama.cpp engine from an interrupted update ({dest.name}).")


def _install_engine(client: httpx.Client, engine_root: Path, variant: str, say: Callable[[str], None]) -> Path:
    pin = pins.ENGINES[variant]
    dest = engine_root / f"llama-{pins.LLAMA_CPP_TAG}-{variant}"
    old = engine_root / f".old-{dest.name}"
    fresh = engine_root / f".new-{dest.name}"
    _recover_swap(dest, old, say)
    if not _engine_ok(dest, pin["sha256"]) and _engine_ok(old, pin["sha256"]):
        # The engine in place is damaged but a checked backup is still there (cleanup was
        # interrupted): use the backup instead of deleting it.
        bad = engine_root / f".bad-{dest.name}"
        shutil.rmtree(bad, ignore_errors=True)
        if dest.exists():
            os.replace(dest, bad)
        os.replace(old, dest)
        shutil.rmtree(bad, ignore_errors=True)
        say(f"The llama.cpp engine in {dest.name} was damaged; put back the checked copy from the last update.")
    if _engine_ok(dest, pin["sha256"]):
        shutil.rmtree(old, ignore_errors=True)  # only now: the engine in place is complete
        say(f"llama.cpp {pins.LLAMA_CPP_TAG} ({variant}) is already installed and checked.")
        return dest / SERVER_EXE
    if dest.exists():
        say(f"The llama.cpp engine in {dest.name} is incomplete or changed: repairing it.")
    archive = engine_root / f".download-{variant}.zip"
    say(f"Downloading llama.cpp {pins.LLAMA_CPP_TAG} ({variant}), {pin['size'] / 1e6:.0f} MB")
    download_verified(client, pin["url"], archive, pin["size"], pin["sha256"], say)
    shutil.rmtree(fresh, ignore_errors=True)
    try:
        _safe_extract(archive, fresh)
        if not (fresh / SERVER_EXE).is_file():
            raise SetupError(f"The llama.cpp zip has no {SERVER_EXE}. Not installed.")
        _write_marker(fresh, pin["sha256"])
        shutil.rmtree(old, ignore_errors=True)  # safe: a checked backup was already used above; this one is not valid
        moved = False
        if dest.exists():
            os.replace(dest, old)  # keep the previous files until the new folder is in place
            moved = True
        try:
            os.replace(fresh, dest)
        except OSError as exc:
            if moved and not dest.exists():
                os.replace(old, dest)  # roll back: the previous engine is used again
            raise SetupError(f"The new llama.cpp engine could not be put in place ({type(exc).__name__}); "
                             "the previous one is kept. Close programs that use it and run the setup again.") from None
        shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        shutil.rmtree(fresh, ignore_errors=True)
        raise
    finally:
        archive.unlink(missing_ok=True)
    return dest / SERVER_EXE


def installed_llama_server(data_dir: Path) -> str:
    """The llama-server that setup installed, or "" when there is none."""
    try:
        info = json.loads((Path(data_dir) / "engine" / INSTALLED).read_text(encoding="utf-8"))
        path = Path(info["llama_server"])
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    return str(path) if path.is_file() else ""


def setup_llamacpp(
    data_dir: Path,
    models_dir: Path,
    *,
    variant: str = "cpu",
    models: tuple[str, ...] = ("qwen3:4b",),
    client: httpx.Client | None = None,
    say: Callable[[str], None] = print,
) -> dict:
    """Install the pinned llama.cpp build and models. Gives what was installed."""
    if variant not in pins.ENGINES:
        raise SetupError(f"Unknown engine variant {variant!r}; choose one of {', '.join(pins.ENGINES)}.")
    for model in models:
        if model not in pins.MODELS:
            raise SetupError(f"Unknown model {model!r}; choose one of {', '.join(pins.MODELS)}.")
    _check_pin(f"llama.cpp ({variant})", pins.ENGINES[variant])
    for model in models:
        _check_pin(model, pins.MODELS[model])
    engine_root = Path(data_dir) / "engine"
    models_dir = Path(models_dir)

    # Enough free space for everything still missing (the zip needs room for itself and its files)?
    needed = 0
    for model in models:
        if not (models_dir / pins.MODELS[model]["file"]).is_file():
            needed += pins.MODELS[model]["size"]
    needed += 3 * pins.ENGINES[variant]["size"]
    for folder in (engine_root, models_dir):
        folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(models_dir).free
    if free < needed + 200_000_000:
        raise SetupError(f"Not enough free disk space: about {(needed + 200_000_000) / 1e9:.1f} GB is needed and "
                         f"{free / 1e9:.1f} GB is free. Nothing was downloaded.")

    own_client = client is None
    client = client or httpx.Client(follow_redirects=False, timeout=httpx.Timeout(60.0, connect=15.0))
    try:
        for model in models:
            pin = pins.MODELS[model]
            target = models_dir / pin["file"]
            if _matches(target, pin):
                say(f"{model}: {pin['file']} is already there and checked.")
                continue
            say(f"Downloading {model} ({pin['file']}, {pin['size'] / 1e9:.2f} GB)")
            download_verified(client, pin["url"], target, pin["size"], pin["sha256"], say)
        server = _install_engine(client, engine_root, variant, say)
    finally:
        if own_client:
            client.close()
    info = {"tag": pins.LLAMA_CPP_TAG, "variant": variant, "llama_server": str(server),
            "sha256": pins.ENGINES[variant]["sha256"], "models": list(models)}
    tmp = engine_root / (INSTALLED + ".part")
    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    os.replace(tmp, engine_root / INSTALLED)
    say(f"Licences: llama.cpp {pins.LLAMA_CPP_LICENSE}; " +
        "; ".join(f"{m} {pins.MODELS[m]['license']}" for m in models))
    return info
