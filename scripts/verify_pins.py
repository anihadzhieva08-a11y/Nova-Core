"""Download every pinned file from its official source and check size + SHA-256
(run by .github/workflows/verify-pins.yml). Prints the measured values, so a new
pin can be filled in from the job log. Exit code 1 when anything differs."""

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nova_core.pins import ENGINES, MODELS, LLAMA_CPP_TAG  # noqa: E402


def measure(url: str, keep: Path | None = None) -> tuple[int, str]:
    digest, size = hashlib.sha256(), 0
    out = open(keep, "wb") if keep else None
    with urllib.request.urlopen(url, timeout=60) as resp:
        while chunk := resp.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
            if out:
                out.write(chunk)
    if out:
        out.close()
    return size, digest.hexdigest()


bad = 0
for kind, entries in (("engine", ENGINES), ("model", MODELS)):
    for name, pin in entries.items():
        keep = Path(f"/tmp/pin-{name}.zip") if kind == "engine" else None
        size, sha = measure(pin["url"], keep)
        ok = size == pin["size"] and sha == pin["sha256"]
        bad += not ok
        print(json.dumps({"kind": kind, "name": name, "url": pin["url"], "size": size, "sha256": sha,
                          "matches_pin": ok}))
        if keep:
            names = zipfile.ZipFile(keep).namelist()
            print(f"  {name} zip: {len(names)} files; llama-server.exe: {'llama-server.exe' in names}; "
                  f"licence files: {[n for n in names if 'license' in n.lower() or 'licence' in n.lower()]}")
for repo in ("Qwen/Qwen3-4B-GGUF", "Qwen/Qwen3-1.7B-GGUF", "ggml-org/Qwen3-1.7B-GGUF"):
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=60) as resp:
        print(f"{repo} commit: {json.load(resp).get('sha')}")
print(f"llama.cpp tag {LLAMA_CPP_TAG}: {'all pins match' if not bad else f'{bad} pin(s) differ'}")
sys.exit(1 if bad else 0)
