"""The exact files `nova-core setup --engine llamacpp` downloads, with their SHA-256.

A download is only used when its size and SHA-256 match these values. The values
were measured by the "Verify pinned downloads" GitHub Actions job
(.github/workflows/verify-pins.yml), which downloads every file from its official
source and checks it again whenever this file changes.
"""

from __future__ import annotations

LLAMA_CPP_TAG = "b12939"
LLAMA_CPP_LICENSE = "MIT (https://github.com/ggml-org/llama.cpp/blob/master/LICENSE)"
_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-win-"

# Build b12939 (3 Dec 2026). llama.cpp marks every build "pre-release"; this one is pinned by hash.
# llama.cpp for Windows x64. "cpu" works everywhere; "vulkan" uses the graphics card
# (no NVIDIA files needed, so no extra licence terms).
ENGINES: dict[str, dict] = {
    "cpu": {"url": _RELEASE + "cpu-x64.zip", "size": 25_586_205,
            "sha256": "68a6b1fa1c3ed2ee6e0944fb2b377b6f751c6f6942d45d12ba186773332978be"},
    "vulkan": {"url": _RELEASE + "vulkan-x64.zip", "size": 38_115_951,
               "sha256": "c12b1deb323c3ec7158d6c16184fcd701b7da2ec5ad1c7d929c50931d3c14edf"},
}

# The official Qwen GGUF files (Apache-2.0), at a fixed Hugging Face commit.
MODELS: dict[str, dict] = {
    "qwen3:4b": {
        "file": "Qwen3-4B-Q4_K_M.gguf",
        "url": "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf",
        "size": 2_497_280_256,
        "sha256": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        "license": "Apache-2.0 (https://huggingface.co/Qwen/Qwen3-4B-GGUF)",
    },
    "qwen3:1.7b": {
        "file": "Qwen3-1.7B-Q8_0.gguf",
        "url": "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf",
        "size": 1_834_426_016,
        "sha256": "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
        "license": "Apache-2.0 (https://huggingface.co/Qwen/Qwen3-1.7B-GGUF)",
    },
    # The same model as 4-bit Q4_K_M from ggml-org (the llama.cpp project's own account), for
    # Nova's offline installer. The Qwen account has no Q4_K_M file of the 1.7B model.
    "qwen3:1.7b-q4": {
        "file": "Qwen3-1.7B-Q4_K_M.gguf",
        "url": "https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-Q4_K_M.gguf",
        "size": 1_282_439_264,
        "sha256": "d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5",
        "license": "Apache-2.0 (https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF)",
    },
}

# Downloads may only come from (and be redirected to) these hosts, over https.
# Hugging Face's download servers differ per region (for example us.aws.cdn.hf.co), so its
# own domains are allowed by ending. The SHA-256 check is what proves the file is right.
ALLOWED_HOSTS = frozenset({
    "github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com", "huggingface.co",
})
ALLOWED_HOST_ENDINGS = (".hf.co", ".huggingface.co")


def is_allowed_host(host: str | None) -> bool:
    host = (host or "").lower()
    return host in ALLOWED_HOSTS or host.endswith(ALLOWED_HOST_ENDINGS)
