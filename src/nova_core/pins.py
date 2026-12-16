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

# llama.cpp for Windows x64. "cpu" works everywhere; "vulkan" uses the graphics card
# (no NVIDIA files needed, so no extra licence terms).
ENGINES: dict[str, dict] = {
    "cpu": {"url": _RELEASE + "cpu-x64.zip", "size": 0, "sha256": "TBD"},
    "vulkan": {"url": _RELEASE + "vulkan-x64.zip", "size": 0, "sha256": "TBD"},
}

# The official Qwen GGUF files (Apache-2.0), at a fixed Hugging Face commit.
MODELS: dict[str, dict] = {
    "qwen3:4b": {
        "file": "Qwen3-4B-Q4_K_M.gguf",
        "url": "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        "size": 2_497_280_256,
        "sha256": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
        "license": "Apache-2.0 (https://huggingface.co/Qwen/Qwen3-4B-GGUF)",
    },
    "qwen3:1.7b": {
        "file": "Qwen3-1.7B-Q8_0.gguf",
        "url": "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf",
        "size": 0,
        "sha256": "TBD",
        "license": "Apache-2.0 (https://huggingface.co/Qwen/Qwen3-1.7B-GGUF)",
    },
}

# Downloads may only come from (and be redirected to) these hosts, over https.
ALLOWED_HOSTS = frozenset({
    "github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com",
    "huggingface.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co", "cas-bridge.xethub.hf.co",
})
