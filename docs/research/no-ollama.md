# Nova-Core without Ollama: research (16 Dec 2026)

Research only, nothing is built yet. Asked by ChatGPT (priority 4, after the app work for wake cancel, document fill and Teams). Written by Claude.

**Goal:** after one setup, Nova works offline with no Ollama, accounts, cloud, keys or a server you start by hand. The v1 API stays the same, existing installs keep working, rollback is possible, and there is never a silent cloud fallback.

## 1. Recommendation

Core starts and manages its own **pinned llama.cpp `llama-server`** as a child process, through a new `LlamaCppBackend` that implements the existing `ModelBackend` protocol (`probe`, `chat`, `aclose` in `engine.py`). Nothing changes in `/v1/*`.

- `llama-server` only listens on `127.0.0.1`, on a free port that Core picks, with a random `--api-key`, so other programs can't use it.
- Core sends `/v1/chat/completions` (OpenAI style) with `--jinja` on, so llama.cpp parses Qwen/Hermes-style tool calls natively. `LlamaCppBackend.chat()` turns that answer into the same `ModelReply` that `ollama.py` gives today.
- The runtime is chosen with a setting, `NOVA_CORE_RUNTIME=ollama|llamacpp`. The default stays `ollama` until a Windows run passes. Rollback means switching back, and the old engine folder is kept.
- When the engine or the model is missing, `/v1/status` says `not_ready` with a plain `runtime.problem`. There is no fallback to the cloud or to another model without saying so.

## 2. Engine: llama.cpp

| | |
|---|---|
| Project | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT licence (check the `LICENSE` file of the pinned tag) |
| Newest build seen | `b12939` (3 Dec 2026). The releases page marks it "Pre-release": pin a normal release instead. |
| Windows x64 zips | `bin-win-cpu-x64`, `bin-win-vulkan-x64`, `bin-win-cuda-12.4-x64` (+ `cudart-llama-bin-win-cuda-12.4-x64`), `bin-win-cuda-13.5-x64` (+ cudart 13.5) |
| Tool calls | `llama-server --jinja`. Qwen 2.5 and Hermes 2/3 have native handlers; any other template falls back to "Generic" (shows in the log). Parallel calls are off unless `parallel_tool_calls: true`. |
| Cancel | Closing the HTTP request stops the generation. This matches `/v1/chat/cancel`. |

**GPU choice (RTX 3050 6 GB, CPU fallback):** first try CUDA 12.4, then Vulkan, then CPU, and report the choice in `/v1/status`. **Vulkan** needs no NVIDIA DLLs, so its licensing is simpler. **CUDA** is usually faster but ships NVIDIA's `cudart` DLLs, which needs a check of the CUDA redistribution terms (open item).

## 3. Model

| | Qwen3-4B (main) | Qwen3-1.7B (light) |
|---|---|---|
| Source | [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) (official) | [Qwen/Qwen3-1.7B-GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF) (official) |
| Licence | Apache-2.0 | Apache-2.0 |
| File | `Qwen3-4B-Q4_K_M.gguf`, 2,497,280,256 bytes | `Q8_0` 1.83 GB (official). A Q4 file exists only from other uploaders. |
| SHA-256 | `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` (HF LFS oid) | to look up when pinned |
| Context | 32K native (use `-c 8192` to save memory) | 32K |

- **Settings (Qwen model card, non-thinking):** temperature 0.7, top-p 0.8, top-k 20, min-p 0, presence penalty 1.5 for quantized files. Keep `/no_think`, as the app does today.
- **Memory estimate (to measure):** 4B Q4_K_M = 2.5 GB of weights. The KV cache at 8K tokens is about 1.2 GB in fp16 (36 layers × 8 KV heads × 128 × 2 × 2 bytes ≈ 147 KB per token). That should fit fully in 6 GB VRAM (`-ngl 99`); 16 GB RAM is enough for CPU mode.
- **Speed:** unknown until it runs on Moonly's PC. No numbers are claimed here.
- **1.7B** answers faster, but its tool calling is weaker. Our tool tests must decide, not a guess.

## 4. Packaging plan

1. **Setup (online, one time):** `nova-core setup --engine llamacpp` downloads the pinned llama.cpp zip (GitHub release) and the GGUF (Hugging Face, at a fixed commit), **checks the SHA-256 of both**, and unpacks to `%LOCALAPPDATA%\NovaCore\engine\<tag>\` and `...\models\`. The model can't go inside `Nova-Setup.exe`: it would make the installer 2.5 GB bigger, and a GitHub release asset must be under 2 GB.
2. **Runtime:** Core starts, restarts and stops `llama-server`, and finds the GPU itself.
3. **No manual server start:** the Nova app has to start Core itself. Core needs to become an exe (for example with PyInstaller) that Electron's main process starts. This is separate work and is needed for "no manual start".
4. **Keep existing installs:** Ollama setups keep working; the new runtime is opt-in until it is verified.

## 5. Check on a clean, offline Windows PC (before switching the default)

EN/NL/BG replies; Work/Personal memory kept apart; tool approvals through the app; cancel while answering; a clear message when the model is missing or broken (hash check); time to first word and words per second on GPU and on CPU (`scripts\check.ps1`).

## 6. Later: a Nova LoRA

- QLoRA on Qwen3-4B (or 1.7B) with **our own written examples** of Nova's persona, tool choice, honest refusals and EN/NL/BG. **No private chats or files.** Keep a held-out test set.
- Convert the adapter with llama.cpp's `convert_lora_to_gguf.py` and load it with `llama-server --lora` (a small file next to the model).
- Free compute: Google Colab's free T4 (16 GB) is enough for 4B QLoRA, but it isn't always available. The RTX 3050 6 GB is enough for 1.7B; 4B is tight.
- Ship the adapter only if it beats the base model on the held-out tests.

## 7. Training from scratch

Qwen3 was pretrained on about 36 trillion tokens ([Qwen3 blog](https://qwenlm.github.io/blog/qwen3/)). Doing anything close to that would take thousands of GPU-days and a lot of money. A tiny model trained at home would be far worse than Qwen3-1.7B. Not recommended: a LoRA on Qwen3 is the realistic "Nova's own brain".

## 8. Blockers and open items

- This Linux container has no GPU and no Windows, and it can't download from huggingface.co. Claude can build `LlamaCppBackend` and test it against a fake `llama-server` (plus a real CPU llama.cpp build from GitHub if a small test model can be found), but **the real Qwen run needs Moonly's PC**.
- Check the CUDA `cudart` redistribution terms, or use Vulkan only.
- Packaging Core as an exe and starting it from the app (section 4.3).
- Pin a normal (not pre-release) llama.cpp tag and record its zip hashes.

## Proposed next steps (one PR each)

1. Core: `LlamaCppBackend` + a managed `llama-server` process + `NOVA_CORE_RUNTIME`, tested with a fake server (no default change). **Done in 0.1.2** (`src/nova_core/llamacpp.py`, `tests/test_llamacpp.py`).
2. Core: `nova-core setup --engine llamacpp` with pinned URLs and SHA-256 checks, plus doctor/check.ps1 output for the engine. **Done in 0.1.5** (`src/nova_core/pins.py`, measured and re-checked by `.github/workflows/verify-pins.yml`).
3. Windows run on Moonly's PC (section 5), then decide the default.
4. Core as an exe, started by the Nova app.
