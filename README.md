<div align="center">

# ⚡ TurboMistral

### **Mistral at the Limits of Hardware.**

*High-performance Mistral inference on consumer hardware, built for long-context workloads and concurrent AI agents.*

<br/>

**Verified on a single RTX 5070 Ti (16GB VRAM + 64GB RAM)**<br/>
**Mistral 5 Nano · 95B MoE · Native MXFP4**<br/>
**`4,308 tok/s Prefill` · `98.8 tok/s Decode (4 Concurrent Requests)`**

<br/>

[![Based on Basalt](https://img.shields.io/badge/Built%20on-Basalt%20(MIT)-F59E0B.svg)](https://github.com/jesdga95/basalt)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA 13+](https://img.shields.io/badge/CUDA-13.0%2B-76B900.svg?logo=nvidia&logoColor=white)](CMakeLists.txt)
[![Architecture](https://img.shields.io/badge/GPU-Blackwell%20sm__120%20%2F%20sm__121-111827.svg)](cmake/target_arch.cmake)
[![Active Context](https://img.shields.io/badge/Active%20Context-4%20%C3%97%20256K%20%3D%201M-0EA5E9.svg)](#architecture--key-innovations)
[![Multimodal](https://img.shields.io/badge/Vision-On--Demand%20Streaming-8B5CF6.svg)](#4-zero-overhead-streaming-multimodal-vision)
[![API](https://img.shields.io/badge/API-OpenAI%20%7C%20Anthropic%20%7C%20Responses-10B981.svg)](#api-usage-examples)

<br/>

**English** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

🤖 **Deploying with an AI Agent?** Point your agent straight to [**`YOUR_AGENTS_README_START_AT_HERE.md`**](YOUR_AGENTS_README_START_AT_HERE.md) for preflight hardware probes, non-5070 Ti adaptation playbooks, and battle-tested pitfall avoidance.

</div>

> [!IMPORTANT]
> ### 🙏 Acknowledgments & Upstream Notice
>
> **TurboMistral is NOT built from scratch.** It is a specialized optimization fork built on top of **[Basalt](https://github.com/jesdga95/basalt)** (MIT License, created by **Jesús Gulfo** and contributors), incorporating upstream Mistral 5 draft support ([PR #3023](https://github.com/jesdga95/basalt/pull/3023)) and community kernel work (including fused MXFP8 squared-ReLU prefill kernels & top-k scratch reuse by **James Zhao / Noir-Lime**), as well as the open-source foundations Basalt builds upon ([Strata](https://github.com/Niko1221/Strata), [Infernix](https://github.com/Wallawalla47/Infernix), [NInfer](https://github.com/Neroued/ninfer), and [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)).
>
> **What upstream Basalt provides:** the entire core Blackwell CUDA/PTX inference runtime, `.basalt` pack format, tiered GPU/RAM MoE architecture, base Mistral 5 kernels, and dual-protocol server framework.
>
> **What TurboMistral specifically optimizes on top:** pushing Mistral 5 Nano 95B MXFP4 to **4 × 256K (1M) simultaneous active context + multimodal vision on a single 16GB GPU** via elastic VMM `PooledKv` & lend/reclaim wiring, binary-search prompt chunk sizing + adaptive 2-buf/1-buf `PromptPath` staging, shared `SoloScratch` + FP8 MTP KV compression, zero-overhead on-demand 30-layer streaming vision, prompt-chunk progress watchdog, inline vision detection, and complete OpenAI/Anthropic context & error-envelope compliance.
>
> Full credit belongs to the Basalt authors and open-source community. Please star and support **[jesdga95/basalt](https://github.com/jesdga95/basalt)**!

---

## Overview

Running a **95.2B-parameter Mixture-of-Experts model (Mistral 5 Nano, 6.7B active, 512 routed experts/layer)** at **four simultaneous 256K-token contexts (1,048,576 active tokens)** with **speculative Multi-Token Prediction (MTP)** and **native multimodal vision** usually demands multi-GPU datacenter hardware.

**TurboMistral** pushes a single **16GB NVIDIA RTX 5070 Ti + 64GB DDR4 Linux** machine to its physical ceiling. Built upon the [Basalt](https://github.com/jesdga95/basalt) native CUDA/Blackwell engine, TurboMistral introduces an **elastic VMM KV pool**, **adaptive single/double-buffer prompt staging**, **shared solo decode scratch**, **FP8 MTP KV compression**, **zero-overhead on-demand streaming vision**, and a **production-hardened OpenAI + Anthropic streaming server**—achieving **zero disk spill for all 512/512 experts per layer**, **zero OOM under 971K simultaneous active tokens**, and **4-way concurrent agent throughput**.

---

## Architecture & Key Innovations

```mermaid
flowchart LR
    subgraph Clients["AI Agents & Applications"]
        OAI["OpenAI API<br/>/v1/chat/completions<br/>/v1/responses"]
        ANT["Anthropic API<br/>/v1/messages<br/>/v1/messages/count_tokens"]
        MOD["Models & Health<br/>/v1/models · /health"]
    end

    subgraph Server["Hardened Dual-Protocol Server (serve/)"]
        Q["Queue Guard<br/>--max-queue 16 · --queue-timeout 900<br/>PP-Progress Watchdog"]
    end

    subgraph GPU["Single RTX 5070 Ti · 16GB VRAM (sm_120)"]
        DENSE["Dense Weights & Attention<br/>4.28 GiB"]
        SCRATCH["Fixed 4×50 MiB + Shared SoloScratch 43 MiB<br/>Batch Scratch 15 MiB · FP8 MTP KV"]
        KV["Elastic VMM KV Pool<br/>Up to 5.96 GiB (1,077,526 pos)<br/>4 × 256K Active Slots"]
        HOT["Lendable GPU Expert Cache<br/>Up to 8.85 GiB (98 / 512 experts/layer)"]
        STAGE["Adaptive PromptPath Staging<br/>2-buf (3.26 GiB) ⇄ 1-buf (1.63 GiB)"]
        KV <-->|"Dynamic Borrow / Reclaim"| HOT
        STAGE -.->|"Temporary Borrow"| HOT
    end

    subgraph RAM["Host System RAM · 64GB DDR4"]
        EXPERTS["All 512 / 512 Routed MXFP4 Experts<br/>46.31 GiB + 1.50 GiB Embedding<br/>0 File Spill · 9 CPU Pool Workers"]
        CVCACHE["4-Slot Conversation KV Cache<br/>2 GiB RAM Tier"]
        VGLOB["Vision Globals Only<br/>0.07 GiB Pinned RAM"]
    end

    subgraph NVME["NVMe Storage"]
        PACK["Native MXFP4 .basalt Pack (55.15 GiB)<br/>On-Demand 30-Layer ViT Stream (dup fd)"]
        DISKKV["Warm Conversation KV Overflow<br/>Up to 12 GiB Disk Tier"]
    end

    OAI & ANT & MOD --> Q --> GPU
    EXPERTS <-->|"Doorbell Dispatch + Cache Promotion"| HOT
    CVCACHE <-->|"Sub-50ms Evict / Restore"| KV
    CVCACHE <--> DISKKV
    PACK -.->|"2-Layer Pinned Stream (Vision Only)"| VGLOB
    VGLOB -.->|"Dynamic ~0.85–1.35 GiB Borrow"| HOT
```

### 1. Elastic VMM KV Pool (`4 × 256K = 1M Active Context`) + Lendable Expert Cache
- Instead of statically reserving 6+ GiB of dead VRAM for 4 idle 256K slots, `PooledKv` allocates KV pages elastically through CUDA Virtual Memory Management (`cuMem*`) and dynamically borrows physical VRAM from the hot GPU `ExpertTier` (`98 / 512` experts/layer when idle).
- As active conversations finish or migrate into the 4-slot RAM/disk conversation cache, freed VRAM pages are automatically returned to the hot expert cache—restoring full single-stream decode speed immediately.
- **Key code:** [`src/models/mistral5/session.cpp`](src/models/mistral5/session.cpp), [`src/models/mistral5/session_state.cpp`](src/models/mistral5/session_state.cpp), [`src/models/mistral5/model.cpp`](src/models/mistral5/model.cpp), [`src/core/pooled_kv.cpp`](src/core/pooled_kv.cpp), [`src/core/expert_tier.cpp`](src/core/expert_tier.cpp).

### 2. Adaptive 2-Buffer / 1-Buffer Prompt Staging & Binary-Search Chunk Width
- During long-context prefill, `PromptPath` binary-searches the widest safe prompt chunk width (in 512-row steps) and omits decode-only scratch allocations (`xq`, `exq`, `ex_*`).
- When all 4 slots are deeply filled and VRAM tightens, staging automatically falls back from double-buffered (`3.26 GiB`) to single-buffered (`1.63 GiB`), reclaiming **1,632 MiB VRAM** on the fly so a 4th simultaneous 256K prefill completes cleanly instead of OOMing.
- **Key code:** [`src/models/mistral5/prompt.cpp`](src/models/mistral5/prompt.cpp), [`src/models/mistral5/prompt.hpp`](src/models/mistral5/prompt.hpp).

### 3. Fused MXFP8 Squared-ReLU Prefill Kernels, Shared `SoloScratch` & FP8 MTP KV
- Prefill MoE up-projection fuses squared-ReLU activation and MXFP8 quantization directly from the output tile, eliminating redundant intermediate memory traffic (verified against double-precision host reference tests).
- Per-slot solo decode scratch and speculative draft device buffers are consolidated into a single shared `SoloScratch` (`43 MiB`) coordinated via GPU event synchronization (`solo_acquire` / `solo_release`), `kSessionGraphs` is tightened to `32 MiB`, and MTP KV automatically switches to **FP8** for `slots >= 3`—saving **496 MiB** and cutting fixed per-slot footprint from `93 MiB` down to `50 MiB`.
- **Key code:** [`src/prefill/moe_mxfp8.cu`](src/prefill/moe_mxfp8.cu), [`src/models/mistral5/kernels/ops.cu`](src/models/mistral5/kernels/ops.cu), [`src/models/mistral5/kernels/sdsa.cu`](src/models/mistral5/kernels/sdsa.cu), [`src/models/mistral5/session_mtp.cpp`](src/models/mistral5/session_mtp.cpp), [`src/models/mistral5/session_internal.hpp`](src/models/mistral5/session_internal.hpp).

### 4. Zero-Overhead Streaming Multimodal Vision
- Naive multimodal serving pins gigabytes of ViT weights permanently in RAM/VRAM, forcing MoE experts to spill to disk on a 64GB host.
- TurboMistral keeps only **`0.07 GiB`** of vision globals resident in pinned RAM. When an image arrives, the 30 ViT blocks stream on demand from a duplicated file descriptor through a temporary 2-layer pinned staging buffer, dynamically borrowing `~0.85–1.35 GiB` of VRAM from `ExpertTier` only for the ~2.4 s image encode pass and immediately returning every megabyte afterward.
- Result: **512/512 MoE experts remain 100% RAM-resident (`0` file spill)** and **98/512 hot experts/layer remain on GPU** with full multimodal vision enabled (`"vision": "dynamic"`).
- **Key code:** [`src/models/mistral5/vision.cpp`](src/models/mistral5/vision.cpp), [`src/models/mistral5/vision.hpp`](src/models/mistral5/vision.hpp), [`src/models/mistral5/session_prompt.cpp`](src/models/mistral5/session_prompt.cpp), [`src/models/mistral5/kernels/vision.cu`](src/models/mistral5/kernels/vision.cu).

### 5. Production Dual-Protocol Server (OpenAI + Anthropic + Responses)
- Full SSE streaming across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, plus `/v1/messages/count_tokens`, tool calling, structured outputs, PDF/text documents, and automatic KV prefix cache hit reporting (`cached_tokens` / `cache_read_input_tokens`).
- **Hardening fixes included:**
  - **Prompt-chunk progress watchdog** ([`serve/engine/process_control.py`](serve/engine/process_control.py)): counts positive `PP` chunk progress so multi-minute 4×256K prefills never trigger false engine-silence restarts.
  - **Inline Mistral 5 vision discovery** ([`serve/engine/modelfile.py`](serve/engine/modelfile.py)): detects `mistral5.vision.block_count` in monolithic `.basalt` packs for `--vision dynamic`.
  - **Complete model context metadata** ([`serve/service_core.py`](serve/service_core.py), [`serve/startup.py`](serve/startup.py)): exposes `context_length`, `context_window`, `max_input_tokens`, `max_tokens`, and `display_name` on `/v1/models` and `/v1/models/{id}`.
  - **Standard Anthropic error envelope** ([`serve/handler.py`](serve/handler.py)): wraps all pre-stream 400/401/409/500/503 responses on `/v1/messages` and `/v1/messages/count_tokens` in `{"type": "error", "error": {...}}`.
  - **Queue guard & loading probes**: supports `--max-queue 16 --queue-timeout 900 --health-loading 503`.

---

## Verified Hardware & Model Weights

> **No model weights are included in this repository.** Download the verified pack directly from Hugging Face.

### Verified Reference Machine

| Component | Specification |
| --- | --- |
| **OS** | Linux x86-64 (Ubuntu, glibc 2.38+, CUDA 13+, NVIDIA R580+ driver) |
| **GPU** | 1 × NVIDIA GeForce RTX 5070 Ti (Blackwell `sm_120`, **16 GB VRAM**) |
| **CPU** | Intel Core i5-14600K (20 logical threads, AVX2) |
| **System RAM** | **64 GB DDR4** (32 GB × 2) |
| **Storage** | NVMe SSD (holds 55.15 GiB `.basalt` pack + 12 GiB warm KV overflow) |

### Verified Weight Package

| Field | Value |
| --- | --- |
| **Hugging Face Repo** | [`samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt`](https://huggingface.co/samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt) |
| **Verified File** | `NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt` (`55.15 GiB` / `59,214,119,861 B`) |
| **SHA-256** | `730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed` |
| **Upstream Base Model** | [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) (Mistral 5 Nano 95.2B-A7B, directional ablation) |
| **Precision & Extras** | Native MXFP4 routed experts + MTP speculative drafter + inline ViT vision encoder |

Standard official Mistral 5 Nano `.basalt` MXFP4 packs built with the same `mistral5` pack layout are supported identically.

---

## Verified Benchmarks & Memory Map

All measurements below were recorded on the single **Linux · 32GB × 2 DDR4 + RTX 5070 Ti (16GB)** reference machine with `configs/mistral5-nano-16gb-1m.example.json`:

### Measured Performance Highlights

| Workload | Configuration | Measured Result | Notes |
| --- | --- | --- | --- |
| **Peak Prompt Prefill** | Single / long-context prefill | **Up to `4,308 tok/s`** | `3,730–4,046 tok/s` sustained over 239K tokens |
| **4-Way Concurrent Decode** | 4 simultaneous active agent requests | **`98.8 tok/s` sustained** (`111–121 tok/s` burst) | FP8 KV + dynamic hot expert cache (`65–69%` GPU hit rate) |
| **Single-Stream Decode (MTP)** | 1 active slot (`spec=4`, warm cache) | **`35–60 tok/s`** | `69–100%` MTP draft acceptance (`dl = 2.0–2.9`) |
| **4 × ~244K Simultaneous Stress Test** | **971,557 simultaneous unshared active tokens** across 4 slots | **0 OOM · `8/8` verbatim needle recall** | Prefill `3,730 / 2,459 / 2,254 / 1,145 tok/s`; 4-way decode `37–48 tok/s` at 971K; `34/98` hot experts/layer retained on GPU |
| **Multimodal Vision (Dynamic)** | 30-layer ViT on-demand stream | **`~2.4 s` cold encode**, `0.07 GiB` idle RAM | Borrows `~0.85–1.35 GiB` VRAM during image encode only, then reclaims |
| **Cold Weight Load** | 52.0 GiB active weights into VRAM + RAM | **`~20–28 s`** | `512/512` experts/layer in RAM (`0` file spill) |

### Exact 16GB VRAM & 64GB RAM Budget (4 × 256K + Vision)

| Tier | Allocation | Size | Behavior |
| --- | --- | ---: | --- |
| **GPU VRAM (16 GB)** | Dense weights & attention layers | `4.28 GiB` | Permanently resident |
| **GPU VRAM (16 GB)** | 4 × fixed session state (`50 MiB × 4`) + shared `SoloScratch` (`43 MiB`) + batch scratch (`15 MiB`) | `0.25 GiB` | Permanently resident |
| **GPU VRAM (16 GB)** | Lendable GPU hot expert cache (`98 / 512` experts/layer) | `8.85 GiB` | Dynamically lends to KV pool, `PromptPath`, and Vision; reclaims on idle |
| **GPU VRAM (16 GB)** | Elastic VMM KV pool (`4 × 256K`, `1,077,526` max positions, FP8 KV + FP8 MTP) | `0 → 5.96 GiB` | Grows on demand (`~1.46 GiB` per full 256K slot) |
| **GPU VRAM (16 GB)** | CUDA graphs (`32 MiB`) + safety reserve (`512 MiB`) | `0.53 GiB` | Prevents driver/allocator OOM spikes |
| **System RAM (64 GB)** | All `512 / 512` MXFP4 routed experts (`46.31 GiB`) + embeddings (`1.50 GiB`) + vision globals (`0.07 GiB`) | `47.88 GiB` | 100% RAM-resident, `0` file spill |
| **System RAM (64 GB)** | 4-slot conversation KV cache (`2.0 GiB`) + checkpoints (`0.25 GiB`) + OS reserve (`1.5 GiB`) | `3.75 GiB` | Sub-50ms slot evict/restore |

---

## Quick Start

### 1. Prerequisites
- **GPU:** NVIDIA Blackwell GPU (`sm_120` on desktop RTX 50-series x86-64, or `sm_121` on DGX Spark / GB10 Arm64)
- **Driver & CUDA:** NVIDIA R580+ driver and **CUDA 13.0+** toolkit (including cuBLAS)
- **Build Tools:** Linux x86-64 (AVX2), CMake 3.30+, Ninja, GCC 13+ (or Visual Studio 2022+ on Windows)
- **Memory:** 64 GB system RAM recommended for 100% RAM-resident `512/512` experts (see [`YOUR_AGENTS_README_START_AT_HERE.md`](YOUR_AGENTS_README_START_AT_HERE.md) for other RAM/VRAM tiers)

### 2. Clone & Build

Build **Mistral 5 Nano only** (fastest compilation):

```bash
git clone https://github.com/LaoChouPro/TurboMistral.git
cd TurboMistral

cmake --preset release -DBASALT_MODELS=mistral5
cmake --build --preset release -j$(nproc)
```

Or build the full multi-model suite + Python server `.venv`:

```bash
cmake --workflow --preset release
```

Verify driver, CUDA, cuBLAS, and Python runtime:

```bash
./bin/basalt doctor
```

### 3. Download Verified Weights

```bash
mkdir -p models kv-cache
uv tool run --from huggingface-hub hf download \
  samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt \
  NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt \
  --local-dir models

# Verify integrity
echo "730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed  models/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt" | sha256sum -c -
```

### 4. Configure & Launch

Copy the verified 16GB / 4×256K (1M) config and create an API key:

```bash
cp configs/mistral5-nano-16gb-1m.example.json configs/mistral5-nano-16gb-1m.json
openssl rand -hex 24 > api.key && chmod 600 api.key

# Recommended: allow page-locking for RAM experts & KV cache
ulimit -l unlimited

./bin/basalt serve \
  --config configs/mistral5-nano-16gb-1m.json \
  --api-key-file api.key \
  --health-loading 503 \
  --max-queue 16 \
  --queue-timeout 900
```

For systemd production deployment (with `LimitMEMLOCK=infinity`), see [`configs/systemd/turbomistral.service.example`](configs/systemd/turbomistral.service.example).

---

## API Usage Examples

### OpenAI-Compatible Streaming (`/v1/chat/completions`)

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $(cat api.key)" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano-mxfp4",
    "stream": true,
    "max_tokens": 512,
    "messages": [
      {"role": "user", "content": "Write a lock-free ring buffer in C++20."}
    ]
  }'
```

### Anthropic-Compatible Streaming (`/v1/messages`) & Token Counting

```bash
# Count tokens (supports system prompts, tools, images, and documents)
curl -s http://127.0.0.1:8080/v1/messages/count_tokens \
  -H "x-api-key: $(cat api.key)" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano-mxfp4",
    "messages": [{"role": "user", "content": "Explain CUDA VMM elastic KV pooling."}]
  }'

# Stream response
curl -N http://127.0.0.1:8080/v1/messages \
  -H "x-api-key: $(cat api.key)" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano-mxfp4",
    "max_tokens": 512,
    "stream": true,
    "messages": [{"role": "user", "content": "Explain CUDA VMM elastic KV pooling."}]
  }'
```

### Multimodal Vision (Anthropic or OpenAI Format)

```bash
IMG_B64=$(base64 -w 0 sample.png)
curl -N http://127.0.0.1:8080/v1/messages \
  -H "x-api-key: $(cat api.key)" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"mistral-5-nano-mxfp4\",
    \"max_tokens\": 256,
    \"stream\": true,
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image\", \"source\": {\"type\": \"base64\", \"media_type\": \"image/png\", \"data\": \"${IMG_B64}\"}},
        {\"type\": \"text\", \"text\": \"Describe this image concisely.\"}
      ]
    }]
  }"
```

### Inspect Model Capabilities & Context Window

```bash
curl -s http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer $(cat api.key)" | jq '.data[0] | {id, display_name, context_length, context_window, max_input_tokens, max_tokens, architecture}'
```

---

## Testing & Verification

Build and run C++ / CUDA kernel parity & vision tests:

```bash
cmake --preset release -DBASALT_MODELS=mistral5 -DBUILD_TESTING=ON
cmake --build --preset release --target mistral5_vision_test moe_mxfp8_relu2_test mistral5_kernels_parity -j$(nproc)
ctest --test-dir build -R "mistral5|moe_mxfp8" --output-on-failure
```

Run the Python API server unit tests:

```bash
.venv/bin/python -m unittest \
  serve/tests/test_engine_err_status.py \
  serve/tests/test_startup.py \
  serve/tests/test_model_name.py \
  serve/tests/test_progress_watchdog.py \
  serve/tests/test_modelfile.py \
  serve/tests/test_queue_keepalive.py \
  serve/tests/test_router.py
```

---

## Codebase Map

| Subsystem | Key Source Files |
| --- | --- |
| **Mistral 5 Model, Placement & Vision Wiring** | [`src/models/mistral5/model.cpp`](src/models/mistral5/model.cpp), [`src/models/mistral5/model.hpp`](src/models/mistral5/model.hpp) |
| **Elastic VMM KV Pool & Lend/Reclaim** | [`src/models/mistral5/session.cpp`](src/models/mistral5/session.cpp), [`src/models/mistral5/session_state.cpp`](src/models/mistral5/session_state.cpp), [`src/core/pooled_kv.cpp`](src/core/pooled_kv.cpp), [`src/core/expert_tier.cpp`](src/core/expert_tier.cpp) |
| **Adaptive 1/2-Buf PromptPath Staging** | [`src/models/mistral5/prompt.cpp`](src/models/mistral5/prompt.cpp), [`src/models/mistral5/prompt.hpp`](src/models/mistral5/prompt.hpp), [`src/models/mistral5/session_prompt.cpp`](src/models/mistral5/session_prompt.cpp) |
| **Shared `SoloScratch`, Batch Decode & FP8 MTP** | [`src/models/mistral5/session_internal.hpp`](src/models/mistral5/session_internal.hpp), [`src/models/mistral5/session_forward.cpp`](src/models/mistral5/session_forward.cpp), [`src/models/mistral5/session_mtp.cpp`](src/models/mistral5/session_mtp.cpp), [`src/models/mistral5/session_batch.cpp`](src/models/mistral5/session_batch.cpp) |
| **On-Demand Streaming Vision Encoder** | [`src/models/mistral5/vision.cpp`](src/models/mistral5/vision.cpp), [`src/models/mistral5/vision.hpp`](src/models/mistral5/vision.hpp), [`src/models/mistral5/kernels/vision.cu`](src/models/mistral5/kernels/vision.cu) |
| **Blackwell MXFP4 / MXFP8 & SDSA Kernels** | [`src/prefill/moe_mxfp8.cu`](src/prefill/moe_mxfp8.cu), [`src/prefill/moe_fp4.cu`](src/prefill/moe_fp4.cu), [`src/models/mistral5/kernels/ops.cu`](src/models/mistral5/kernels/ops.cu), [`src/models/mistral5/kernels/sdsa.cu`](src/models/mistral5/kernels/sdsa.cu) |
| **Dual-Protocol API & Watchdog** | [`serve/handler.py`](serve/handler.py), [`serve/handler_chat.py`](serve/handler_chat.py), [`serve/service_core.py`](serve/service_core.py), [`serve/engine/process_control.py`](serve/engine/process_control.py), [`serve/engine/modelfile.py`](serve/engine/modelfile.py) |

---

## Credits & Upstream Attribution

TurboMistral stands on the shoulders of extraordinary open-source inference engineering:

- **[Basalt](https://github.com/jesdga95/basalt)** by Jesús Gulfo and contributors (MIT License) — the foundational Blackwell native inference engine, tiered MoE expert architecture, and Mistral 5 draft support.
- **[Strata](https://github.com/Niko1221/Strata)** (MIT), **[Infernix](https://github.com/Wallawalla47/Infernix)** (Apache-2.0), **[NInfer](https://github.com/Neroued/ninfer)** (Apache-2.0), and **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) — see [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES).
- **[OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)** and **[samurai-hps](https://huggingface.co/samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt)** for the verified Mistral 5 Nano MXFP4+MTP weight pack.

## License

Released under the **MIT License**. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES) for details.
