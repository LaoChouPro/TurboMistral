# 🤖 YOUR_AGENTS_README_START_AT_HERE.md

> **Audience:** Autonomous coding and deployment agents tasked with building, tuning, deploying, benchmarking, or adapting **TurboMistral** on a user's machine.
>
> **Core Rule:** Measure the target host **first**, choose the hardware tier mathematically **second**, and never guess VRAM/RAM ceilings or CLI flags. Never commit model weights, `api.key`, `.venv`, `bin/`, `build/`, or KV cache directories to Git.

---

## 1. Mandatory Preflight: Inspect the Target Machine First

Run this single read-only probe before making any deployment plan:

```bash
echo "=== OS & GLIBC ==="
uname -a && ldd --version | head -n 1

echo "=== CPU & AVX2 ==="
lscpu | grep -E "Model name|Architecture|CPU\(s\):|Core\(s\) per socket"
grep -o -m1 'avx2' /proc/cpuinfo || echo "NO_AVX2"

echo "=== RAM & SWAP ==="
free -h
echo "ulimit -l (memlock): $(ulimit -l)"

echo "=== GPU & DRIVER ==="
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version --format=csv

echo "=== CUDA & BUILD TOOLS ==="
nvcc --version 2>&1 | tail -n 2 || echo "NO_NVCC"
cmake --version 2>&1 | head -n 1 || echo "NO_CMAKE"
ninja --version 2>&1 || echo "NO_NINJA"
g++ --version 2>&1 | head -n 1 || echo "NO_GPP"
which uv python3 || true

echo "=== DISK FREE ==="
df -h .
```

### Hard Gate Checklist

| Check | Hard Requirement | Why It Matters |
| --- | --- | --- |
| **GPU Compute Cap** | **`12.0`** (Blackwell desktop, RTX 50-series) or **`12.1`** (DGX Spark / GB10 Arm64) for the primary GPU | Main MXFP4/NVFP4 Tensor Core & TMA kernels target `sm_120`/`sm_121` (`CMakeLists.txt`, `cmake/target_arch.cmake`). Non-Blackwell cards can only act as **secondary peer GPUs** (`-DPEER_ADA=ON` / `-DPEER_AMPERE=ON`). See Section 4. |
| **NVIDIA Driver** | **R580+** | Required by CUDA 13 runtime and Blackwell VMM/TMA paths. |
| **CUDA Toolkit** | **CUDA 13.0+** (including `cuBLAS` / `cublasLt`) | Loaded dynamically at runtime (`cmake/cublas.cmake`). |
| **Build Tools** | `cmake >= 3.30`, `ninja`, `g++ >= 13`, `glibc >= 2.38` | Required by `CMakePresets.json` and C++20 engine code. |
| **Free Disk Space** | **`>= 75 GiB`** on NVMe SSD | Verified `.basalt` pack is `55.15 GiB`, plus up to `12 GiB` warm KV disk cache and build artifacts. |
| **Memlock (`ulimit -l`)** | `unlimited` (or `>= 52 GiB` via `LimitMEMLOCK=infinity`) | Default `64 KiB` / `64 MiB` prevents page-locking RAM experts and conversation cache, causing extra copy overhead and log warnings. |

---

## 2. Verified Reference Deployment (Single RTX 5070 Ti 16GB + 64GB RAM)

This is the exact production baseline verified end-to-end on **Linux x86-64 · Intel Core i5-14600K · 64GB DDR4 (32GB × 2) · Single RTX 5070 Ti (16GB VRAM)**.

### Step 2.1 — Build the Engine

Compile only `mistral5` unless the user asks for other model families (much faster build):

```bash
cmake --preset release -DBASALT_MODELS=mistral5
cmake --build --preset release -j$(nproc)
./bin/basalt doctor
```

If `bin/basalt doctor` reports any missing cuBLAS library, driver mismatch, or Python package, fix that **before** downloading the 55 GiB model.

### Step 2.2 — Download & Verify Weights

```bash
mkdir -p models kv-cache
uv tool run --from huggingface-hub hf download \
  samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt \
  NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt \
  --local-dir models

echo "730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed  models/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt" | sha256sum -c -
```

### Step 2.3 — Why Every Parameter in `configs/mistral5-nano-16gb-1m.example.json` Matters

| Config Field | Value | Engineering Rationale |
| --- | --- | --- |
| `"max-running"` | `4` | 4 simultaneous active decode/prefill slots. At `slots >= 3`, `session.cpp` automatically switches MTP KV to FP8 (saving `496 MiB` VRAM). |
| `"max-context"` | `262144` | 256K per slot (`4 × 256K = 1,048,576` total active context backed by `5.96 GiB` elastic VMM KV pool). |
| `"kv"` | `"fp8"` | Keeps a full 256K conversation to `~1.46 GiB` VRAM (`~5.8 KiB/pos`). Never use `bf16` KV on 16GB VRAM at 4×256K. |
| `"kv-pool"` | `"on"` | Mandatory. Enables CUDA VMM elastic KV pooling (`PooledKv`) + dynamic borrowing from `ExpertTier`. |
| `"spec"` | `4` | Multi-Token Prediction speculative drafting (`3` draft tokens / verify window `4`). Lifts single-stream decode from ~20 tok/s to `35–60 tok/s`. |
| `"expert-cache"` | `"auto"` | Places `512/512` routed experts in RAM (`46.31 GiB`, `0` file spill) and allocates `~8.85 GiB` (`98/512` experts/layer) of lendable hot copies on GPU. |
| `"ram-reserve-mib"` | `1536` | Reserves `1.5 GiB` OS headroom so Linux never thrashes swap when `47.88 GiB` of experts+embeddings sit in RAM. |
| `"checkpoint-pool-mib"` | `256` | Compact checkpoint pool for DeltaProduct + MTP prefix rollback without bloating RAM. |
| `"conversation-cache-slots"` | `4` | Keeps 4 evicted long conversations warm across RAM (`2 GiB`) and NVMe (`12 GiB`) for sub-50ms multi-turn prefix reuse. |
| `"conversation-cache-min-free-mib"` | `1536` | Stops growing RAM conversation cache before host RAM hits swap pressure. |
| `"vision"` | `"dynamic"` | **Must be a string, not `true`.** Keeps only `0.07 GiB` vision globals in RAM; streams 30 ViT layers from `fd` and borrows `~0.85–1.35 GiB` VRAM only during image encoding. |

### Step 2.4 — Launch & Systemd Flags

Always pass these runtime CLI flags (see `configs/systemd/turbomistral.service.example`):

```bash
./bin/basalt serve \
  --config configs/mistral5-nano-16gb-1m.json \
  --api-key-file api.key \
  --health-loading 503 \
  --max-queue 16 \
  --queue-timeout 900
```

- `--api-key-file`: Never put `api-key` inside the JSON config (the parser rejects it).
- `--health-loading 503`: Returns HTTP `503` with JSON `{"status": "loading", "loading": true, "percent": ...}` during the ~20–28 s weight load so reverse proxies/load balancers do not route premature traffic.
- `--max-queue 16 --queue-timeout 900`: Caps burst overload with clean HTTP `429`/`503` while still permitting a 5th request to wait out a worst-case 4×256K cold prefill (~485 s).

### Step 2.5 — Mandatory Post-Deploy Verification Checklist

Before declaring deployment complete, verify **all 7 checks**:

1. **Boot log audit:** Inspect `~/.cache/basalt/<hash>/engine.log` and confirm:
   - `expert homes of 512 per layer: ... RAM 512, file 0` (on 64GB+ RAM hosts)
   - `VRAM expert tier ... 98 of 512 experts per layer` (on 16GB VRAM)
   - `4 sessions (elastic KV): 50 MiB fixed each, 43 MiB shared solo scratch`
   - `images=on` / `vision_mode=dynamic`
2. **Model metadata check:** `GET /v1/models` and `GET /v1/models/<alias>` return `context_length == context_window == max_input_tokens == max_tokens == 262144` and `"image"` in `architecture.input_modalities`.
3. **OpenAI streaming:** `POST /v1/chat/completions` with `"stream": true` yields valid SSE chunks ending with `data: [DONE]`.
4. **Anthropic streaming & error envelope:**
   - Valid `POST /v1/messages` (`"stream": true`) emits `message_start` → `content_block_delta` → `message_stop`.
   - Invalid `POST /v1/messages` (e.g. `max_tokens: -5`) returns HTTP `400` with `{"type": "error", "error": {"type": "invalid_request_error", ...}}`.
   - Bad `x-api-key` returns HTTP `401` with `{"type": "error", "error": {"type": "authentication_error", ...}}`.
5. **Token counting:** `POST /v1/messages/count_tokens` returns HTTP `200` with `{"input_tokens": N}`.
6. **Multimodal vision + VRAM reclaim:** Send a small base64 PNG via `/v1/messages` or `/v1/chat/completions`; verify accurate visual recognition AND confirm `engine.log` shows `VRAM expert tier takes back ... lent` right after image encoding completes.
7. **Concurrent burst test:** Fire 4 simultaneous streaming requests (mixed OpenAI + Anthropic) and verify all 4 complete cleanly with `0` OOM and `0` dropped streams.

---

## 3. Battle-Tested Deployment Experience & Pitfalls (避坑排雷)

Every item below was hit during real 16GB VRAM / 4×256K engineering and stress testing:

1. **Pitfall: `"vision": true` fails config validation.**
   - **Fix:** Always use `"vision": "dynamic"` (string). Also note that monolithic Mistral 5 packs embed vision tensors inline (`mistral5.vision.block_count`); `serve/engine/modelfile.py` detects this automatically without needing a sidecar `mmproj`.
2. **Pitfall: `"api-key"` inside JSON config is rejected.**
   - **Fix:** Pass `--api-key-file /path/to/api.key` on the CLI with `chmod 600`.
3. **Pitfall: `mlock locked 0 of 1635 MiB: the locked-memory limit is 64 MiB`.**
   - **Root cause:** Default Linux `RLIMIT_MEMLOCK` blocks page-locking of RAM expert slabs and conversation KV cache.
   - **Fix:** Set `LimitMEMLOCK=infinity` in systemd or `ulimit -l unlimited` (plus `/etc/security/limits.conf` `memlock unlimited`) before launching.
4. **Pitfall: Cold 4×256K prefill takes ~485 s total and used to trigger false 300 s engine-silence watchdogs.**
   - **Status:** Fixed in `serve/engine/process_control.py` (`slot_progress()` now credits positive `PP` chunk progress). Do **not** revert `process_control.py`, and ensure reverse proxy `read_timeout` is `>= 900s` (or `3600s` for streaming SSE).
5. **Pitfall: Static VRAM budget collapses when 4 slots simultaneously prefill near 256K.**
   - **How TurboMistral prevents OOM:** `PromptPath` (`src/models/mistral5/prompt.cpp`) binary-searches prompt chunk width in 512-row steps and automatically drops staging from 2 buffers (`3.26 GiB`) to 1 buffer (`1.63 GiB`), freeing `1,632 MiB` under heavy KV pressure. If you see slow prefill on the 4th 240K+ slot (`~1,145 tok/s` vs `~3,730–4,046 tok/s` on slot 1), **that is expected graceful degradation**, not a hang!
6. **Pitfall: Desktop compositor or background CUDA processes silently steal 1–2 GiB VRAM.**
   - **Fix:** Check `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`. On a 16GB card, you need `>= 15.5 GiB` free VRAM at startup for the full 4×256K + `98/512` hot expert tier. If another process consumes >1 GiB, reduce `max-running` to `2` or `3`.
7. **Pitfall: Host RAM starvation / swap death spiral on 64GB hosts.**
   - **Fix:** The model needs `47.88 GiB` RAM for `512/512` experts + embeddings + vision globals. Never set `ram-reserve-mib` below `1536` or `conversation-cache-mib` above `2048` on a 64GB host (especially if browsers/IDEs run on the same box). Verify `file 0` in `engine.log`; if `file > 0` appears, free host RAM or lower `conversation-cache-mib`.
8. **Pitfall: First image request takes ~2.4 s (`media_ms ~ 2400`) and logs `VRAM expert tier lends ...`.**
   - **Normal behavior:** Vision layers stream on demand from the `.basalt` file and temporarily borrow `~0.85–1.35 GiB` VRAM from `ExpertTier` so idle RAM stays at `0.07 GiB` and all `512/512` MoE experts stay off disk.
9. **Pitfall: Brief 3–5 s monitoring blip at 98% → 100% of weight load.**
   - **Normal behavior:** During the final second of loading 52 GiB weights + CUDA graph capture, host memory reclaim and driver init can briefly stall `nvidia-smi` or local probes. Monitoring tools should poll `nvidia-smi` asynchronously in a background thread rather than blocking health endpoints.
10. **Pitfall: Running `git add -A` inside a built workspace.**
    - **Fix:** Always stage explicit paths (`git add src/ serve/ configs/`). Never commit `.venv`, `build/`, `bin/`, `models/`, or `kv-cache/`.

---

## 4. Adapting to Non-RTX 5070 Ti Hardware (Decision Matrix & Engineering Paths)

Use this matrix when the target machine is **not** a single RTX 5070 Ti (16GB) + 64GB RAM:

| Hardware Profile | Recommended Strategy | Config / Build Changes | Key Source Files to Inspect / Tune |
| --- | --- | --- | --- |
| **RTX 5080 (16GB) + 64GB RAM** | Drop-in match for 5070 Ti baseline; expect +15–25% higher throughput from faster GDDR7 bandwidth. | Use `configs/mistral5-nano-16gb-1m.example.json` directly. | No code changes needed. |
| **RTX 5090 (32GB) + 64GB–128GB RAM** | Huge GPU hot expert residency (`~230–260 / 512` experts/layer on GPU!). Supports `6–8` concurrent 256K slots with zero 1-buf fallback. | Start from `configs/mistral5-nano-32gb-rtx5090.example.json`; increase `max-running` to `6–8` and `conversation-cache-mib` to `4096–8192` (if 128GB RAM). | `src/models/mistral5/session.cpp` (FP8 MTP threshold `slots >= 3` — optional to keep FP8 for higher concurrency or switch back to BF16 on 32GB), `src/models/mistral5/model.cpp`. |
| **RTX 5070 (12GB) + 64GB RAM** | Tight VRAM (`4.28 GiB` dense + `0.53 GiB` reserve/graphs leaves `~7.2 GiB`). Drop concurrency to preserve hot experts + 1-buf staging headroom (`1.63 GiB`). | Set `"max-running": 2`, `"max-context": 131072` (or `"max-running": 1`, `"max-context": 262144`), keep `"kv": "fp8"`, `"kv-pool": "on"`, `"vision": "dynamic"`. | `src/models/mistral5/model.cpp` (`kKvCushion`, `min_need`), `src/models/mistral5/prompt.cpp` (1-buf staging & chunk binary search). |
| **16GB+ Blackwell + 32GB–48GB RAM** | Cannot hold all `46.31 GiB` of routed experts in RAM; `ExpertTier` automatically spills excess experts to NVMe (`file > 0`). NVMe read speed becomes critical. | Keep `"vision": "dynamic"` (crucial!), shrink `"conversation-cache-mib": 512`, `"checkpoint-pool-mib": 128`, `"ram-reserve-mib": 2048`, `"max-running": 2`. Put `.basalt` pack on PCIe Gen4/Gen5 NVMe. | `src/core/expert_source_homes.cpp`, `src/core/expert_tier_plan.cpp`, `src/core/host_plan.cpp`, `src/core/file_reads.cpp`. |
| **16GB+ Blackwell + 128GB+ RAM** | Zero RAM pressure; expand warm conversation cache dramatically so multi-agent workloads switch between dozens of 256K sessions in milliseconds. | Raise `"conversation-cache-slots": 12`, `"conversation-cache-mib": 16384`, `"checkpoint-pool-mib": 1024`, `"ram-reserve-mib": 4096`. Set `LimitMEMLOCK=infinity`. | `src/core/conversation_memory.cpp`, `src/core/conversation_store.cpp`. |
| **DGX Spark / GB10 Arm64 (`sm_121`, 128GB Unified)** | Unified CPU/GPU memory eliminates discrete PCIe copy ceilings; can host all experts directly on unified memory with high concurrency. | Build natively on Arm64 (`cmake/target_arch.cmake` auto-selects `121`); see `docs/arm64.md`. Increase `max-running` to `6–8` and `max-context: 262144`. | `cmake/target_arch.cmake`, `docs/arm64.md`, `src/models/mistral5/model.cpp`. |
| **Dual GPU: Blackwell Primary + Ada (`sm_89`) or Ampere (`sm_86`/`sm_80`) Secondary** | Use the secondary RTX 4090/4080/3090 as a fast VRAM **peer expert tier** (`--gpu-mode peer`), drastically slashing CPU expert fallbacks! | Configure with `-DPEER_ADA=ON` (for RTX 40-series) or `-DPEER_AMPERE=ON` (for RTX 30-series / A100). Pass both GPU indices in config (`"gpu": "0,1"` / peer mode). | `CMakeLists.txt` (lines 35–36, 80–83), `src/core/peer_experts.cpp`, `src/core/peer_experts_run.cpp`, `src/prefill/peer_share.cpp`, `docs/configuration/examples.md`. |
| **Non-Blackwell-Only Host (e.g., RTX 4090 / 3090 / H100 without a Blackwell card)** | **Honest architectural reality:** TurboMistral's primary Mistral 5 kernels rely on Blackwell `sm_120`/`sm_121` native MXFP4/NVFP4 Tensor Core MMA and TMA instructions. **It will not compile or run as primary GPU on `sm_80`/`sm_86`/`sm_89`/`sm_90` without kernel porting.** | **Do not try to force `-DCMAKE_CUDA_ARCHITECTURES=89` expecting it to compile** — `cmake/target_arch.cmake` explicitly gates primary builds on `12.0`/`12.1`. Either: (1) inform the user a Blackwell primary GPU is required, or (2) if explicitly asked to port kernels, implement Ada/Hopper dequant-to-FP8/BF16 GEMM fallbacks for the files listed on the right. | `cmake/target_arch.cmake`, `src/prefill/moe_fp4.cu`, `src/prefill/moe_fp4_*.cuh`, `src/prefill/moe_mxfp8.cu`, `src/prefill/fp4_dense.cu`, `src/models/mistral5/kernels/ops.cu`, `src/models/mistral5/kernels/sdsa.cu`. |

---

## 5. Exact Codebase Reference Map for Agents

When you need to debug, profile, or customize behavior for a specific machine, jump straight to these exact files:

### C++ / CUDA Inference Engine (`src/models/mistral5/` & `src/core/`)

| What You Want to Inspect or Tune | Exact File(s) | Key Symbols / Concepts |
| --- | --- | --- |
| **Startup VRAM budgeting, `kSessionGraphs`, `SoloScratch` lifecycle, Vision staging init** | `src/models/mistral5/model.hpp`<br>`src/models/mistral5/model.cpp` | `kSessionGraphs` (`32 MiB`), `kKvCushion` (`128 MiB`), `min_need`, `solo_acquire()`, `solo_release()`, `vis_.stage(..., /*stream_layers=*/true)` |
| **Per-slot fixed memory, elastic VMM `PooledKv` allocation, FP8 MTP switch (`slots >= 3`)** | `src/models/mistral5/session.cpp`<br>`src/models/mistral5/session_internal.hpp`<br>`src/models/mistral5/session_mtp.cpp` | `SoloScratch`, `solo_scratch_init()`, `pooled_.set_unmapped(kSessionGraphs)`, MTP KV quantization selection |
| **Dynamic KV growth/trim & `ExpertTier` lend/reclaim hooks** | `src/models/mistral5/session_state.cpp`<br>`src/core/pooled_kv.cpp`<br>`src/core/expert_tier.cpp` | `tier->partial_lend()`, `tier->lend()`, `tier->lend_all()`, no-op reclaim skip, DeltaProduct + MTP checkpoints |
| **Prefill chunk width binary search & adaptive 2-buf / 1-buf staging fallback** | `src/models/mistral5/prompt.hpp`<br>`src/models/mistral5/prompt.cpp` | `stage_bufs_` (2 → 1 fallback saving `1,632 MiB`), 512-row step binary search, skipping decode-only `Work` buffers |
| **Prompt execution & temporary Vision VRAM borrow/reclaim guard** | `src/models/mistral5/session_prompt.cpp` | Scoped RAII `guard` around image encoding borrowing from `tier` and reclaiming immediately |
| **On-demand 30-layer ViT streaming from duplicated `fd`** | `src/models/mistral5/vision.hpp`<br>`src/models/mistral5/vision.cpp`<br>`src/models/mistral5/kernels/vision.cu` | `ImageEncoder::stage(..., stream_layers)`, `0.07 GiB` pinned globals, temporary 2-layer staging buffer |
| **MoE routed expert dispatch (GPU hot cache + CPU doorbell pool)** | `src/models/mistral5/experts.hpp`<br>`src/models/mistral5/experts.cpp`<br>`src/core/expert_tier_ram.cpp` | GPU lookup tables, 9-worker CPU pool doorbell dispatch, promotion policy |
| **Fused MXFP8 Squared-ReLU & MXFP4 MoE Prefill Kernels** | `src/prefill/moe_mxfp8.cu`<br>`src/prefill/moe_fp4.cu`<br>`src/models/mistral5/kernels/kernels_parity.cpp` | Tile-fused ReLU² → MXFP8 quantization, double-precision parity checks |
| **Batch decode & per-step forward execution** | `src/models/mistral5/session_batch.cpp`<br>`src/models/mistral5/session_decode.cpp`<br>`src/models/mistral5/session_forward.cpp` | Multi-slot batched step scheduling & `solo_acquire` coordination |

### Python Dual-Protocol API Server (`serve/`)

| What You Want to Inspect or Tune | Exact File(s) | Key Symbols / Concepts |
| --- | --- | --- |
| **HTTP routing, auth, queue refusal, & Anthropic pre-stream error envelope** | `serve/handler.py` | `_is_anthropic()`, `_error()`, `_authorized()`, `_queue_refused()`, `_starting()`, `do_POST()` |
| **OpenAI, Anthropic, Responses & Vision streaming handlers** | `serve/handler_chat.py`<br>`serve/api/anthropic.py`<br>`serve/api/documents.py` | `_openai()`, `_anthropic()`, `_responses()`, `/v1/messages/count_tokens`, PDF/text extraction |
| **Model metadata reporting (`/v1/models`, `/v1/models/{id}`)** | `serve/service_core.py`<br>`serve/startup.py` | `Service.model_entry()`, `Registry.placeholder()` (`context_length`, `context_window`, `max_input_tokens`, `max_tokens`, `display_name`) |
| **Engine silence / PP-chunk progress watchdog** | `serve/engine/process_control.py` | `slot_progress()` counting positive `PP` chunk progress during long prefills |
| **Inline vision detection & `.basalt` header inspection** | `serve/engine/modelfile.py` | `has_inline_vision` checking `mistral5.vision.block_count` |
| **Config schema validation & CLI options** | `serve/config.py`<br>`serve/cli.py` | `--max-queue`, `--queue-timeout`, `--health-loading`, `--api-key-file`, `"vision": "dynamic"` |

---

## 6. Agent Troubleshooting Quick Lookup

| Symptom | Most Likely Cause | Immediate Diagnostic & Fix |
| --- | --- | --- |
| `prompt path: ... MiB short after N lends` / 400 `context_kv_room` | Active KV + staging exceeded available VRAM (e.g. another app holds VRAM, or 12GB card running 4×256K config). | Check `nvidia-smi` for stray GPU processes; lower `max-running` or `max-context`. |
| Sudden decode drop to `< 5 tok/s` even on 1 short request | Experts spilled to disk (`file > 0`) due to insufficient free host RAM, or swap thrashing. | Check `engine.log` for `file 0` and `free -h`. Free host RAM or lower `conversation-cache-mib`. |
| `HTTP 429` or `HTTP 503` with `Retry-After` | Queue limit hit (`--max-queue 16`) or server still loading weights (`--health-loading 503`). | Check `GET /health` (`percent`, `queue_limits`). Normal backpressure; retry with backoff. |
| Anthropic SDK fails to parse error body | Calling an older unpatched server binary/checkout. | Verify `serve/handler.py` contains `_is_anthropic()` and run `.venv/bin/python -m unittest serve/tests/test_engine_err_status.py`. |
| `basalt doctor` reports missing `cublas` | CUDA 13 toolkit not on `LD_LIBRARY_PATH` or only CUDA 12 installed. | Install CUDA 13 runtime/cuBLAS (`libcublas.so.13`, `libcublasLt.so.13`) and verify `ldconfig`. |
| Vision request rejected as unsupported (`images=off`) | Config omitted `"vision": "dynamic"` or used boolean `true`. | Set `"vision": "dynamic"` in the model entry and restart. |

---

*If you discover a new hardware tier tuning sweet spot or fix an edge case on another GPU architecture, run both `ctest -R "mistral5|moe_mxfp8"` and the `serve/tests/` suite before opening a PR.*
