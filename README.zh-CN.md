<div align="center">

# ⚡ TurboMistral

### **Mistral at the Limits of Hardware.**

*面向消费级硬件打造的极致 Mistral 推理引擎，专为超长上下文与多路并发 AI Agent 场景而生。*

<br/>

**已在单张 RTX 5070 Ti（16GB 显存 + 64GB 内存）上完整实测验证**<br/>
**Mistral 5 Nano · 95B MoE · 原生 MXFP4**<br/>
**`4,308 tok/s Prefill` · `98.8 tok/s Decode (4 路并发)`**

<br/>

[![基于 Basalt](https://img.shields.io/badge/Built%20on-Basalt%20(MIT)-F59E0B.svg)](https://github.com/jesdga95/basalt)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA 13+](https://img.shields.io/badge/CUDA-13.0%2B-76B900.svg?logo=nvidia&logoColor=white)](CMakeLists.txt)
[![Architecture](https://img.shields.io/badge/GPU-Blackwell%20sm__120%20%2F%20sm__121-111827.svg)](cmake/target_arch.cmake)
[![Active Context](https://img.shields.io/badge/活跃上下文-4%20%C3%97%20256K%20%3D%201M-0EA5E9.svg)](#核心架构与极限优化)
[![Multimodal](https://img.shields.io/badge/多模态视觉-按需流式编码-8B5CF6.svg)](#4-零常驻开销的按需流式多模态视觉)
[![API](https://img.shields.io/badge/接口协议-OpenAI%20%7C%20Anthropic%20%7C%20Responses-10B981.svg)](#api-调用示例)

<br/>

[English](README.md) · **简体中文** · [日本語](README.ja.md)

🤖 **如果你正在让 AI Agent 帮你自动部署？** 请直接让 Agent 阅读 [**`YOUR_AGENTS_README_START_AT_HERE.md`**](YOUR_AGENTS_README_START_AT_HERE.md)，内含完整的硬件前置检测清单、非 5070 Ti 显卡适配方案、源码导览和一线排雷指南。

</div>

> [!IMPORTANT]
> ### 🙏 特别鸣谢与上游说明
>
> **TurboMistral 并非从零自研项目。** 本项目是基于优秀开源项目 **[Basalt](https://github.com/jesdga95/basalt)**（MIT 协议，由 **Jesús Gulfo** 及全体社区贡献者打造）所做的针对性工程优化分支，同时整合了上游 Mistral 5 实验分支（[PR #3023](https://github.com/jesdga95/basalt/pull/3023)）与社区算子贡献（包括 **James Zhao / Noir-Lime** 的融合 MXFP8 Squared-ReLU 预填充算子与 Top-K 缓冲复用等工作），以及 Basalt 所依托的一系列底层开源项目（[Strata](https://github.com/Niko1221/Strata)、[Infernix](https://github.com/Wallawalla47/Infernix)、[NInfer](https://github.com/Neroued/ninfer)、[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)）。
>
> **上游 Basalt 提供的核心基础：** 完整的 Blackwell CUDA/PTX 推理引擎本体、`.basalt` 权重封装格式、显存/内存分级 MoE 调度框架、Mistral 5 基础算子与双协议服务端架构。
>
> **TurboMistral 在此之上所做的具体实现优化：** 面向单张 16GB 消费级显卡极限压榨 Mistral 5 Nano 95B MXFP4，实现了 **4 × 256K（1M）弹性 VMM KV 池与热点专家动态借还**、**二分分块宽度搜索 + 自适应双/单缓冲 `PromptPath` 暂存降级**、**跨槽位共享 `SoloScratch` 与 FP8 MTP 缓存压缩**、**仅占 0.07 GiB 内存的 30 层 ViT 按需流式多模态视觉**，以及 **Prefill 分块进度看门狗、内联视觉自动识别、模型上下文完整元数据与标准 Anthropic 错误格式加固**。
>
> 衷心感谢 Basalt 作者与社区贡献者的杰出工作，也欢迎大家去支持并 Star 上游仓库 **[jesdga95/basalt](https://github.com/jesdga95/basalt)**！

---

## 项目简介

要在一台机器上同时跑起 **95.2B 参数量混合专家模型（Mistral 5 Nano，激活 6.7B，每层 512 个路由专家）**，并同时支持 **4 路并发 × 256K 上下文（总计 1,048,576 活跃 Token）**、**多 Token 投机解码（MTP）** 以及 **原生多模态图像理解**，传统方案往往需要多卡数据中心服务器。

**TurboMistral** 将单张 **16GB 消费级 RTX 5070 Ti + 64GB DDR4 内存的 Linux 主机**压榨到了硬件物理极限。项目基于 [Basalt](https://github.com/jesdga95/basalt) 原生 CUDA/Blackwell 推理引擎深度改造，引入了 **CUDA VMM 弹性 KV 内存池**、**自适应双缓冲/单缓冲 Prefill 暂存回退**、**跨槽位共享 `SoloScratch`**、**FP8 MTP 投机缓存压缩**、**零常驻开销的按需流式视觉编码器**，以及 **生产级 OpenAI + Anthropic 双协议流式服务端**——最终在单张 16GB 显卡上实现了 **512/512 专家 100% 内存常驻（零磁盘换出）**、**971K 并发活跃上下文零 OOM** 以及 **满血 4 路并发 Agent 吞吐**。

---

## 核心架构与极限优化

```mermaid
flowchart LR
    subgraph Clients["AI Agent 与业务应用"]
        OAI["OpenAI 协议<br/>/v1/chat/completions<br/>/v1/responses"]
        ANT["Anthropic 协议<br/>/v1/messages<br/>/v1/messages/count_tokens"]
        MOD["元数据与健康检查<br/>/v1/models · /health"]
    end

    subgraph Server["生产加固双协议服务端 (serve/)"]
        Q["排队保护 (--max-queue 16 · --queue-timeout 900)<br/>Prefill 分块进度看门狗"]
    end

    subgraph GPU["单张 RTX 5070 Ti · 16GB 显存 (sm_120)"]
        DENSE["稠密权重与注意力层<br/>4.28 GiB"]
        SCRATCH["4×50 MiB 固定状态 + 共享 SoloScratch 43 MiB<br/>批处理缓冲 15 MiB · FP8 MTP 缓存"]
        KV["弹性 VMM KV 池<br/>最高 5.96 GiB (1,077,526 槽位)<br/>4 路 × 256K 活跃上下文"]
        HOT["可借出显卡热点专家缓存<br/>最高 8.85 GiB (每层 98 / 512 专家)"]
        STAGE["自适应 PromptPath 暂存<br/>双缓冲 (3.26 GiB) ⇄ 单缓冲 (1.63 GiB)"]
        KV <-->|"动态借出 / 自动回收"| HOT
        STAGE -.->|"长提示词临时借用"| HOT
    end

    subgraph RAM["主机内存 · 64GB DDR4"]
        EXPERTS["全量 512 / 512 路由 MXFP4 专家<br/>46.31 GiB + 1.50 GiB 词表嵌入<br/>0 磁盘换出 · 9 核 CPU 并行池"]
        CVCACHE["4 槽位会话 KV 缓存<br/>2 GiB 内存热层"]
        VGLOB["视觉全局权重常驻<br/>仅 0.07 GiB 锁页内存"]
    end

    subgraph NVME["NVMe 固态存储"]
        PACK["原生 MXFP4 .basalt 权重包 (55.15 GiB)<br/>30 层 ViT 按需流式读取 (dup fd)"]
        DISKKV["会话 KV 温层落盘<br/>最高 12 GiB 磁盘缓存"]
    end

    OAI & ANT & MOD --> Q --> GPU
    EXPERTS <-->|"Doorbell 调度 + 热点晋升"| HOT
    CVCACHE <-->|"50ms 内换入 / 换出"| KV
    CVCACHE <--> DISKKV
    PACK -.->|"双层锁页临时流 (仅识图时)"| VGLOB
    VGLOB -.->|"临时借用 ~0.85–1.35 GiB"| HOT
```

### 1. 弹性 VMM KV 内存池（`4 × 256K = 1M`）+ 可借出热点专家缓存
- 摒弃传统引擎为 4 个空闲 256K 槽位静态预占 6+ GiB 死显存的做法，`PooledKv` 通过 CUDA 虚拟内存管理（`cuMem*`）按需映射物理显存，在上下文增长时动态向显存热点专家缓存（`ExpertTier`，空闲时每层驻留 `98 / 512` 个热点专家）借用显存。
- 当长对话结束或自动迁出到 4 槽位内存/磁盘会话缓存后，释放的显存会立即归还给热点专家缓存，单路推理速度瞬间满血恢复。
- **核心代码：** [`src/models/mistral5/session.cpp`](src/models/mistral5/session.cpp)、[`src/models/mistral5/session_state.cpp`](src/models/mistral5/session_state.cpp)、[`src/models/mistral5/model.cpp`](src/models/mistral5/model.cpp)、[`src/core/pooled_kv.cpp`](src/core/pooled_kv.cpp)、[`src/core/expert_tier.cpp`](src/core/expert_tier.cpp)。

### 2. 自适应双缓冲 / 单缓冲 Prefill 暂存 + 二分分块宽度搜索
- 在长上下文 Prefill 阶段，`PromptPath` 以 512 行为步长二分查找当前剩余显存允许的最大分块宽度，并跳过 Prefill 路径不需要的解码专属缓冲（`xq`、`exq`、`ex_*`）。
- 当 4 路并发同时逼近 256K、显存高度吃紧时，暂存缓冲自动从双缓冲（`3.26 GiB`）优雅降级为单缓冲（`1.63 GiB`），实时腾出 **1,632 MiB 显存**，确保第 4 路 256K 长文本稳定完成预填充而绝不 OOM。
- **核心代码：** [`src/models/mistral5/prompt.cpp`](src/models/mistral5/prompt.cpp)、[`src/models/mistral5/prompt.hpp`](src/models/mistral5/prompt.hpp)。

### 3. 融合 MXFP8 Squared-ReLU 算子、共享 `SoloScratch` 与 FP8 MTP 缓存
- Prefill 阶段的 MoE 上投影算子直接从计算 Tile 融合输出 Squared-ReLU 激活与 MXFP8 量化平面，消除冗余中间显存读写（已通过双精度主机参考算子一致性校验）。
- 将各并发槽位原本独立的单路解码与投机草稿缓冲合并为全局共享的 `SoloScratch`（`43 MiB`），由 GPU Event 同步复用（`solo_acquire` / `solo_release`）；压缩 `kSessionGraphs` 至 `32 MiB`；当并发槽位 `>= 3` 时自动切换 **FP8 MTP KV**，直接省下 **496 MiB 显存**，把单槽位固定开销从 `93 MiB` 压到 `50 MiB`。
- **核心代码：** [`src/prefill/moe_mxfp8.cu`](src/prefill/moe_mxfp8.cu)、[`src/models/mistral5/kernels/ops.cu`](src/models/mistral5/kernels/ops.cu)、[`src/models/mistral5/kernels/sdsa.cu`](src/models/mistral5/kernels/sdsa.cu)、[`src/models/mistral5/session_mtp.cpp`](src/models/mistral5/session_mtp.cpp)、[`src/models/mistral5/session_internal.hpp`](src/models/mistral5/session_internal.hpp)。

### 4. 零常驻开销的按需流式多模态视觉
- 常规多模态部署会把数 GB 的 ViT 视觉权重常驻内存或显存，在 64GB 主机上直接把 MoE 专家挤到磁盘上导致性能雪崩。
- TurboMistral 仅在锁页内存中常驻 **`0.07 GiB`** 视觉全局权重；收到图片请求时，通过独立文件描述符按需流式读取 30 层 ViT 块（仅占用双层临时锁页暂存），并临时向显存 `ExpertTier` 借用约 `0.85–1.35 GiB` 完成 ~2.4 秒的图像编码，编码结束立刻全部归还。
- 最终效果：开启完整多模态识图（`"vision": "dynamic"`）的同时，**512/512 MoE 专家依然 100% 常驻内存（零磁盘换出）**，**每层 98/512 热点专家照常驻留显存**。
- **核心代码：** [`src/models/mistral5/vision.cpp`](src/models/mistral5/vision.cpp)、[`src/models/mistral5/vision.hpp`](src/models/mistral5/vision.hpp)、[`src/models/mistral5/session_prompt.cpp`](src/models/mistral5/session_prompt.cpp)、[`src/models/mistral5/kernels/vision.cu`](src/models/mistral5/kernels/vision.cu)。

### 5. 生产级 OpenAI + Anthropic 双协议服务端加固
- 完整支持 `/v1/chat/completions`、`/v1/responses`、`/v1/messages` 全流式 SSE、`/v1/messages/count_tokens` 精确计数、工具调用（Function/Tool Calling）、结构化输出、PDF/文本文档解析，以及自动前缀 KV 缓存命中汇报（`cached_tokens` / `cache_read_input_tokens`）。
- **已内置的关键加固项：**
  - **Prefill 分块进度看门狗**（[`serve/engine/process_control.py`](serve/engine/process_control.py)）：准确统计 `PP` 分块正向进度，多路 256K 长时间预填充不会触发 300 秒静默误杀。
  - **内联视觉权重自动识别**（[`serve/engine/modelfile.py`](serve/engine/modelfile.py)）：识别单文件 `.basalt` 包内的 `mistral5.vision.block_count`，开箱支持 `--vision dynamic`。
  - **完整上下文元数据回报**（[`serve/service_core.py`](serve/service_core.py)、[`serve/startup.py`](serve/startup.py)）：在 `/v1/models` 和 `/v1/models/{id}` 中同时暴露 `context_length`、`context_window`、`max_input_tokens`、`max_tokens` 与 `display_name`。
  - **标准 Anthropic 错误结构**（[`serve/handler.py`](serve/handler.py)）：对 `/v1/messages` 与 `/v1/messages/count_tokens` 的所有 400/401/409/500/503 错误统一返回 `{"type": "error", "error": {...}}`。
  - **排队保护与加载探针**：支持 `--max-queue 16 --queue-timeout 900 --health-loading 503`。

---

## 已验证的机器配置与模型权重

> **本仓库不包含任何模型权重文件。** 请按下方说明直接从 Hugging Face 下载已验证权重。

### 已验证的部署主机

| 硬件组件 | 规格 |
| --- | --- |
| **操作系统** | Linux x86-64（glibc 2.38+，CUDA 13+，NVIDIA R580+ 驱动） |
| **显卡** | 单张 NVIDIA GeForce RTX 5070 Ti（Blackwell `sm_120`，**16 GB 显存**） |
| **处理器** | Intel Core i5-14600K（20 线程，AVX2） |
| **系统内存** | **64 GB DDR4**（32 GB × 2） |
| **存储** | NVMe SSD（存放 55.15 GiB `.basalt` 模型包 + 12 GiB 会话 KV 温缓存） |

### 已验证的模型权重包

| 项目 | 详情 |
| --- | --- |
| **Hugging Face 仓库** | [`samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt`](https://huggingface.co/samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt) |
| **已验证文件名** | `NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt`（`55.15 GiB` / `59,214,119,861 B`） |
| **SHA-256 校验值** | `730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed` |
| **上游基础模型** | [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)（Mistral 5 Nano 95.2B-A7B 去拒答版） |
| **量化与附加组件** | 原生 MXFP4 路由专家 + MTP 投机解码头 + 内联 ViT 视觉编码器 |

使用相同 `mistral5` 打包格式转换的官方原版 Mistral 5 Nano `.basalt` MXFP4 权重包同样原生兼容。

---

## 实测性能与 16GB 显存分布

以下所有数据均实测自 **Linux · 32GB × 2 DDR4 + 单张 RTX 5070 Ti（16GB）** 主机（使用 `configs/mistral5-nano-16gb-1m.example.json`）：

### 实测性能表现

| 测试场景 | 配置条件 | 实测结果 | 备注 |
| --- | --- | --- | --- |
| **峰值 Prompt 预填充（Prefill）** | 单路 / 长上下文预填充 | **最高 `4,308 tok/s`** | 239K 长度实测稳定 `3,730–4,046 tok/s` |
| **4 路并发生成（Decode）** | 4 个 AI Agent 同时生成 | **持续 `98.8 tok/s`**（瞬时峰值 `111–121 tok/s`） | FP8 KV + 动态热点专家缓存（显存命中率 `65–69%`） |
| **单路生成（MTP 投机）** | 单槽位活跃（`spec=4`，缓存预热后） | **`35–60 tok/s`** | MTP 接受率 `69–100%`（单步推进 `2.0–2.9` token） |
| **4 × ~244K 满载大海捞针压测** | 4 路同时持有 **971,557 无共享活跃 Token** | **0 OOM · `8/8` 针准确逐字召回** | 四路预填充 `3,730 / 2,459 / 2,254 / 1,145 tok/s`；971K 下 4 路并发解码 `37–48 tok/s`，显存仍保住 `34/98` 热点专家/层 |
| **动态流式多模态识图** | 30 层 ViT 按需流式编码 | **冷启动编码 `~2.4 秒`**，空闲仅占 `0.07 GiB` 内存 | 识图瞬间临时借用 `~0.85–1.35 GiB` 显存，结束立刻归还 |
| **模型冷加载时间** | 52.0 GiB 活跃权重加载进显存 + 内存 | **`~20–28 秒`** | `512/512` 专家全量驻留内存（`0` 磁盘换出） |

### 16GB 显存 + 64GB 内存精确分配图（4 × 256K + 多模态）

| 层级 | 占用模块 | 容量 | 运行机制 |
| --- | --- | ---: | --- |
| **显存 (16 GB)** | 稠密层权重与注意力层 | `4.28 GiB` | 永久常驻 |
| **显存 (16 GB)** | 4 槽位固定状态（`50 MiB × 4`）+ 共享 `SoloScratch`（`43 MiB`）+ 批处理缓冲（`15 MiB`） | `0.25 GiB` | 永久常驻 |
| **显存 (16 GB)** | 可借出热点专家缓存（每层 `98 / 512` 专家） | `8.85 GiB` | 动态借给 KV 池、`PromptPath` 和视觉编码，空闲自动收回 |
| **显存 (16 GB)** | 弹性 VMM KV 池（`4 × 256K`，上限 `1,077,526` 位置，FP8 KV + FP8 MTP） | `0 → 5.96 GiB` | 按需扩展（单路满 256K 仅需 `~1.46 GiB`） |
| **显存 (16 GB)** | CUDA Graph（`32 MiB`）+ 安全预留（`512 MiB`） | `0.53 GiB` | 防止驱动峰值抖动 OOM |
| **内存 (64 GB)** | 全量 `512 / 512` MXFP4 专家（`46.31 GiB`）+ 词表（`1.50 GiB`）+ 视觉全局（`0.07 GiB`） | `47.88 GiB` | 100% 内存常驻，零磁盘溢出 |
| **内存 (64 GB)** | 4 槽位会话 KV 缓存（`2.0 GiB`）+ 检查点（`0.25 GiB`）+ 系统保底（`1.5 GiB`） | `3.75 GiB` | 50ms 内极速换出/恢复 |

---

## 快速开始

### 1. 环境要求
- **GPU：** NVIDIA Blackwell 显卡（桌面 RTX 50 系 `sm_120`，或 DGX Spark / GB10 Arm64 `sm_121`）
- **驱动与 CUDA：** NVIDIA R580+ 驱动与 **CUDA 13.0+** 工具链（含 cuBLAS）
- **编译环境：** Linux x86-64（AVX2）、CMake 3.30+、Ninja、GCC 13+（或 Windows Visual Studio 2022+）
- **内存：** 推荐 64 GB 系统内存以实现 512/512 专家全内存常驻（其他配置请见 [`YOUR_AGENTS_README_START_AT_HERE.md`](YOUR_AGENTS_README_START_AT_HERE.md)）

### 2. 克隆与编译

仅编译 **Mistral 5 Nano**（编译最快）：

```bash
git clone https://github.com/LaoChouPro/TurboMistral.git
cd TurboMistral

cmake --preset release -DBASALT_MODELS=mistral5
cmake --build --preset release -j$(nproc)
```

或编译全部内置模型并自动构建 Python `.venv` 环境：

```bash
cmake --workflow --preset release
```

运行自检确认驱动、CUDA、cuBLAS 和 Python 依赖完备：

```bash
./bin/basalt doctor
```

### 3. 下载已验证权重

```bash
mkdir -p models kv-cache
uv tool run --from huggingface-hub hf download \
  samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt \
  NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt \
  --local-dir models

# 校验 SHA-256
echo "730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed  models/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt" | sha256sum -c -
```

### 4. 配置与启动

复制 16GB 单卡 4×256K（1M）参考配置并生成本地 API 密钥：

```bash
cp configs/mistral5-nano-16gb-1m.example.json configs/mistral5-nano-16gb-1m.json
openssl rand -hex 24 > api.key && chmod 600 api.key

# 推荐解除锁页内存限制，避免内存专家层无法 mlock
ulimit -l unlimited

./bin/basalt serve \
  --config configs/mistral5-nano-16gb-1m.json \
  --api-key-file api.key \
  --health-loading 503 \
  --max-queue 16 \
  --queue-timeout 900
```

如需配置为 systemd 后台守护服务（内置 `LimitMEMLOCK=infinity`），请参考 [`configs/systemd/turbomistral.service.example`](configs/systemd/turbomistral.service.example)。

---

## API 调用示例

### OpenAI 流式对话（`/v1/chat/completions`）

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $(cat api.key)" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano-mxfp4",
    "stream": true,
    "max_tokens": 512,
    "messages": [
      {"role": "user", "content": "用 C++20 写一个无锁环形队列。"}
    ]
  }'
```

### Anthropic 流式对话（`/v1/messages`）与 Token 计数

```bash
# 精确计算上下文 Token（支持 system、tools、图片和文档）
curl -s http://127.0.0.1:8080/v1/messages/count_tokens \
  -H "x-api-key: $(cat api.key)" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano-mxfp4",
    "messages": [{"role": "user", "content": "解释一下 CUDA VMM 弹性 KV 池的原理。"}]
  }'

# 流式生成
curl -N http://127.0.0.1:8080/v1/messages \
  -H "x-api-key: $(cat api.key)" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano-mxfp4",
    "max_tokens": 512,
    "stream": true,
    "messages": [{"role": "user", "content": "解释一下 CUDA VMM 弹性 KV 池的原理。"}]
  }'
```

### 多模态识图（Anthropic / OpenAI 均支持）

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
        {\"type\": \"text\", \"text\": \"请简洁描述这张图片的内容。\"}
      ]
    }]
  }"
```

---

## 测试验证

编译并运行 C++ / CUDA 算子精度校验与视觉测试：

```bash
cmake --preset release -DBASALT_MODELS=mistral5 -DBUILD_TESTING=ON
cmake --build --preset release --target mistral5_vision_test moe_mxfp8_relu2_test mistral5_kernels_parity -j$(nproc)
ctest --test-dir build -R "mistral5|moe_mxfp8" --output-on-failure
```

运行 Python 服务端单元测试：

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

## 致谢与开源协议

TurboMistral 的诞生离不开以下优秀的开源推理基础设施：

- **[Basalt](https://github.com/jesdga95/basalt)**（Jesús Gulfo 及全体贡献者，MIT 协议）—— 底层 Blackwell 原生推理引擎、分级 MoE 专家调度架构与 Mistral 5 初始支持。
- **[Strata](https://github.com/Niko1221/Strata)**（MIT）、**[Infernix](https://github.com/Wallawalla47/Infernix)**（Apache-2.0）、**[NInfer](https://github.com/Neroued/ninfer)**（Apache-2.0）及 **[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**（MIT），详见 [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)。
- **[OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)** 与 **[samurai-hps](https://huggingface.co/samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt)** 提供已验证的 Mistral 5 Nano MXFP4+MTP 权重包。

本项目遵循 **MIT 开源协议**，详见 [`LICENSE`](LICENSE)。
