<div align="center">

# ⚡ TurboMistral

### **Mistral at the Limits of Hardware.**

*コンシューマー向けハードウェアの限界を引き出す、長文脈・同時実行 AI エージェント向け超高速 Mistral 推論エンジン。*

<br/>

**単一 RTX 5070 Ti（16GB VRAM + 64GB RAM）にて実機検証済み**<br/>
**Mistral 5 Nano · 95B MoE · ネイティブ MXFP4**<br/>
**`4,308 tok/s Prefill` · `98.8 tok/s Decode (4 並列リクエスト)`**

<br/>

[![Based on Basalt](https://img.shields.io/badge/Built%20on-Basalt%20(MIT)-F59E0B.svg)](https://github.com/jesdga95/basalt)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CUDA 13+](https://img.shields.io/badge/CUDA-13.0%2B-76B900.svg?logo=nvidia&logoColor=white)](CMakeLists.txt)
[![Architecture](https://img.shields.io/badge/GPU-Blackwell%20sm__120%20%2F%20sm__121-111827.svg)](cmake/target_arch.cmake)
[![Active Context](https://img.shields.io/badge/Active%20Context-4%20%C3%97%20256K%20%3D%201M-0EA5E9.svg)](#アーキテクチャと主な技術革新)
[![Multimodal](https://img.shields.io/badge/Vision-On--Demand%20Streaming-8B5CF6.svg)](#4-常駐オーバーヘッドゼロのオンデマンドストリーミング視覚エンコーダ)
[![API](https://img.shields.io/badge/API-OpenAI%20%7C%20Anthropic%20%7C%20Responses-10B981.svg)](#api-利用例)

<br/>

[English](README.md) · [简体中文](README.zh-CN.md) · **日本語**

🤖 **AI エージェントに自動デプロイを任せる場合**は、[**`YOUR_AGENTS_README_START_AT_HERE.md`**](YOUR_AGENTS_README_START_AT_HERE.md) を最初に読ませてください。事前のハードウェア診断手順、RTX 5070 Ti 以外の構成向け調整指針、実践的な落とし穴と回避策、ソースコード参照マップが網羅されています。

</div>

> [!IMPORTANT]
> ### 🙏 謝辞とアップストリームに関する明記
>
> **TurboMistral はゼロから独自開発されたエンジンではありません。** 本プロジェクトは優れたオープンソース推論エンジン **[Basalt](https://github.com/jesdga95/basalt)**（MIT License、**Jesús Gulfo** 氏およびコントリビューター各位）をベースとした最適化フォークであり、上流の Mistral 5 実験サポート（[PR #3023](https://github.com/jesdga95/basalt/pull/3023)）やコミュニティのカーネル貢献（**James Zhao / Noir-Lime** 氏による融合 MXFP8 Squared-ReLU Prefill カーネルや Top-K スクラッチ再利用など）、さらに Basalt が基盤とする各オープンソースプロジェクト（[Strata](https://github.com/Niko1221/Strata)、[Infernix](https://github.com/Wallawalla47/Infernix)、[NInfer](https://github.com/Neroued/ninfer)、[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)）の成果の上に成り立っています。
>
> **上流 Basalt が提供する基盤:** Blackwell ネイティブ CUDA/PTX 推論ランタイム本体、`.basalt` パック形式、GPU/RAM 階層型 MoE アーキテクチャ、Mistral 5 基本カーネル、およびデュアルプロトコルサーバー基盤。
>
> **TurboMistral が上乗せした実装最適化:** 単一 16GB GPU 上で Mistral 5 Nano 95B MXFP4 を **4 並列 × 256K（1M）アクティブコンテキスト + マルチモーダル視覚**で安定動作させるための、弾性 VMM `PooledKv` とホットエキスパート動的貸出/回収、二分探索チャンク幅 + 適応型 2/1 バッファ `PromptPath` ステージング、共有 `SoloScratch` + FP8 MTP KV 圧縮、常駐 RAM 0.07 GiB の 30 層 ViT オンデマンドストリーミング視覚、Prefill 進捗ウォッチドッグ、インライン視覚検出、および OpenAI/Anthropic 互換メタデータ・エラー形式の強化。
>
> Basalt の開発者およびコミュニティの皆様に心より敬意を表します。ぜひ上流リポジトリ **[jesdga95/basalt](https://github.com/jesdga95/basalt)** へのスターと応援をお願いします！

---

## 概要

**95.2B パラメータの Mixture-of-Experts モデル（Mistral 5 Nano、アクティブ 6.7B、各層 512 ルーテッドエキスパート）**を、**4 並列 × 256K コンテキスト（合計 1,048,576 アクティブトークン）**・**MTP 投機的デコード**・**ネイティブマルチモーダル視覚入力**すべて有効な状態で動かすには、通常マルチ GPU のデータセンター級環境が必要になります。

**TurboMistral** は、単一の **16GB NVIDIA RTX 5070 Ti + 64GB DDR4 Linux** マシンを物理限界まで引き出します。[Basalt](https://github.com/jesdga95/basalt) ネイティブ CUDA/Blackwell 推論エンジンを基盤とし、**CUDA VMM 弾性 KV プール**・**適応型 2 バッファ / 1 バッファ PromptPath ステージング**・**スロット間共有 `SoloScratch`**・**FP8 MTP KV 圧縮**・**常駐オーバーヘッドゼロのオンデマンド視覚ストリーミング**・**本番強化版 OpenAI + Anthropic デュアルプロトコルサーバー**を実装。結果として、**全 512/512 エキスパートの 100% RAM 常駐（ディスクスワップ 0）**、**同時 971K アクティブトークン下での OOM ゼロ**、および **4 並列 AI エージェントの高速スループット**を実現しています。

---

## アーキテクチャと主な技術革新

```mermaid
flowchart LR
    subgraph Clients["AI エージェント & アプリケーション"]
        OAI["OpenAI API<br/>/v1/chat/completions<br/>/v1/responses"]
        ANT["Anthropic API<br/>/v1/messages<br/>/v1/messages/count_tokens"]
        MOD["モデル情報・ヘルス<br/>/v1/models · /health"]
    end

    subgraph Server["本番強化デュアルプロトコルサーバー (serve/)"]
        Q["キュー保護 (--max-queue 16 · --queue-timeout 900)<br/>Prefill チャンク進捗ウォッチドッグ"]
    end

    subgraph GPU["単一 RTX 5070 Ti · 16GB VRAM (sm_120)"]
        DENSE["密結合重み & Attention 層<br/>4.28 GiB"]
        SCRATCH["固定 4×50 MiB + 共有 SoloScratch 43 MiB<br/>バッチスクラッチ 15 MiB · FP8 MTP KV"]
        KV["弾性 VMM KV プール<br/>最大 5.96 GiB (1,077,526 位置)<br/>4 並列 × 256K アクティブスロット"]
        HOT["貸出可能 GPU ホットエキスパートキャッシュ<br/>最大 8.85 GiB (各層 98 / 512 エキスパート)"]
        STAGE["適応型 PromptPath ステージング<br/>2 バッファ (3.26 GiB) ⇄ 1 バッファ (1.63 GiB)"]
        KV <-->|"動的な借用 / 回収"| HOT
        STAGE -.->|"長文 Prefill 時のみ借用"| HOT
    end

    subgraph RAM["ホスト RAM · 64GB DDR4"]
        EXPERTS["全 512 / 512 ルーテッド MXFP4 エキスパート<br/>46.31 GiB + 1.50 GiB Embedding<br/>ファイルスピル 0 · CPU 9 ワーカー"]
        CVCACHE["4 スロット会話 KV キャッシュ<br/>2 GiB RAM 層"]
        VGLOB["視覚グローバル重みのみ常駐<br/>0.07 GiB ピン留め RAM"]
    end

    subgraph NVME["NVMe ストレージ"]
        PACK["ネイティブ MXFP4 .basalt パック (55.15 GiB)<br/>30 層 ViT オンデマンドストリーム (dup fd)"]
        DISKKV["ウォーム会話 KV オーバーフロー<br/>最大 12 GiB ディスク層"]
    end

    OAI & ANT & MOD --> Q --> GPU
    EXPERTS <-->|"Doorbell 実行 + ホット昇格"| HOT
    CVCACHE <-->|"50ms 未満で退避 / 復元"| KV
    CVCACHE <--> DISKKV
    PACK -.->|"2 層ピン留めストリーム (画像処理時のみ)"| VGLOB
    VGLOB -.->|"一時借用 ~0.85–1.35 GiB"| HOT
```

### 1. 弾性 VMM KV プール（`4 × 256K = 1M`）＋ 貸出可能ホットエキスパートキャッシュ
- アイドル状態の 4 スロット分に 6 GiB 以上の VRAM を静的予約する代わりに、`PooledKv` が CUDA 仮想メモリ管理（`cuMem*`）で KV ページをオンデマンド拡張し、GPU ホットエキスパートキャッシュ（`ExpertTier`、待機時 `98 / 512` エキスパート/層）から物理 VRAM を動的に借用します。
- 会話終了時や 4 スロット RAM/ディスク会話キャッシュへの退避後、解放された VRAM ページは即座にホットエキスパートキャッシュへ返却され、単一ストリームのデコード速度が元に戻ります。
- **主要ソース:** [`src/models/mistral5/session.cpp`](src/models/mistral5/session.cpp), [`src/models/mistral5/session_state.cpp`](src/models/mistral5/session_state.cpp), [`src/models/mistral5/model.cpp`](src/models/mistral5/model.cpp), [`src/core/pooled_kv.cpp`](src/core/pooled_kv.cpp), [`src/core/expert_tier.cpp`](src/core/expert_tier.cpp)

### 2. 適応型 2 バッファ / 1 バッファ PromptPath ステージング ＋ 二分探索チャンク幅調整
- 長文 Prefill 時に `PromptPath` が 512 行刻みで安全な最大チャンク幅を二分探索し、Prefill に不要なデコード専用バッファ（`xq`、`exq`、`ex_*`）の確保を省略します。
- 4 スロットすべてが長文で埋まり VRAM 圧迫が高まった場合、ステージングを自動的に 2 バッファ（`3.26 GiB`）から 1 バッファ（`1.63 GiB`）へ切り替えて **1,632 MiB の VRAM を捻出**し、4 並列 256K Prefill でも OOM せず完走させます。
- **主要ソース:** [`src/models/mistral5/prompt.cpp`](src/models/mistral5/prompt.cpp), [`src/models/mistral5/prompt.hpp`](src/models/mistral5/prompt.hpp)

### 3. 融合 MXFP8 Squared-ReLU カーネル・共有 `SoloScratch`・FP8 MTP KV
- Prefill の MoE Up-Projection で Squared-ReLU 活性化と MXFP8 量子化をタイル出力から直接融合し、余分な中間メモリ転送を削減（倍精度ホスト参照テストで精度検証済み）。
- スロット毎のソロデコード用および投機ドラフト用スクラッチを GPU イベント同期付きの単一 `SoloScratch`（`43 MiB`）に統合し、`kSessionGraphs` を `32 MiB` に最適化。さらに `slots >= 3` で MTP KV を自動的に **FP8** へ切り替えることで **496 MiB を削減**し、スロットあたりの固定 VRAM を `93 MiB` から `50 MiB` へ圧縮しました。
- **主要ソース:** [`src/prefill/moe_mxfp8.cu`](src/prefill/moe_mxfp8.cu), [`src/models/mistral5/kernels/ops.cu`](src/models/mistral5/kernels/ops.cu), [`src/models/mistral5/kernels/sdsa.cu`](src/models/mistral5/kernels/sdsa.cu), [`src/models/mistral5/session_mtp.cpp`](src/models/mistral5/session_mtp.cpp), [`src/models/mistral5/session_internal.hpp`](src/models/mistral5/session_internal.hpp)

### 4. 常駐オーバーヘッドゼロのオンデマンドストリーミング視覚エンコーダ
- 従来のマルチモーダル実装では数 GiB の ViT 重みを常時 RAM/VRAM に固定するため、64GB ホストでは MoE エキスパートがディスクへ追い出されて速度が激減します。
- TurboMistral はピン留め RAM にわずか **`0.07 GiB`** の視覚グローバル重みだけを保持。画像リクエスト到達時に複製ファイル記述子から 30 層の ViT ブロックを 2 層分の一時ピン留めバッファ経由でオンデマンド読み込みし、約 2.4 秒のエンコード中のみ `ExpertTier` から `~0.85–1.35 GiB` の VRAM を借用して完了後すぐ全量返却します。
- **主要ソース:** [`src/models/mistral5/vision.cpp`](src/models/mistral5/vision.cpp), [`src/models/mistral5/vision.hpp`](src/models/mistral5/vision.hpp), [`src/models/mistral5/session_prompt.cpp`](src/models/mistral5/session_prompt.cpp), [`src/models/mistral5/kernels/vision.cu`](src/models/mistral5/kernels/vision.cu)

### 5. 本番運用向け OpenAI + Anthropic デュアルプロトコルサーバー
- `/v1/chat/completions`・`/v1/responses`・`/v1/messages` のフル SSE ストリーミング、`/v1/messages/count_tokens`、ツール呼び出し、構造化出力、PDF/テキストドキュメント読み込み、KV プレフィックスキャッシュ命中数報告（`cached_tokens` / `cache_read_input_tokens`）に完全対応。
- Prefill チャンク進捗ウォッチドッグ（[`serve/engine/process_control.py`](serve/engine/process_control.py)）、インライン視覚メタデータ検出（[`serve/engine/modelfile.py`](serve/engine/modelfile.py)）、`/v1/models` での `context_window` / `max_input_tokens` / `max_tokens` 完全公開（[`serve/service_core.py`](serve/service_core.py)）、Anthropic 標準エラー形式 `{"type": "error", "error": {...}}` の統一（[`serve/handler.py`](serve/handler.py)）、キュー上限保護（`--max-queue 16 --queue-timeout 900 --health-loading 503`）を実装済み。

---

## 実機検証済みの構成とモデル重み

> **本リポジトリにモデル重みは含まれていません。** 下記の Hugging Face リポジトリから直接ダウンロードしてください。

### 検証済みハードウェア環境

| コンポーネント | 仕様 |
| --- | --- |
| **OS** | Linux x86-64（glibc 2.38+、CUDA 13+、NVIDIA R580+ ドライバ） |
| **GPU** | NVIDIA GeForce RTX 5070 Ti × 1（Blackwell `sm_120`、**16 GB VRAM**） |
| **CPU** | Intel Core i5-14600K（20 スレッド、AVX2） |
| **システム RAM** | **64 GB DDR4**（32 GB × 2） |
| **ストレージ** | NVMe SSD（55.15 GiB `.basalt` パック + 12 GiB 会話 KV オーバーフロー用） |

### 検証済み重みパッケージ

| 項目 | 内容 |
| --- | --- |
| **Hugging Face リポジトリ** | [`samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt`](https://huggingface.co/samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt) |
| **検証済みファイル** | `NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt`（`55.15 GiB` / `59,214,119,861 B`） |
| **SHA-256** | `730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed` |
| **ベースモデル** | [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)（Mistral 5 Nano 95.2B-A7B） |

同一の `mistral5` パック形式で変換された公式 Mistral 5 Nano MXFP4 `.basalt` パックも同様に動作します。

---

## 検証済みベンチマークとメモリ設計

以下は **Linux · 32GB × 2 DDR4 + RTX 5070 Ti (16GB)** 環境（`configs/mistral5-nano-16gb-1m.example.json`）での実測値です：

| ワークロード | 条件 | 実測結果 | 補足 |
| --- | --- | --- | --- |
| **最大 Prefill 速度** | 単一 / 長文 Prefill | **最大 `4,308 tok/s`** | 239K トークン区間でも `3,730–4,046 tok/s` を維持 |
| **4 並列デコード** | 4 エージェント同時生成 | **持続 `98.8 tok/s`**（バースト `111–121 tok/s`） | FP8 KV + ホットエキスパート命中率 `65–69%` |
| **単一ストリームデコード (MTP)** | 1 スロット稼働（`spec=4`） | **`35–60 tok/s`** | MTP 採択率 `69–100%`（`dl = 2.0–2.9`） |
| **4 × ~244K 同時長文負荷テスト** | 4 スロット合計 **971,557 非共有アクティブトークン** | **OOM 0 回 · ニードル再現 `8/8` 完全一致** | Prefill `3,730 / 2,459 / 2,254 / 1,145 tok/s`、971K 時の 4 並列デコード `37–48 tok/s`、GPU 上に `34/98` 層別ホットエキスパートを維持 |
| **オンデマンド視覚エンコード** | 30 層 ViT ストリーミング | **初回 `~2.4 秒`**、待機 RAM `0.07 GiB` | 画像処理中のみ `~0.85–1.35 GiB` の VRAM を借用し即返却 |
| **コールドロード時間** | 52.0 GiB の重みを VRAM + RAM へロード | **`~20–28 秒`** | `512/512` 全エキスパート RAM 常駐（ファイルスピル 0） |

---

## クイックスタート

### 1. ビルド

```bash
git clone https://github.com/LaoChouPro/TurboMistral.git
cd TurboMistral

# Mistral 5 Nano のみビルド（最速）
cmake --preset release -DBASALT_MODELS=mistral5
cmake --build --preset release -j$(nproc)

# ドライバ・CUDA・cuBLAS・Python 環境の診断
./bin/basalt doctor
```

### 2. 検証済み重みのダウンロード

```bash
mkdir -p models kv-cache
uv tool run --from huggingface-hub hf download \
  samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt \
  NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt \
  --local-dir models

echo "730ca09746d05c22affc0877a7946bef930c34238cb66d5352a9773f0ddea1ed  models/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-MTP.basalt" | sha256sum -c -
```

### 3. 設定と起動

```bash
cp configs/mistral5-nano-16gb-1m.example.json configs/mistral5-nano-16gb-1m.json
openssl rand -hex 24 > api.key && chmod 600 api.key
ulimit -l unlimited

./bin/basalt serve \
  --config configs/mistral5-nano-16gb-1m.json \
  --api-key-file api.key \
  --health-loading 503 \
  --max-queue 16 \
  --queue-timeout 900
```

systemd 常駐サービス例は [`configs/systemd/turbomistral.service.example`](configs/systemd/turbomistral.service.example) を参照してください。

---

## API 利用例

### OpenAI 互換ストリーミング（`/v1/chat/completions`）

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $(cat api.key)" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano-mxfp4",
    "stream": true,
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "C++20 でロックフリーなリングバッファを書いてください。"}]
  }'
```

### Anthropic 互換ストリーミング（`/v1/messages`）& トークン計測

```bash
curl -s http://127.0.0.1:8080/v1/messages/count_tokens \
  -H "x-api-key: $(cat api.key)" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{"model":"mistral-5-nano-mxfp4","messages":[{"role":"user","content":"CUDA VMM 弾性 KV プールの仕組みを簡潔に説明してください。"}]}'
```

---

## クレジット・ライセンス

- **[Basalt](https://github.com/jesdga95/basalt)**（Jesús Gulfo およびコントリビューター各位、MIT License）— 基盤となる Blackwell ネイティブ推論エンジンおよび Mistral 5 初期サポート。
- **[Strata](https://github.com/Niko1221/Strata)**（MIT）、**[Infernix](https://github.com/Wallawalla47/Infernix)**（Apache-2.0）、**[NInfer](https://github.com/Neroued/ninfer)**（Apache-2.0）、**[ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)**（MIT）— 詳細は [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES) を参照。
- **[OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)** および **[samurai-hps](https://huggingface.co/samurai-hps/NemoChonk-Nano-95B-A7B-Uncensored-MXFP4-Basalt)** — 検証済み MXFP4+MTP パック。

本プロジェクトは **MIT License** の下で公開されています（[`LICENSE`](LICENSE)）。
