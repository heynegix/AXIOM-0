---
license: apache-2.0
base_model:
  - sabicap/sabi-noema-1.5
pipeline_tag: image-text-to-text
language:
  - en
  - ja
  - multilingual
tags:
  - axiom-0
  - three-tier-memory
  - zero-vram-memory
  - grpo-rlvr
  - babelea
  - loopres
  - multimodal
  - offline-ai
  - coding-agent
library_name: transformers
---

# AXIOM-0-27B (v130)

**Single-GPU, Fully Offline, Three-Tier Multimodal Intelligence (`27B Core + 137.44B Logical-Bit Zero-VRAM Memory + 0-Embedding Structured Memory`)**

- **Architecture, CUDA Kernels & Training Pipeline (GitHub)**: [https://github.com/heynegix/AXIOM-0](https://github.com/heynegix/AXIOM-0)
- **Model Weights & Memory Banks (Hugging Face)**: [https://huggingface.co/Negix/AXIOM-0-27B](https://huggingface.co/Negix/AXIOM-0-27B)

`AXIOM-0-27B` physically decouples **reasoning** from **large-scale knowledge storage**. Instead of packing hundreds of billions of memorization parameters onto multi-GPU server clusters, `AXIOM-0-27B` pairs a high-efficiency 27B multimodal reasoning core with **two independent, SSD-`mmap` offline memory tiers that consume `0.0 MB` of GPU VRAM at inference time** — running comfortably on a **single 24 GB GPU (INT4 ~17–20 GB)** with zero internet access and zero external APIs.

---

## Architecture Overview

```text
User Query (Text / Image / Code)
   │
   ├─► [Tier 3: Structured Associative Memory (.bpack)]       < 1 ms | 0.0 MB GPU VRAM
   │     • Powered by Babelea v0.4.0 (pure Rust, 0 embedding weights, MIT)
   │     • 400,000 curated docs (1.83 GiB SSD-mmap): EN Edu, Code, Math, JA Wikipedia
   │     • Passthrough (0 tokens injected) on unrelated queries; 2–3 hop & contradiction overwrite
   │
   ├─► [Tier 1: Multimodal Reasoning Core (27B + LoopRes)]    ~17–20 GB INT4 (Single GPU)
   │     • Base: sabicap/sabi-noema-1.5 (Qwen3.5/3.8 64L hybrid + LoopRes R=2, 256K ctx)
   │     • 27-layer Vision encoder 100% frozen (native image understanding preserved)
   │     • 23 FP32 LoopRes routers preserved (`loopres_adapter/` + `vllm-loopres/`)
   │     • Stabilized 4-pillar GRPO-RLVR Language-Only LoRA (400 modules, 217.58M params)
   │       │
   │       └─► Per-token logit fusion (~6 µs/tok, 0 prompt bytes)
   │             [Tier 2: Subconscious 0-BP Memory (.axm)]    0.0 MB GPU VRAM
   │               • 137.44B logical bits (16.00 GiB SSD-mmap) built from 4.00B tokens
   │               • Zero backpropagation (0% forgetting); hot-swappable Overlay cartridges
   │
   ▼
Response (Low hallucination, token-efficient, offline-expandable with $0 GPU cost)
```

---

## Verified Model & Build Specifications

To maintain strict scientific clarity, logical memory capacity, physical disk footprint, trainable parameters, and runtime VRAM are reported separately:

| Specification Category | Verified Measurement | Details |
| :--- | :---: | :--- |
| **Tier 1: Base Reasoning & VLM Core** | `27B` Dense + `LoopRes R=2` | `sabicap/sabi-noema-1.5` (256K ctx, `vocab=248,044`, 27L Vision frozen, 23 FP32 routers preserved) |
| **Tier 1: Independently Trained RLVR Params** | **`217.58M`** *(0.78%)* | Language-Only `FastLoRA (rank=32, alpha=64)` across 400 modules (`visual.*`, `lm_head`, `loopres` frozen) |
| **Tier 1: GRPO-RLVR Training Summary** | **{{RLVR_SUMMARY}}** | Stabilized `beta_kl=0.06`, `lr=1.5e-5`, official Thinking sampling (`T=0.6, top_p=0.95, top_k=20`), BF16 on NVIDIA B200 |
| **Tier 2: Logical Bit Capacity** | **`137.44B` logical bits** | `137,438,953,472` bits (`4 Tiers × 2^21 groups × 16,384 bits`), built with `0` backward passes in **`88.3s`** on B200 |
| **Tier 2: Physical Disk Footprint (`.axm`)** | **`16.66 GiB` SSD** | `tier0_3g.axm`–`tier3_9g.axm` (`4.00 GiB × 4`) + `hh_index.bin` (`640 MiB`) + `grp_cnt.u32` (`32 MiB`) |
| **Tier 2: Ingested Corpus** | **`4.00B` tokens** | `en_edu` `1.20B` + `code_tech` `1.40B` + `math_stem` `0.60B` + `ja_wiki` `0.80B` (`4,000,875,167` toks) |
| **Tier 3: Structured Memory (`.bpack`)** | **`1.83 GiB` SSD** | `400,000` docs across 4 shards: `en_edu` `445 MB`, `code_tech` `334 MB`, `math_stem` `423 MB`, `ja_wiki` `675 MB` |
| **Inference GPU VRAM (Single GPU)** | **`~17–20 GB` (INT4)** / `~51 GB` (BF16) | **Memory Tiers (Tier 2 + Tier 3) GPU VRAM = `0.0 MB`** (pure SSD-`mmap`) |

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| `adapter_model.safetensors`, `adapter_config.json` | Trained Language-Only GRPO-RLVR LoRA weights (`217.58M` params) |
| `loopres_adapter/`, `vllm-loopres/` | Preserved `sabi-noema-1.5` 23 FP32 LoopRes routers & vLLM plugin |
| `memory_base/tier{0..3}_*.axm`, `hh_index.bin`, `grp_cnt.u32` | `137.44B` logical-bit zero-backprop base memory (`16.66 GiB`, `0.0 MB` VRAM) |
| `memory_babelea/*.bpack` | 4-domain offline `Babelea` structured memory shards (`1.83 GiB`, `<1 ms`, `0.0 MB` VRAM) |
| `runtime/axiom0_infer.py`, `runtime/axiom0_kernels_9g.cu` | Standalone three-tier inference & `Babelea v0.4.0` integration runtime |
| `axiom0_manifest.json` | Unified three-tier model & memory manifest (`AXIOM-0-Hub-v2-ThreeTier`) |
| `eval/` | Training summaries and two-lane benchmark audit logs |

---

## Quickstart (Offline Single-GPU Inference)

### 1. Install Dependencies
```bash
pip install -U "transformers>=5.6.2" torch safetensors huggingface_hub openai
# Optional (recommended for Tier 3 <1ms offline structured memory & v0.4.0 code impact analysis):
cargo install --git https://github.com/Babelea/Babelea --locked
```

### 2. Download & Run Three-Tier Runtime
```python
from huggingface_hub import snapshot_download
import sys

repo_dir = snapshot_download("Negix/AXIOM-0-27B")
sys.path.insert(0, f"{repo_dir}/runtime")

from axiom0_infer import Axiom0ThreeTierRuntime

# Option A (Full Local 3-Tier Fusion: Tier 1 + LoRA + per-token Tier 2 .axm + Tier 3 Babelea):
rt = Axiom0ThreeTierRuntime(repo_dir)
reply, meta = rt.generate_three_tier(
    "Explain the key differences between Gated DeltaNet and standard causal attention.",
    temperature=0.6, top_p=0.95, top_k=20, max_new_tokens=2048,
)
print(reply)
print("Tier-2 (.axm) hits:", meta["tier2_axm"], "| Tier-3 (Babelea):", meta["tier3_babelea"])

# Option B (High-Throughput vLLM-LoopRes Server + Tier-3 Babelea):
# rt = Axiom0ThreeTierRuntime(repo_dir, vllm_base_url="http://127.0.0.1:8000/v1")
# reply, meta = rt.chat_via_vllm("...", temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096)
```

> **Recommended Sampling (Thinking Mode)**: Always use non-greedy sampling (`temperature=0.6`, `top_p=0.95`, `top_k=20`). Avoid greedy decoding (`temperature=0` / `do_sample=False`) in Thinking mode.

### 3. Infinitely Expand Knowledge Offline (`$0` GPU Cost, Zero Retraining)
Both offline memory tiers can be expanded locally on CPU without ever retraining the 27B core:
```bash
# Index your own codebase or documentation into a new .bpack shard (0 GPU, <1ms lookup!)
babelea sync ./my_project ./AXIOM-0-27B/memory_babelea/my_project.bpack

# Deterministic counterfactual code impact analysis (Babelea v0.4.0)
babelea what-if ./AXIOM-0-27B/memory_babelea/my_project.bpack "mount_shard_ring"
```

---

## Reference & Evaluation Benchmarks

### Base Core Published Reference (`sabicap/sabi-noema-1.5`)
`AXIOM-0-27B` preserves all 23 FP32 LoopRes routers and trains with strict KL regularization (`kl ~ 0.001–0.002`) so base capabilities remain intact:
- **GPQA-Diamond**: `90.9%` | **LiveCodeBench v6**: `87.4%` | **Terminal-Bench 2.1**: `78.7%`
- **SWE-bench Multilingual**: `77.3%` | **DeepSWE**: `50.4%` | **AA-LCR**: `83.0%`
- **τ²-bench**: `92.1%` | **BFCL v4 parallel**: `81.8%` | **MCPMark**: `76.4%`

### Post-RLVR Two-Lane Evaluation (`AXIOM-0-27B`)
Two-lane paired BF16 benchmarks (`Base 27B` vs. `Lane A: Single-Model Closed-Book` vs. `Lane B: Three-Tier Offline`) with 4,000× paired bootstrap 95% confidence intervals are recorded in [`eval/`](./eval/) once evaluation completes.

---

## 日本語サマリー（概要）

**`AXIOM-0-27B`** は、「推論する頭脳（27B マルチモーダル VLM）」と「大規模記憶（`.axm` + `.bpack`）」を物理分離した **単一 GPU・完全オフライン完結型の三層 AI モデル** です。

- **第 1 層（推論・マルチモーダル頭脳）**：`sabicap/sabi-noema-1.5`（27B + `LoopRes R=2`・Vision 層 100% 凍結で画像理解維持）に対し、言語層 400 モジュール（`217.58M`）へ 4 柱 GRPO-RLVR を適用。
- **第 2 層（サブ意識 0-BP 記憶・`memory_base/`）**：`4.00B` トークンから勾配ゼロ（`88.3秒`）で構築した **137.44B 論理ビット（16.66 GiB SSD-mmap）**。推論 VRAM **0.0 MB**・プロンプト **0 バイト** で次トークンロジットへ直結。
- **第 3 層（構造化百科・コード記憶・`memory_babelea/`）**：純 Rust 製 `Babelea`（埋め込みモデル `0`・`<1 ms`・VRAM **0.0 MB**）による 4 ドメイン 40 万文書（`1.83 GiB`）。モデル再学習なしで GPU 0 円のまま無限に `.bpack` を追加拡張可能。

---

## License & Acknowledgments

- **License**: Apache 2.0 (matching `sabicap/sabi-noema-1.5` / `Qwen3.5/3.8`; `Babelea` is MIT-licensed).
- **Base Model**: [`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5) (built on `Qwen3.8-27B` with `LoopRes R=2`).
- **Tier-3 Structured Memory Engine**: [`Babelea`](https://github.com/Babelea/Babelea) (MIT).
- **Training & Memory Corpora**: `HuggingFaceFW/fineweb-edu`, `OpenCoder-LLM/opc-fineweb-code-corpus`, `HuggingFaceTB/finemath`, `wikimedia/wikipedia (20231101.ja)`, `zwhe99/DeepMath-103K`, `BytedTsinghua-SIA/DAPO-Math-17k`, `google-research-datasets/mbpp`.
