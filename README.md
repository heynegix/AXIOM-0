# AXIOM-0

**Single-GPU, Fully Offline, Three-Tier Multimodal Intelligence**
*Decoupling reasoning from large-scale memorization: `27B Core + 137.44B Logical-Bit 0-BP Memory + 0-Embedding Structured Memory` — with **`0.0 MB` memory VRAM** at inference time.*

[![License](https://img.shields.io/badge/License-Apache_2.0-black.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Negix%2FAXIOM--0--27B-black.svg)](https://huggingface.co/Negix/AXIOM-0-27B)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-black.svg)](pyproject.toml)
[![CUDA 12/13](https://img.shields.io/badge/CUDA-NVRTC_Zero--Include-black.svg)](axiom0/kernels/axiom0_kernels_9g.cu)

[English](README.md) | [日本語](README.ja.md) | [Architecture Spec](docs/ARCHITECTURE.md)

---

## Why AXIOM-0?

Frontier open-weight models often pack hundreds of billions of memorization parameters onto multi-GPU server clusters (`400–750 GB` VRAM). **AXIOM-0** physically separates **reasoning** from **knowledge storage** into three independent, modular tiers so a single 24 GB GPU (`INT4 ~17–20 GB`) can operate completely offline while retaining massive, zero-forgetting, hot-swappable memory:

```text
User Query (Text / Image / Code)
   │
   ├─► [Tier 3: Structured Associative Memory (.bpack)]       < 1 ms  |  0.0 MB GPU VRAM
   │     • Powered by Babelea v0.4.0 (pure Rust, 0 neural/embedding weights, MIT)
   │     • 400K curated docs (1.83 GiB SSD-mmap); passthrough (0 tok) on unmatched queries
   │     • 2–3 hop graph, contradiction overwrite (superseded_by), deterministic what-if
   │
   ├─► [Tier 1: Multimodal Reasoning Core (27B + LoopRes)]    ~17–20 GB INT4 (Single GPU)
   │     • Base: sabicap/sabi-noema-1.5 (64L Gated DeltaNet/Attn hybrid + LoopRes R=2)
   │     • 27-layer Vision encoder 100% frozen (multimodal image understanding intact)
   │     • 23 FP32 LoopRes routers preserved (`loopres_adapter/` + `vllm-loopres/`)
   │     • Language-Only 4-pillar GRPO-RLVR FastLoRA (400 modules, 217.58M params)
   │       │
   │       └─► Per-token logit fusion (~6 µs/tok, 0 prompt bytes)
   │             [Tier 2: Subconscious 0-BP Memory (.axm)]    0.0 MB GPU VRAM
   │               • 137.44B logical bits (16.00 GiB SSD-mmap) from 4.00B curated tokens
   │               • 0 backpropagation (0% forgetting); built in 88.3s on 1× B200
   │
   ▼
Response (Offline, low-hallucination, token-efficient, $0 GPU knowledge expansion)
```

---

## Verified Hardware & Build Metrics (`AXIOM-0-27B v130`)

All figures below are **measured on NVIDIA B200 / Modal** under a strict `< $30` end-to-end budget, with logical bits, physical disk footprint, trained parameters, and runtime VRAM reported separately:

| Component | Metric | Verified Measurement |
| :--- | :--- | :--- |
| **Tier 1 Core** | Base Model | `sabicap/sabi-noema-1.5` (27B Dense + `LoopRes R=2`, 256K ctx, VLM) |
| **Tier 1 RLVR** | Language-Only `FastLoRA` | `400` modules, **`217.58M`** trainable params (`rank=32`, Vision & LoopRes frozen) |
| **Tier 1 RLVR** | Real Backward Peak VRAM | `51.81 GB` (`+0.85 GB` over `50.96 GB` BF16 load) / `60.93 GB` at `batch=32` |
| **Tier 1 RLVR** | Training Run | `49 opt steps` (`400` tasks / `1,600` rollouts, `149` active updates, `kl ~ 0.001–0.002`) |
| **Tier 2 `.axm`** | Logical Bit Capacity | **`137,438,953,472` (`137.44B`) logical bits** (`4 Tiers × 2^21 groups × 16,384 bits`) |
| **Tier 2 `.axm`** | 0-BP Build Speed (B200) | **`88.3s` total** on `4.00B` tokens (HH index `1.0s` = `4.0B tok/s`, 4-Tier SDM `23.4s`) |
| **Tier 2 `.axm`** | Disk & Runtime VRAM | `16.66 GiB` SSD-`mmap` (`4.00 GiB × 4` + index) · **`0.0 MB` GPU VRAM** |
| **Tier 3 `.bpack`** | Structured Memory | `400,000` docs (`1.83 GiB` across EN/Code/Math/JA) · **`0.0 MB` GPU VRAM** · `< 1 ms` |

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/heynegix/AXIOM-0.git
cd AXIOM-0
pip install -e .

# Optional (recommended for Tier-3 <1ms structured memory & v0.4.0 code what-if analysis):
cargo install --git https://github.com/Babelea/Babelea --locked
```

### 2. Run Full Three-Tier Inference (`Negix/AXIOM-0-27B`)
```python
from huggingface_hub import snapshot_download
from axiom0.runtime import Axiom0ThreeTierRuntime

repo_dir = snapshot_download("Negix/AXIOM-0-27B")
rt = Axiom0ThreeTierRuntime(repo_dir)

reply, meta = rt.generate_three_tier(
    "Explain how Gated DeltaNet avoids quadratic KV-cache growth.",
    temperature=0.6, top_p=0.95, top_k=20, max_new_tokens=2048,
)
print(reply)
print("Tier-2 (.axm) hits:", meta["tier2_axm"])
print("Tier-3 (Babelea):", meta["tier3_babelea"])
```

> **Thinking Mode Sampling**: Always use non-greedy sampling (`temperature=0.6, top_p=0.95, top_k=20`). Avoid greedy decoding (`do_sample=False`) when Thinking is enabled.

### 3. Expand Knowledge Offline (`$0` GPU Cost, Zero Retraining)
```bash
# Index any local codebase or documentation into a new Tier-3 .bpack shard (<1ms lookup, 0 MB VRAM)
babelea sync ./my_project ./AXIOM-0-27B/memory_babelea/my_project.bpack

# Deterministic code-change impact analysis (Babelea v0.4.0)
babelea what-if ./AXIOM-0-27B/memory_babelea/my_project.bpack "mount_shard_ring"
```

---

## Reproducing the `< $30` Modal Pipeline

All five stages are fully reproducible on Modal (`gpu="B200+"`, CUDA 13.1):

```bash
modal setup
modal secret create huggingface-secret HF_TOKEN=hf_your_write_token

# Step 0: Compatibility & VRAM Gate (~$0.90)
modal run scripts/modal_pipeline.py --step gate

# Step 1: 32-vCPU Corpus Sharding (4.0B tokens) + Babelea .bpack Build (~$1.90, 0 GPU)
modal run scripts/modal_pipeline.py --step prep --target-tokens 4000000000

# Step 2: 137.44B Logical-Bit 0-BP Base Memory (.axm) (~$0.20, 88s on B200 + 0-GPU HF Sync)
modal run scripts/modal_pipeline.py --step base_mem

# Step 3: Multi-Task Batched (batch=32) 4-Pillar GRPO-RLVR (hard budget cap $19.00)
modal run scripts/modal_pipeline.py --step rlvr --max-gpu-usd 19.0 --max-opt-steps 80 --max-new-tokens 1536 --ckpt-every 5

# Step 4: 0-GPU Packaging & Hugging Face Public Release (~$0.05)
modal run scripts/modal_pipeline.py --step eval_publish
modal run scripts/modal_pipeline.py --step sync_runtime

# Step 5 (Optional): Two-Lane Paired BF16 Benchmark + B&W Chart
modal run scripts/run_2lane_bench.py --mode quick --max-gpu-usd 4.50
python scripts/plot_bench_bw.py work/prod_v130/eval_results/axiom0_2lane_bench_v130.json
```

---

## Repository Structure

```text
AXIOM-0/
├── axiom0/
│   ├── __init__.py
│   ├── runtime.py                  # EdgeMmapBankV130, Axiom0Tier2LogitsProcessor, BabeleaBridge, Axiom0ThreeTierRuntime
│   ├── rlvr_data.py                # 4-pillar decontaminated RLVR loaders & deterministic verifiers
│   ├── tasks_suite.py              # Built-in 4-domain offline verification & tool/memory task suite
│   └── kernels/
│       └── axiom0_kernels_9g.cu    # Self-contained zero-#include NVRTC 9-Gram 1-Bit SDM CUDA kernels
├── scripts/
│   ├── modal_pipeline.py           # End-to-end <$30 Modal B200+ build & publish pipeline
│   ├── run_2lane_bench.py          # Paired BF16 2-lane benchmark runner (Base vs Lane A vs Lane B)
│   └── plot_bench_bw.py            # Swiss-Editorial pure B&W comparison chart generator
├── docs/
│   └── ARCHITECTURE.md             # Mathematical & systems specification
├── tests/
│   └── test_axiom0.py              # Offline unit & integration test suite
├── .github/workflows/ci.yml        # Automated CI verification
├── pyproject.toml
├── LICENSE                         # Apache 2.0
└── README.ja.md                    # Japanese documentation
```

---

## Honest Scope & Limitations

- **Logical bits ≠ dense LLM parameters**: `137.44B` logical bits are 1-bit associative memory switches (`16.00 GiB` on SSD) that fuse next-token scores without backpropagation. They excel at exact symbol/API/fact recall and zero-forgetting adaptation, **not** replacing deep multi-step gradient-trained reasoning circuits.
- **Scale boundaries**: On extreme long-horizon benchmarks dominated by 700B+ models emitting 200K+ thinking tokens (e.g., Terminal-Bench 4.1), a 27B core still faces raw reasoning-depth limits; AXIOM-0 targets the single-GPU offline Pareto frontier (reliability, low hallucination, instant memory assimilation, and token efficiency).
- **Tier-2 calibration**: Per-token logit fusion weights (`w_base`, `w_exact`) should be calibrated on held-out domain text with `strict_backoff=True` so low-order n-grams never inject noise into high-confidence predictions.

---

## License & Credits

- **License**: Apache 2.0 (see [LICENSE](LICENSE)).
- **Tier-1 Base Core**: [`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5) (`Qwen3.8-27B` + `LoopRes R=2`, Apache 2.0).
- **Tier-3 Structured Memory**: [`Babelea`](https://github.com/Babelea/Babelea) (MIT).
