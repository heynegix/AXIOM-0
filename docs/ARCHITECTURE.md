# AXIOM-0 Architecture & Systems Specification

## 1. Design Philosophy: Physical Separation of Reasoning and Memory

Standard monolithic LLMs store both **procedural reasoning circuits** and **declarative world knowledge** inside the same dense/MoE floating-point weight matrices. Scaling factual capacity therefore forces multi-hundred-billion-parameter footprints onto multi-GPU servers.

**AXIOM-0** decouples these functions across three independent tiers:

1. **Tier 1 (Reasoning Core — Gradient-Trained, Compact)**
   - Backbone: `sabicap/sabi-noema-1.5` (`Qwen3_5ForConditionalGeneration`, 27B Dense, 64 layers = 48 Gated DeltaNet `linear_attention` + 16 `full_attention` in a `3:1` pattern, 256K native context, 27-layer Vision encoder).
   - Recurrent reasoning depth: `LoopRes (R=2)` preserves 23 FP32 router tensors (`loopres_adapter/`) for a routed second pass through middle layers (`L16..48`), compressing output verbosity while raising effective depth.
   - Multimodal preservation: `inject_language_only_lora()` freezes `visual.*`, `vision.*`, `lm_head`, and `loopres` completely, attaching `FastLoRA (rank=32, alpha=64.0)` exclusively to 400 language projections (`217.58M` trainable params).
   - Reference-policy KL regularization without duplicate VRAM: `reference_policy_mode_v130()` temporarily toggles `FastLoRALinear.enabled = False` to compute exact base log-probabilities with **0 MB extra memory**.

2. **Tier 2 (Subconscious 0-BP Memory — 9-Gram 1-Bit SDM `.axm`)**
   - Hash chain: 4 tiers over trailing 2, 4, 6, and 8 tokens (`3-gram`, `5-gram`, `7-gram`, `9-gram`) using deterministic bijective 32-bit mixing (`mix125`), supporting up to `2^24` (16.7M) vocabulary IDs packed as `(tok_id << 8) | count`.
   - Capacity math (`v130` production):
     - `4 Tiers × 2^21 groups × 16,384 bits/group = 2^37 = 137,438,953,472` (**`137.44B`**) logical bits.
     - Packed 1-bit disk footprint: `4.00 GiB × 4 = 16.00 GiB` (`tier0_3g.axm` .. `tier3_9g.axm`), staying cleanly under Hugging Face's `5 GB/file` threshold, plus `640 MiB` `hh_index.bin` and `32 MiB` `grp_cnt.u32` (`16.66 GiB` total).
     - Build memory: Abelian 16-bit×2 packed accumulator (`64.0 GiB` per tier) built tier-by-tier in B200 192 GB HBM (`84 GiB` peak including `14.90 GiB` prefetched tokens), yielding `88.3s` end-to-end build time (`1.0s` HH index at `4.0B tok/s`, `23.4s` across all 4 SDM tiers).
   - Non-saturation SNR regime: `4.00B` tokens across `2,097,152` groups yields `~1,900` updates/group on average — preserving crisp 1-bit majority signs for rare code symbols, APIs, and multilingual phrases.
   - Strict Hierarchical Early-Exit Backoff (`order = {3, 2, 1, 0}`): if a high-order context (e.g. 9-gram / 7-gram) achieves `prob >= 0.45`, lower noisy tiers are skipped completely.
   - Per-token logit fusion: `Axiom0Tier2LogitsProcessor` queries `EdgeMmapBankV130` directly from SSD-`mmap` (**`0.0 MB` GPU VRAM**, `0` prompt bytes) and fuses `min(max_delta, w_base * boost + w_exact * exact)` into next-token logits.

3. **Tier 3 (Explicit Structured Memory — `Babelea` `.bpack`)**
   - Pure Rust (`Babelea v0.4.0 Σ`, MIT, `0` external crates, `0` neural/embedding weights).
   - Sub-millisecond SSD-`mmap` lookup (`< 1 ms`, `0.0 MB` GPU VRAM) with Block-Max WAND, 2–3 hop entity graphs, Japanese/English phonetic indexing, contradiction resolution (`superseded_by`), Biba integrity quarantine (`--trust-tier L2Verified`), deterministic counterfactual `what-if` code impact tracing, and `passthrough: true` (`0` tokens injected on unmatched queries).
   - Infinitely expandable offline on CPU at `$0` GPU cost by dropping additional `.bpack` shards into `memory_babelea/`.

## 2. Stabilized 4-Pillar GRPO-RLVR

- Multi-task simultaneous left-padded batched rollout (`8 tasks × 4 rollouts = batch 32`) on B200 BF16 (`peak 60.93 GB / 192 GB`), achieving `~152s` generation + `~12s` backward per 8-task optimizer step.
- Official non-greedy Thinking sampling (`temperature=0.6, top_p=0.95, top_k=20`), `lr=1.5e-5` with cosine schedule, `beta_kl=0.06` (`kl` stabilized at `0.001–0.002`), and 3-second POSIX timeout sandboxing for executable Python unit-test rewards.
- Deterministic verifiers across 4 pillars: Hard Math (`\boxed{}`, `<answer>`, `Answer:`, rational equivalence), Executable Python Code Sandbox, Long-CoT Reasoning, and Parallel Tool Calling / `KnownUnknownBoundary (U4)` anti-hallucination abstention.

## 3. Four-Part Metric Accounting

| Metric Category | Definition | `AXIOM-0-27B (v130)` |
| :--- | :--- | :---: |
| **Logical Bits** | Total 1-bit associative cells across Tier-2 tables | `137.44B` Base (+ `2.15B` Overlay) |
| **Committed Disk Footprint** | Physical serialized bytes on SSD (`mmap`) | `16.66 GiB` (`.axm`) + `1.83 GiB` (`.bpack`) |
| **Independently Trained Params** | Gradient-updated trainable weights | `217.58M` (`FastLoRA rank=32`) |
| **Runtime GPU VRAM** | Resident GPU memory during inference | `~17–20 GB` INT4 Core + **`0.0 MB`** Memory |
