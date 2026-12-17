# AXIOM-0（日本語ドキュメント）

**単一 GPU・完全オフライン完結の三層マルチモーダル知能アーキテクチャ**
*「推論する脳（27B）」と「記憶する脳（137.44B 論理ビット `.axm` ＋ 埋め込みゼロ構造化記憶 `.bpack`）」を物理分離し、記憶層の推論時 GPU VRAM 消費を **`0.0 MB`** に抑える設計です。*

- **公開モデル（Hugging Face）**: [Negix/AXIOM-0-27B](https://huggingface.co/Negix/AXIOM-0-27B)
- **詳細仕様書**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **英語版 README**: [README.md](README.md)

---

## 三層アーキテクチャ概要

1. **第 1 層（推論・VLM 頭脳）**：`sabicap/sabi-noema-1.5`（27B 64 層ハイブリッド＋`LoopRes R=2` 23 FP32 ルーター＋27 層 Vision エンコーダ凍結）に対し、言語層 400 モジュール（`217.58M`）のみを 4 柱 GRPO-RLVR で強化。
2. **第 2 層（サブ意識 0-BP 記憶・`.axm`）**：9-Gram（3/5/7/9-Gram 4 階層）1-Bit 疎分散記憶。`4.00B` トークンから **勾配ゼロ（`88.3 秒`）** で **`137.44B` 論理ビット（`16.66 GiB` SSD-`mmap`）** を構築。推論時 VRAM **`0.0 MB`**・プロンプト **`0 バイト`** で毎トークンのロジットへ直結（約 `6 µs/tok`）。
3. **第 3 層（顕在・連想記憶・`Babelea .bpack`）**：純 Rust 製・ニューラル重み 0・埋め込みモデル完全ゼロの構造化記憶（`< 1 ms`, VRAM **`0.0 MB`**）。無関係クエリは `0 tok` パススルー、矛盾自動上書き（`superseded_by`）やコード影響解析（`what-if`）に対応。

---

## 実測ハイライト（NVIDIA B200 / Modal 総額 `< $30`）

- **Step 0（互換性ゲート）**：BF16 ロード `50.96 GB` → Language-Only FastLoRA (`217.58M`) 実 Backward ピーク **`51.81 GB`（増分 `+0.85 GB`）**
- **Step 1（CPU 前処理＋Babelea）**：`4.00B` トークン（英語教育・コード・数学・日本語 Wikipedia）＋ 40 万文書 `.bpack`（`1.83 GiB`）を GPU 0 円で生成
- **Step 2（0-BP 137.44B 論理ビット構築）**：HH 索引 **`1.0 秒`（`40 億 tok/s`）** ＋ 4-Tier SDM GPU 計算 **`23.4 秒`**（全体 **`88.3 秒`**）
- **Step 3（GRPO-RLVR）**：`batch=32`（8 問 × 4 軌跡）で `49 opt steps`（400 問 / 1,600 軌跡、`kl ~ 0.001–0.002`、ピーク `60.93 GB`）

---

## クイックスタート

```bash
pip install -e .
# 任意（第3層 Babelea <1ms 検索＆コード影響解析用）
cargo install --git https://github.com/Babelea/Babelea --locked
```

```python
from huggingface_hub import snapshot_download
from axiom0.runtime import Axiom0ThreeTierRuntime

repo_dir = snapshot_download("Negix/AXIOM-0-27B")
rt = Axiom0ThreeTierRuntime(repo_dir)
reply, meta = rt.generate_three_tier(
    "Gated DeltaNet と通常の Self-Attention の違いを簡潔に説明して。",
    temperature=0.6, top_p=0.95, top_k=20, max_new_tokens=2048,
)
print(reply)
print("Tier-2 発火統計:", meta["tier2_axm"])
```

## ライセンス
Apache 2.0（詳細は [LICENSE](LICENSE) を参照）。
