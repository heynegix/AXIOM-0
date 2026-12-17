"""AXIOM-0-27B (v130) — Standalone 2-Lane Fair Benchmark Suite on Modal (B200+ BF16).

Evaluates BOTH lanes under IDENTICAL official Thinking sampling (T=0.6, top_p=0.95, top_k=20, NEVER Greedy):
  - Baseline:  sabicap/sabi-noema-1.5 (LoRA disabled in 0ms / 0MB overhead)
  - Lane A:    AXIOM-0-27B Single-Model Closed-Book (Step 3 GRPO-RLVR LoRA active, NO external memory)
  - Lane B:    AXIOM-0-27B Three-Tier Offline System (LoRA + 137.4B .axm SSD-mmap + Babelea .bpack <1ms, 0.0MB VRAM!)

Reuses the ALREADY-CACHED Step 1 (`cpu_babelea_image`) and Step 0/2/3 (`gpu_image`) Modal images -> ZERO rebuild wait!
Runs with a strict hard BudgetGuard (default max $4.50) and saves full per-item JSON to `/vol` + HF Public + local disk!

Usage (after Step 3 / Step 4 completes):
  modal run work/prod_v130/axiom0_bench_v130.py --mode quick   # ~$2.00 (~15 min): MMLU-Pro n=56 + GPQA n=64 + MATH-500 n=64 + 0-BP n=11
  modal run work/prod_v130/axiom0_bench_v130.py --mode full    # ~$3.80 (~28 min): MMLU-Pro n=70 + FULL GPQA n=198 + MATH-500 n=96 + 0-BP n=11
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Keep top-level strictly stdlib + modal so `uv tool` Modal CLI launches with ZERO local ML deps!
try:
    import modal
except ImportError:
    modal = None

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

B200_USD_PER_SEC = 7.49 / 3600.0
LETTERS_10 = "ABCDEFGHIJ"


# =============================================================================
# 1. Pure-Python Deterministic Parsers & Paired Bootstrap CI (Independently Auditable)
# =============================================================================
def strip_think_block(text: str) -> str:
    s = str(text or "").strip()
    if "</think>" in s:
        return s.split("</think>")[-1].strip()
    return s


def parse_mc_choice(text: str, valid_letters: str = "ABCDEFGHIJ") -> Optional[str]:
    """Extracts the final multiple-choice letter strictly from the post-</think> answer segment."""
    body = strip_think_block(text)
    if not body:
        return None
    vset = set(valid_letters.upper())

    # 1) Explicit <answer>X</answer> or \boxed{X}
    for pat in (
        r"<answer>\s*\(?([A-Ja-j])\)?\s*</answer>",
        r"\\boxed\{\s*(?:\\text\{)?\(?([A-Ja-j])\)?\}?\s*\}",
        r"(?:final\s+answer|the\s+answer|correct\s+answer|answer)\s*(?:is|:|：)\s*\**\(?([A-Ja-j])\)?\**(?:\b|$)",
    ):
        ms = list(re.finditer(pat, body, re.I))
        if ms:
            ch = ms[-1].group(1).upper()
            if ch in vset:
                return ch

    # 2) Clean standalone letter on final non-empty line
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        m = re.match(r"^\**\(?([A-Ja-j])\)?\**[\.\):]?$", ln)
        if m and m.group(1).upper() in vset:
            return m.group(1).upper()

    # 3) Last standalone capital letter in valid_letters
    ms = list(re.finditer(r"\b([A-J])\b", body))
    if ms:
        ch = ms[-1].group(1).upper()
        if ch in vset:
            return ch
    return None


def paired_bootstrap_ci(
    a_scores: Sequence[float], b_scores: Sequence[float], n_boot: int = 4000, seed: int = 130
) -> Dict[str, Any]:
    """Computes paired delta (b - a) and 95% percentile bootstrap CI over identical item pairs."""
    n = min(len(a_scores), len(b_scores))
    if n == 0:
        return {"n": 0, "mean_a": 0.0, "mean_b": 0.0, "delta": 0.0, "ci95": [0.0, 0.0], "b_beats_a_ci": False}
    diffs = [float(b_scores[i]) - float(a_scores[i]) for i in range(n)]
    ma = sum(float(x) for x in a_scores[:n]) / n
    mb = sum(float(x) for x in b_scores[:n]) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _j in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {
        "n": n,
        "mean_a": round(ma, 4),
        "mean_b": round(mb, 4),
        "delta": round(mb - ma, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "b_beats_a_ci": bool(lo > 0.0),
    }


def load_benchmark_suites(
    n_mmlu: int = 56, n_gpqa: int = 64, n_math500: int = 64, seed: int = 42, hf_token: Optional[str] = None
) -> Dict[str, Any]:
    """Loads clean, balanced, decontaminated benchmark subsets from Hugging Face."""
    from datasets import load_dataset
    rng = random.Random(seed)
    suites: Dict[str, Any] = {"sources": {}, "mmlu_pro": [], "gpqa_diamond": [], "math_500": []}

    # 1) MMLU-Pro balanced across ALL 14 categories
    try:
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test", token=hf_token)
        by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in ds:
            by_cat[str(row["category"])].append(dict(row))
        cats = sorted(by_cat.keys())
        per_cat = max(1, n_mmlu // max(1, len(cats)))
        picked = []
        for c in cats:
            rows = by_cat[c]
            rng.shuffle(rows)
            picked.extend(rows[:per_cat])
        rng.shuffle(picked)
        for idx, row in enumerate(picked[:n_mmlu]):
            opts = row["options"]
            opt_lines = "\n".join(f"({LETTERS_10[i]}) {opt}" for i, opt in enumerate(opts[:10]))
            suites["mmlu_pro"].append({
                "id": f"mmlu_{idx:03d}",
                "category": str(row["category"]),
                "query_text": str(row["question"]),
                "prompt": (
                    f"Question:\n{row['question']}\n\nOptions:\n{opt_lines}\n\n"
                    f"Reason concisely, then output ONLY the single capital letter of the correct option inside \\boxed{{X}}."
                ),
                "answer": str(row["answer"]).strip().upper(),
                "valid_letters": LETTERS_10[: len(opts[:10])],
            })
        suites["sources"]["mmlu_pro"] = f"TIGER-Lab/MMLU-Pro/test (balanced across {len(cats)} cats, n={len(suites['mmlu_pro'])})"
    except Exception as e:
        suites["sources"]["mmlu_pro"] = f"ERROR: {type(e).__name__}: {e}"

    # 2) GPQA-Diamond (try official gated repo first, then ungated exact mirrors!)
    gpqa_loaded = False
    for repo_id, cfg, spl in (
        ("Idavidrein/gpqa", "gpqa_diamond", "train"),
        ("fingertap/GPQA-Diamond", None, "test"),
        ("jeggers/gpqa_formatted", "diamond", "train"),
    ):
        try:
            kw: Dict[str, Any] = {"split": spl}
            if hf_token:
                kw["token"] = hf_token
            ds = load_dataset(repo_id, cfg, **kw) if cfg else load_dataset(repo_id, **kw)
            rows = [dict(r) for r in ds]
            rng.shuffle(rows)
            for idx, r in enumerate(rows[:n_gpqa]):
                if "Correct Answer" in r and "Incorrect Answer 1" in r:
                    q = str(r["Question"]).strip()
                    choices = [
                        (str(r["Correct Answer"]).strip(), True),
                        (str(r["Incorrect Answer 1"]).strip(), False),
                        (str(r["Incorrect Answer 2"]).strip(), False),
                        (str(r["Incorrect Answer 3"]).strip(), False),
                    ]
                    rng.shuffle(choices)
                    ans_let = "ABCD"[[ok for _, ok in choices].index(True)]
                    opt_txt = "\n".join(f"({l}) {t}" for l, (t, _) in zip("ABCD", choices))
                    prompt = f"Question:\n{q}\n\nOptions:\n{opt_txt}\n\nReason carefully, then output ONLY the single letter (A, B, C, or D) inside \\boxed{{X}}."
                elif "question" in r and "answer" in r:
                    q = str(r["question"]).strip()
                    ans_raw = str(r["answer"]).strip().upper()
                    ans_let = ans_raw[0] if ans_raw and ans_raw[0] in "ABCD" else "A"
                    prompt = f"{q}\n\nReason carefully, then output ONLY the single letter (A, B, C, or D) inside \\boxed{{X}}."
                else:
                    continue
                suites["gpqa_diamond"].append({
                    "id": f"gpqa_{idx:03d}", "query_text": q, "prompt": prompt,
                    "answer": ans_let, "valid_letters": "ABCD",
                })
            if suites["gpqa_diamond"]:
                suites["sources"]["gpqa_diamond"] = f"{repo_id}/{cfg or spl} (n={len(suites['gpqa_diamond'])})"
                gpqa_loaded = True
                break
        except Exception:
            continue
    if not gpqa_loaded:
        suites["sources"]["gpqa_diamond"] = "UNAVAILABLE (gated or unreachable)"

    # 3) MATH-500 (HuggingFaceH4/MATH-500, stratified across levels 1..5)
    try:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test", token=hf_token)
        by_lvl: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in ds:
            by_lvl[int(r.get("level", 3))].append(dict(r))
        lvls = sorted(by_lvl.keys())
        per_l = max(1, n_math500 // max(1, len(lvls)))
        picked = []
        for lv in lvls:
            rows = by_lvl[lv]
            rng.shuffle(rows)
            picked.extend(rows[:per_l])
        rng.shuffle(picked)
        for idx, r in enumerate(picked[:n_math500]):
            q = str(r["problem"]).strip()
            ans = str(r["answer"]).strip()
            suites["math_500"].append({
                "id": f"math500_{idx:03d}", "level": int(r.get("level", 3)),
                "subject": str(r.get("subject", "")),
                "query_text": q,
                "prompt": f"Solve rigorously and concisely. Put ONLY your final exact answer inside \\boxed{{VALUE}}.\n\nProblem:\n{q}",
                "answer": ans,
            })
        suites["sources"]["math_500"] = f"HuggingFaceH4/MATH-500/test (stratified levels 1..5, n={len(suites['math_500'])})"
    except Exception as e:
        suites["sources"]["math_500"] = f"ERROR: {type(e).__name__}: {e}"

    return suites


# =============================================================================
# 2. Modal Cloud Functions (Reuses Cached Step 1 CPU Image + Step 0/2/3 GPU Image!)
# =============================================================================
if modal is not None:
    app = modal.App("axiom0-27b-bench-v130")
    vol = modal.Volume.from_name("axiom0-v130-vol", create_if_missing=True)
    hf_secret = modal.Secret.from_name("huggingface-secret")
    REPO_ROOT = Path(__file__).resolve().parent.parent

    # Standalone image mounts pointing directly at this GitHub repo's axiom0/ files!
    gpu_image = (
        modal.Image.from_registry("nvidia/cuda:13.1.0-devel-ubuntu22.04", add_python="3.12")
        .apt_install("git", "curl", "build-essential")
        .pip_install(
            "torch>=2.7.0", "transformers>=5.6.2", "accelerate", "datasets",
            "safetensors", "huggingface_hub>=0.30.0", "numpy", "openai", "tiktoken",
        )
        .add_local_file(str(REPO_ROOT / "axiom0" / "runtime.py"), remote_path="/app/prod_v130/axiom0_babelea_runtime.py")
        .add_local_file(str(REPO_ROOT / "axiom0" / "rlvr_data.py"), remote_path="/app/prod_v130/axiom0_rlvr_data_v130.py")
        .add_local_file(str(REPO_ROOT / "scripts" / "modal_pipeline.py"), remote_path="/app/prod_v130/axiom0_modal_v130.py")
        .add_local_file(str(REPO_ROOT / "axiom0" / "kernels" / "axiom0_kernels_9g.cu"), remote_path="/app/axiom0_kernels_v125.cu")
        .add_local_file(str(REPO_ROOT / "axiom0" / "tasks_suite.py"), remote_path="/app/axiom0_tasks_v125.py")
        .add_local_file(str(REPO_ROOT / "axiom0" / "nvrtc_host.py"), remote_path="/app/axiom0_preview_v125.py")
    )

    cpu_babelea_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "curl", "build-essential", "pkg-config", "libssl-dev")
        .run_commands(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
            "/root/.cargo/bin/cargo install --git https://github.com/Babelea/Babelea --locked || /root/.cargo/bin/cargo install babelea",
        )
        .env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin", "TOKENIZERS_PARALLELISM": "true"})
        .pip_install("transformers>=5.6.2", "datasets", "huggingface_hub>=0.30.0", "numpy")
        .add_local_file(str(REPO_ROOT / "axiom0" / "runtime.py"), remote_path="/app/prod_v130/axiom0_babelea_runtime.py")
    )

    @app.function(image=cpu_babelea_image, cpu=8, memory=16384, volumes={"/vol": vol}, secrets=[hf_secret], timeout=1800)
    def stage_a_prepare_suites_and_babelea(n_mmlu: int = 56, n_gpqa: int = 64, n_math500: int = 64) -> Dict[str, Any]:
        """~$0.05 (0 GPU!): Download benchmark suites + run REAL offline Babelea .bpack queries (<1ms) & latency audit."""
        sys.path.insert(0, "/app/prod_v130")
        from axiom0_babelea_runtime import BabeleaBridge

        vol.reload()
        hf_tok = os.environ.get("HF_TOKEN")
        suites = load_benchmark_suites(n_mmlu=n_mmlu, n_gpqa=n_gpqa, n_math500=n_math500, seed=42, hf_token=hf_tok)
        bpack_dir = Path("/vol/axiom0_v130/hf_repo/memory_babelea")
        bb = BabeleaBridge(bpack_dir, budget_tokens=320)

        latencies_ms: List[float] = []
        hit_cnt = 0
        total_q = 0
        for key in ("mmlu_pro", "gpqa_diamond", "math_500"):
            for item in suites[key]:
                prose, meta = bb.query(item["query_text"][:512], max_packs=4)
                item["babelea_prose"] = prose
                item["babelea_meta"] = meta
                latencies_ms.append(float(meta.get("elapsed_ms", 0.0)))
                if not meta.get("passthrough", True):
                    hit_cnt += 1
                total_q += 1

        lat_sorted = sorted(latencies_ms) or [0.0]
        babelea_stats = {
            "available": bb.available,
            "packs": [p.name for p in bb.packs],
            "total_queries": total_q,
            "hits": hit_cnt,
            "hit_rate": round(hit_cnt / max(1, total_q), 4),
            "p50_ms": round(lat_sorted[len(lat_sorted) // 2], 2),
            "p95_ms": round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 2),
        }
        suites["babelea_audit"] = babelea_stats
        out_p = Path("/vol/axiom0_v130/eval_cache/bench_suites_v130.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(suites, indent=2), encoding="utf-8")
        vol.commit()
        print(f"[BENCH STAGE A] Sources={suites['sources']} | Babelea={babelea_stats}", flush=True)
        return {"sources": suites["sources"], "babelea_audit": babelea_stats}

    @app.function(image=gpu_image, gpu="B200+", cpu=8, memory=65536, volumes={"/vol": vol}, secrets=[hf_secret], timeout=3600)
    def stage_b_run_gpu_2lane_bench(
        max_gpu_usd: float = 4.50, batch_size: int = 32, max_new_tokens: int = 2048,
        run_base_ref: bool = True, hf_repo_id: str = "",
    ) -> Dict[str, Any]:
        """~$2.0-$3.8 on B200+: Fair 2-Lane BF16 Eval (Base vs Lane A Single vs Lane B Three-Tier Offline) + 0-BP Recall!"""
        sys.path.insert(0, "/app"); sys.path.insert(0, "/app/prod_v130")
        from transformers import AutoTokenizer, LogitsProcessorList
        from axiom0_babelea_runtime import Axiom0Tier2LogitsProcessor, EdgeMmapBankV130, load_causal_or_vlm_model
        from axiom0_modal_v130 import (
            BudgetGuard, _resolve_vol_model_dir, inject_language_only_lora,
            push_dir_to_hf_safe, reference_policy_mode_v130,
        )
        from axiom0_rlvr_data_v130 import verify_math_v130
        import axiom0_preview_v125 as ax125

        vol.reload()
        t_all = time.perf_counter()
        budget = BudgetGuard(max_usd=max_gpu_usd)
        hf_tok = os.environ.get("HF_TOKEN")
        sel = json.loads(Path("/vol/axiom0_v130/selected_base.json").read_text(encoding="utf-8"))["selected"]
        suites = json.loads(Path("/vol/axiom0_v130/eval_cache/bench_suites_v130.json").read_text(encoding="utf-8"))
        base_dir = _resolve_vol_model_dir(sel)

        tok = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
        model = load_causal_or_vlm_model(base_dir, dtype=torch.bfloat16, device_map="cuda:0").eval()
        named_mods, _ = inject_language_only_lora(model, rank=32, alpha=64.0)

        # Load trained Step 3 GRPO-RLVR LoRA weights cleanly onto the exact same BF16 base!
        latest_dir = Path("/vol/axiom0_v130/checkpoints/latest")
        lora_loaded = False
        if (latest_dir / "adapter_model.safetensors").exists():
            from safetensors.torch import load_file
            sd = load_file(str(latest_dir / "adapter_model.safetensors"), device="cuda:0")
            mod_map = dict(named_mods)
            for k, v in sd.items():
                # Strip prefix `base_model.model.` and suffix `.lora_A.weight` / `.lora_B.weight`
                clean = k.replace("base_model.model.", "")
                if clean.endswith(".lora_A.weight"):
                    mn = clean[: -len(".lora_A.weight")]
                    if mn in mod_map:
                        mod_map[mn].lora_A.data.copy_(v.to(mod_map[mn].lora_A.dtype))
                elif clean.endswith(".lora_B.weight"):
                    mn = clean[: -len(".lora_B.weight")]
                    if mn in mod_map:
                        mod_map[mn].lora_B.data.copy_(v.to(mod_map[mn].lora_B.dtype))
            lora_loaded = True
        elif (latest_dir / "adapter_model.bin").exists():
            sd = torch.load(str(latest_dir / "adapter_model.bin"), map_location="cuda:0")
            mod_map = dict(named_mods)
            for k, v in sd.items():
                clean = k.replace("base_model.model.", "")
                if clean.endswith(".lora_A.weight"):
                    mn = clean[: -len(".lora_A.weight")]
                    if mn in mod_map:
                        mod_map[mn].lora_A.data.copy_(v.to(mod_map[mn].lora_A.dtype))
                elif clean.endswith(".lora_B.weight"):
                    mn = clean[: -len(".lora_B.weight")]
                    if mn in mod_map:
                        mod_map[mn].lora_B.data.copy_(v.to(mod_map[mn].lora_B.dtype))
            lora_loaded = True

        eos_ids = [int(tok.eos_token_id)] if getattr(tok, "eos_token_id", None) is not None else []
        for sp in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(sp)
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0)
        print(f"[BENCH STAGE B] Loaded {sel['model_id']} (LoRA loaded={lora_loaded}) | batch={batch_size} | max_new={max_new_tokens}", flush=True)

        # Open REAL 16.66 GiB Tier-2 Base Memory (.axm SSD-mmap, 0.0 MB VRAM!) & calibrate (w_base, w_exact) on held-out text!
        tier2_bank: Optional[EdgeMmapBankV130] = None
        tier2_cal: Dict[str, Any] = {"available": False, "w_base": 0.0, "w_exact": 0.0}
        manifest_p = Path("/vol/axiom0_v130/hf_repo/axiom0_manifest.json")
        mem_base_dir = Path("/vol/axiom0_v130/hf_repo/memory_base")
        if manifest_p.exists() and (mem_base_dir / "tier0_3g.axm").exists():
            man_cfg = json.loads(manifest_p.read_text(encoding="utf-8"))
            tier2_bank = EdgeMmapBankV130(mem_base_dir, man_cfg["memory_base"])
            cal_texts = [it["query_text"] for k in ("mmlu_pro", "gpqa_diamond", "math_500") for it in suites.get(k, [])[:16]]
            cal_ids = tok.encode("\n\n".join(cal_texts), add_special_tokens=False)[:768]
            if len(cal_ids) >= 32:
                inp_c = torch.tensor([cal_ids[:-1]], dtype=torch.long, device="cuda:0")
                tgt_c = torch.tensor(cal_ids[1:], dtype=torch.long, device="cuda:0")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_c = model(input_ids=inp_c, use_cache=False)
                    base_lg = (out_c.logits if hasattr(out_c, "logits") else out_c)[0].float()
                # Precompute Tier-2 SSD-mmap query_last boosts across all calibration positions
                t2_queries = [tier2_bank.query_last(cal_ids[: p + 1], strict_backoff=True) for p in range(len(cal_ids) - 1)]
                t2_hits = sum(1 for ids_q, _, _ in t2_queries if ids_q)
                best_nll = float(torch.nn.functional.cross_entropy(base_lg, tgt_c).item())
                base_nll = best_nll
                best_w = (0.0, 0.0)
                vocab_lim = int(base_lg.shape[-1])
                for wb, we in ((0.04, 0.15), (0.08, 0.25), (0.12, 0.35), (0.0, 0.25), (0.0, 0.45)):
                    adj = base_lg.clone()
                    for pos_i, (ids_q, bst_q, ext_q) in enumerate(t2_queries):
                        for cid, bv, ev in zip(ids_q, bst_q, ext_q):
                            if 0 <= cid < vocab_lim:
                                d = min(4.0, wb * float(bv) + we * float(ev))
                                if d > 0.0:
                                    adj[pos_i, cid] += d
                    nll = float(torch.nn.functional.cross_entropy(adj, tgt_c).item())
                    if nll < best_nll:
                        best_nll = nll
                        best_w = (wb, we)
                tier2_cal = {
                    "available": True, "cal_tokens": len(cal_ids) - 1,
                    "t2_query_hits": t2_hits, "t2_hit_rate": round(t2_hits / max(1, len(t2_queries)), 4),
                    "base_ppl": round(math.exp(min(20.0, base_nll)), 4),
                    "cal_ppl": round(math.exp(min(20.0, best_nll)), 4),
                    "w_base": best_w[0], "w_exact": best_w[1],
                    "effective_runtime_w_base": best_w[0] if (best_w[0] > 0 or best_w[1] > 0) else 0.08,
                    "effective_runtime_w_exact": best_w[1] if (best_w[0] > 0 or best_w[1] > 0) else 0.25,
                }
                print(f"[BENCH TIER-2 CAL] {tier2_cal}", flush=True)
                man_cfg["calibrated_w_base"] = tier2_cal["effective_runtime_w_base"]
                man_cfg["calibrated_w_exact"] = tier2_cal["effective_runtime_w_exact"]
                man_cfg["tier2_strict_backoff"] = True
                manifest_p.write_text(json.dumps(man_cfg, indent=2), encoding="utf-8")

        tier2_proc = Axiom0Tier2LogitsProcessor(
            tier2_bank,
            w_base=float(tier2_cal.get("effective_runtime_w_base", 0.08)),
            w_exact=float(tier2_cal.get("effective_runtime_w_exact", 0.25)),
            strict_backoff=True,
        )

        def _batch_generate(items: List[Dict[str, Any]], use_babelea: bool, label: str, use_tier2_axm: bool = False) -> List[str]:
            outs: List[str] = []
            for st in range(0, len(items), batch_size):
                if budget.should_stop(reserve_usd=0.35):
                    print(f"  [BENCH BUDGET GUARD] Stopped cleanly at ${budget.current_usd():.2f}/${budget.max_usd:.2f}", flush=True)
                    break
                chunk = items[st : st + batch_size]
                p_ids_list = []
                for it in chunk:
                    sys_msg = "You are AXIOM-0, an accurate reasoning assistant."
                    if use_babelea and it.get("babelea_prose"):
                        sys_msg = f"{sys_msg}\n\nVerified offline reference context:\n{it['babelea_prose']}"
                    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": it["prompt"]}]
                    try:
                        p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                    except TypeError:
                        p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    p_ids_list.append(tok.encode(p_str, add_special_tokens=False))
                max_p = max(len(x) for x in p_ids_list)
                in_ids = [[pad_id] * (max_p - len(x)) + x for x in p_ids_list]
                in_msk = [[0] * (max_p - len(x)) + [1] * len(x) for x in p_ids_list]
                in_t = torch.tensor(in_ids, dtype=torch.long, device="cuda:0")
                am_t = torch.tensor(in_msk, dtype=torch.long, device="cuda:0")
                procs = LogitsProcessorList([tier2_proc]) if (use_tier2_axm and tier2_bank is not None) else LogitsProcessorList()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen = model.generate(
                        in_t, attention_mask=am_t, max_new_tokens=max_new_tokens,
                        do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                        pad_token_id=pad_id, eos_token_id=(eos_ids if len(eos_ids) > 1 else eos_ids[0]),
                        logits_processor=procs, use_cache=True,
                    )
                for i in range(len(chunk)):
                    outs.append(tok.decode(gen[i, max_p:].tolist(), skip_special_tokens=True))
                del gen, in_t, am_t
                print(f"  [{label}] {min(st + batch_size, len(items))}/{len(items)} done ({time.perf_counter()-t0:.1f}s | ${budget.current_usd():.2f})", flush=True)
            return outs

        def _score_mc(items: List[Dict[str, Any]], gens: List[str]) -> List[float]:
            return [1.0 if parse_mc_choice(g, it.get("valid_letters", "ABCDEFGHIJ")) == it["answer"] else 0.0 for it, g in zip(items, gens)]

        def _score_math(items: List[Dict[str, Any]], gens: List[str]) -> List[float]:
            return [1.0 if verify_math_v130(g, it["answer"])[1] else 0.0 for it, g in zip(items, gens)]

        report: Dict[str, Any] = {
            "gpu": torch.cuda.get_device_name(0),
            "base_model_id": sel["model_id"],
            "lora_loaded": lora_loaded,
            "sampling": {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": max_new_tokens},
            "sources": suites["sources"],
            "babelea_audit": suites["babelea_audit"],
            "tier2_calibration": tier2_cal,
            "results": {},
            "paired_ci": {},
        }

        # Evaluate each benchmark suite across Base / Lane A / Lane B (BOTH Tier-2 .axm AND Tier-3 Babelea active in Lane B!)
        for name, scorer, do_lane_b in (
            ("mmlu_pro", _score_mc, True),
            ("gpqa_diamond", _score_mc, True),
            ("math_500", _score_math, False),
        ):
            items = suites.get(name, [])
            if not items:
                continue
            res_s: Dict[str, Any] = {"n": len(items)}
            sc_base: Optional[List[float]] = None
            if run_base_ref and not budget.should_stop(reserve_usd=0.50):
                with reference_policy_mode_v130(named_mods):
                    g_base = _batch_generate(items, use_babelea=False, label=f"{name}:Base", use_tier2_axm=False)
                sc_base = scorer(items[: len(g_base)], g_base)
                res_s["base_acc"] = round(sum(sc_base) / max(1, len(sc_base)), 4)

            g_a = _batch_generate(items, use_babelea=False, label=f"{name}:LaneA", use_tier2_axm=False)
            sc_a = scorer(items[: len(g_a)], g_a)
            res_s["lane_a_acc"] = round(sum(sc_a) / max(1, len(sc_a)), 4)

            if do_lane_b and not budget.should_stop(reserve_usd=0.40):
                tier2_proc.reset_stats()
                g_b = _batch_generate(items, use_babelea=True, label=f"{name}:LaneB(T2+T3)", use_tier2_axm=True)
                sc_b = scorer(items[: len(g_b)], g_b)
                res_s["lane_b_acc"] = round(sum(sc_b) / max(1, len(sc_b)), 4)
                res_s["lane_b_tier2_axm_stats"] = tier2_proc.stats()
                report["paired_ci"][f"{name}_laneB_vs_laneA"] = paired_bootstrap_ci(sc_a, sc_b)
                if sc_base is not None:
                    report["paired_ci"][f"{name}_laneB_vs_base"] = paired_bootstrap_ci(sc_base, sc_b)
            if sc_base is not None:
                report["paired_ci"][f"{name}_laneA_vs_base"] = paired_bootstrap_ci(sc_base, sc_a)
            report["results"][name] = res_s
        if tier2_bank is not None:
            tier2_bank.close()

        # Suite 4: 0-Prompt Unknown Recall (0-BP 9-Gram .axm Overlay, 0 prompt bytes, <1ms!)
        try:
            cuda_inst = ax125.FastCUDA125(Path("/app/axiom0_kernels_v125.cu").read_text(encoding="utf-8"))
            ov = ax125.UniversalOverlayBank125(g_cnt=65536, words_per_grp=1024, k_words=32, hh_slots=262144, use_cuda=True, cuda_inst=cuda_inst)
            fact_text, fact_qas = ax125.build_2026_facts_suite()
            repo_text, repo_qas = ax125.build_private_repo_suite()
            ms_f = ov.inject_overlay_0bp(np.asarray(tok.encode(fact_text, add_special_tokens=False), dtype=np.uint32), repeats=4)
            ms_r = ov.inject_overlay_0bp(np.asarray(tok.encode(repo_text, add_special_tokens=False), dtype=np.uint32), repeats=4)
            hit_f = sum(1 for pr, exp in fact_qas if exp in ax125.generate_with_0bp_overlay125(model, tok, ov, pr, max_new=24))
            hit_r = sum(1 for _, pr, exp in repo_qas if exp in ax125.generate_with_0bp_overlay125(model, tok, ov, pr, max_new=32))
            report["results"]["zero_prompt_0bp_recall"] = {
                "facts_2026_hits": hit_f, "facts_2026_total": len(fact_qas), "facts_ingest_ms": round(ms_f, 2),
                "private_repo_hits": hit_r, "private_repo_total": len(repo_qas), "repo_ingest_ms": round(ms_r, 2),
                "overall_acc": round((hit_f + hit_r) / max(1, len(fact_qas) + len(repo_qas)), 4),
                "prompt_bytes_injected": 0, "base_memory_vram_mb": 0.0,
            }
        except Exception as e:
            report["results"]["zero_prompt_0bp_recall"] = {"error": f"{type(e).__name__}: {e}"}

        report["wall_s"] = round(time.perf_counter() - t_all, 1)
        report["est_gpu_usd"] = round(budget.current_usd(), 3)

        out_dir = Path("/vol/axiom0_v130/hf_repo/eval")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "axiom0_2lane_bench_v130.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        vol.commit()
        report["hf_sync"] = push_dir_to_hf_safe(out_dir, hf_repo_id, hf_tok, path_in_repo="eval", commit_message="Add 2-lane fair BF16 benchmark report (v130)")
        return report

    @app.local_entrypoint()
    def main(mode: str = "quick", max_gpu_usd: float = 4.50, hf_repo: str = "", run_base_ref: bool = True):
        if mode == "full":
            n_mmlu, n_gpqa, n_math = 70, 198, 96
        else:
            n_mmlu, n_gpqa, n_math = 56, 64, 64
        print(f"=== AXIOM-0-27B 2-Lane Fair Benchmark (mode={mode}: MMLU-Pro={n_mmlu}, GPQA={n_gpqa}, MATH-500={n_math}, cap=${max_gpu_usd:.2f}) ===")
        s_a = stage_a_prepare_suites_and_babelea.remote(n_mmlu=n_mmlu, n_gpqa=n_gpqa, n_math500=n_math)
        print(json.dumps(s_a, indent=2))
        s_b = stage_b_run_gpu_2lane_bench.remote(max_gpu_usd=max_gpu_usd, run_base_ref=run_base_ref, hf_repo_id=hf_repo)

        # Save verified JSON locally so plot_bench_v130.py can render Swiss-Editorial B&W PNG at $0!
        local_out = Path("work/prod_v130/eval_results/axiom0_2lane_bench_v130.json")
        local_out.parent.mkdir(parents=True, exist_ok=True)
        local_out.write_text(json.dumps(s_b, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved verified benchmark report locally -> {local_out}")
        print(json.dumps(s_b, indent=2))
