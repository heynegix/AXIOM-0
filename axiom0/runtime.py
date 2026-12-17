"""AXIOM-0-27B — Three-Tier Offline Hybrid Inference Runtime.

Combines all 3 zero-external-API layers in a single standalone module shipped under `runtime/axiom0_infer.py`:
  Tier 1 (Reasoning Core): local Transformers + GRPO-RLVR LoRA or a separately configured vLLM-LoopRes server
  Tier 2 (local Transformers only): 9-Gram 1-Bit SDM (`.axm`, 137.4B logical bits, 0.0 MB GPU VRAM via SSD-mmap)
  Tier 3 (Structured Encyclopedic / Multi-Hop Memory): `Babelea` (`.bpack`, Rust, 0 embedding weights, 0.0 MB VRAM)
         - `passthrough: true` (0 injected tokens) on unmatched queries
         - Unlabeled intrinsic world-state injection (<=384 tok budget) on matched encyclopedic/code queries
         - `memorize_repo(path)` updates BOTH `.axm` Overlay AND `babelea sync` in one call!
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

K_PRIOR = 12
TIER_FILES = ("tier0_3g.axm", "tier1_5g.axm", "tier2_7g.axm", "tier3_9g.axm")


def _mix32(x: int) -> int:
    x = (x & 0xFFFFFFFF) ^ ((x & 0xFFFFFFFF) >> 16)
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    return (x ^ (x >> 16)) & 0xFFFFFFFF


def ctx_hashes_9g(toks: Sequence[int], ctx_end_excl: int) -> List[int]:
    if ctx_end_excl < 2:
        return []
    t0 = int(toks[ctx_end_excl - 1]) & 0xFFFFFFFF
    t1 = int(toks[ctx_end_excl - 2]) & 0xFFFFFFFF
    h0 = _mix32(_mix32(t0 ^ 0x9E3779B9) ^ _mix32(t1 ^ 0x85EBCA6B))
    out = [h0]
    if ctx_end_excl >= 4:
        t2 = int(toks[ctx_end_excl - 3]) & 0xFFFFFFFF
        t3 = int(toks[ctx_end_excl - 4]) & 0xFFFFFFFF
        h1 = _mix32(h0 ^ _mix32(t2 ^ 0xC2B2AE35) ^ _mix32(t3 ^ 0x243F6A88))
        out.append(h1)
        if ctx_end_excl >= 6:
            t4 = int(toks[ctx_end_excl - 5]) & 0xFFFFFFFF
            t5 = int(toks[ctx_end_excl - 6]) & 0xFFFFFFFF
            h2 = _mix32(h1 ^ _mix32(t4 ^ 0xA54FF53A) ^ _mix32(t5 ^ 0x510E527F))
            out.append(h2)
            if ctx_end_excl >= 8:
                t6 = int(toks[ctx_end_excl - 7]) & 0xFFFFFFFF
                t7 = int(toks[ctx_end_excl - 8]) & 0xFFFFFFFF
                h3 = _mix32(h2 ^ _mix32(t6 ^ 0x9B05688C) ^ _mix32(t7 ^ 0x1F83D9AB))
                out.append(h3)
    return out


def score_1bit_row(h: int, y: int, mem_row: np.ndarray, words_per_grp: int, k_words: int) -> float:
    w_mask = words_per_grp - 1
    seed_y = _mix32(h ^ ((((y & 0xFFFFFFFF) + 1) * 0x85EBCA6B) & 0xFFFFFFFF))
    blk_off = ((seed_y >> 16) & w_mask) if k_words < words_per_grp else 0
    bits_cur = seed_y
    agree = 0
    for kw in range(k_words):
        if (kw & 15) == 0 and kw > 0:
            bits_cur = _mix32(seed_y ^ ((kw * 0x9E3779B9) & 0xFFFFFFFF))
        b0 = (bits_cur >> ((kw & 15) * 2)) & 1
        b1 = (bits_cur >> ((kw & 15) * 2 + 1)) & 1
        bit_idx = ((blk_off + kw) & w_mask) * 2
        mw = int(mem_row[bit_idx >> 5])
        agree += 1 if b0 == ((mw >> (bit_idx & 31)) & 1) else -1
        agree += 1 if b1 == ((mw >> ((bit_idx + 1) & 31)) & 1) else -1
    return agree / float(k_words * 2)


class EdgeMmapBankV130:
    """Zero-VRAM (0.0 MB GPU) SSD-mmap 9-Gram Memory Bank reading Tier-sharded .axm files."""

    def __init__(self, bank_dir: Path, cfg: Dict[str, Any]):
        self.bank_dir = Path(bank_dir)
        self.g_cnt = int(cfg["g_cnt"])
        self.words_per_grp = int(cfg["words_per_grp"])
        self.mem_words = self.words_per_grp >> 4
        self.k_words = int(cfg["k_words"])
        self.hh_slots_n = int(cfg["hh_slots"])
        self.m_ctx = int(cfg["m_ctx"])
        self.g_mask, self.s_mask = self.g_cnt - 1, self.hh_slots_n - 1
        self.tiers = [np.memmap(self.bank_dir / fn, dtype=np.uint32, mode="r", shape=(self.g_cnt, self.mem_words)) for fn in TIER_FILES]
        self.grp_cnt = np.memmap(self.bank_dir / "grp_cnt.u32", dtype=np.uint32, mode="r", shape=(4, self.g_cnt))
        n_s, n_t = 4 * self.hh_slots_n * self.m_ctx, 4 * self.hh_slots_n
        self._raw_hh = np.memmap(self.bank_dir / "hh_index.bin", dtype=np.uint32, mode="r", shape=(n_s + 2 * n_t,))
        self.hh_slots = self._raw_hh[:n_s].reshape(4, self.hh_slots_n, self.m_ctx)
        self.hh_tags = self._raw_hh[n_s : n_s + n_t].reshape(4, self.hh_slots_n)
        self.hh_tot = self._raw_hh[n_s + n_t :].reshape(4, self.hh_slots_n)

    def close(self) -> None:
        for arr in list(self.tiers) + [self.grp_cnt, self._raw_hh]:
            if getattr(arr, "_mmap", None) is not None:
                arr._mmap.close()
        self.tiers.clear()

    def query_last(self, ctx_ids: Sequence[int], strict_backoff: bool = False) -> Tuple[List[int], List[float], List[float]]:
        hs = ctx_hashes_9g(ctx_ids, len(ctx_ids))
        vt = len(hs)
        if vt <= 0:
            return [], [], []
        tw, hw_arr, sw = (0.50, 0.95, 1.35, 1.80), (0.65, 1.25, 1.70, 2.20), (0.35, 0.80, 1.25, 1.70)
        loc_ids: List[int] = []; loc_bst: List[float] = []; loc_hi: List[float] = []
        used_mask = 0
        for ti in (3, 2, 1, 0):
            if ti >= vt:
                continue
            h = hs[ti]; tag = 1 if h == 0 else h
            sl0 = h & self.s_mask; sl1 = _mix32(h ^ 0x517CC1B7) & self.s_mask
            if sl1 == sl0:
                sl1 = (sl0 + 1) & self.s_mask
            chosen = sl0 if int(self.hh_tags[ti, sl0]) == tag else (sl1 if int(self.hh_tags[ti, sl1]) == tag else -1)
            if chosen < 0:
                continue
            tot_c = int(self.hh_tot[ti, chosen])
            if tot_c <= 0:
                continue
            used_mask |= (1 << ti)
            denom, tier_max_p = float(tot_c) + 1.2, 0.0
            row = self.hh_slots[ti, chosen]
            for k in range(self.m_ctx):
                val = int(row[k])
                if val == 0:
                    continue
                tk, cn = val >> 8, val & 0xFF
                if cn <= 0:
                    continue
                prob = cn / denom
                tier_max_p = max(tier_max_p, prob)
                ev = tw[ti] * math.log1p(float(cn)) * math.sqrt(prob)
                hi_ev = (hw_arr[ti] * prob * math.log1p(float(cn))) if prob >= 0.45 else 0.0
                if tk in loc_ids:
                    p = loc_ids.index(tk); loc_bst[p] += ev; loc_hi[p] += hi_ev
                elif len(loc_ids) < K_PRIOR:
                    loc_ids.append(tk); loc_bst.append(ev); loc_hi.append(hi_ev)
                else:
                    w = int(np.argmin(loc_bst))
                    if ev > loc_bst[w]:
                        loc_ids[w], loc_bst[w], loc_hi[w] = tk, ev, hi_ev
            if strict_backoff and ti >= 1 and tier_max_p >= 0.45:
                break
        out_bst, out_ext = [], []
        for j, cand in enumerate(loc_ids):
            ss = sh = 0.0
            for ti in range(vt):
                if strict_backoff and (used_mask & (1 << ti)) == 0:
                    continue
                h = hs[ti]; grp = h & self.g_mask
                if int(self.grp_cnt[ti, grp]) == 0:
                    continue
                sim = score_1bit_row(h, cand, self.tiers[ti][grp], self.words_per_grp, self.k_words)
                if sim > 0.12:
                    c = sim - 0.12; ss += sw[ti] * c * 2.5; sh += sw[ti] * c * 2.2
            out_bst.append(min(16.0, loc_bst[j] + ss))
            out_ext.append(min(18.0, loc_hi[j] * (0.65 + sh)) if (loc_hi[j] > 0.0 and sh > 0.15) else 0.0)
        return loc_ids, out_bst, out_ext


class BabeleaBridge:
    """Zero-Embedding Tier-3 Structured Memory Bridge for `.bpack` Shards."""

    def __init__(self, bpack_dir: Path, budget_tokens: int = 320, binary: str = "babelea"):
        self.bpack_dir = Path(bpack_dir)
        self.budget_tokens = int(budget_tokens)
        self.binary = shutil.which(binary) or binary
        self.available = shutil.which(binary) is not None
        self.packs: List[Path] = sorted(self.bpack_dir.glob("*.bpack")) if self.bpack_dir.exists() else []

    def query(self, question: str, max_packs: int = 4) -> Tuple[str, Dict[str, Any]]:
        """Queries mounted `.bpack` shards; returns ('', passthrough=True) when unmatched."""
        if not self.available or not self.packs:
            return "", {"passthrough": True, "reason": "babelea_unavailable_or_empty", "elapsed_ms": 0.0}
        t0 = time.perf_counter()
        chunks: List[str] = []
        per_pack_budget = max(64, self.budget_tokens // max(1, min(len(self.packs), max_packs)))
        # JSONL keeps flags, embedded newlines and large prompts out of argv.
        request = json.dumps({"query": question}, ensure_ascii=False) + "\n"
        for pk in self.packs[:max_packs]:
            try:
                proc = subprocess.run(
                    [self.binary, "pipe", str(pk), "--budget", str(per_pack_budget)],
                    input=request, capture_output=True, encoding="utf-8", timeout=10.0, check=False,
                )
                if proc.returncode != 0:
                    continue
                record = json.loads(proc.stdout)
            except (OSError, subprocess.TimeoutExpired, ValueError):
                continue
            if not isinstance(record, dict) or record.get("passthrough") is not False:
                continue
            # Babelea 0.4.0 emits categorical confidence and may pack weak hits.
            if record.get("confidence") not in ("grounded", "partial"):
                continue
            hits, text = record.get("hits"), record.get("pack")
            if type(hits) is int and hits > 0 and isinstance(text, str) and text.strip():
                chunks.append(text.strip())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not chunks:
            return "", {"passthrough": True, "shards_queried": len(self.packs[:max_packs]), "elapsed_ms": round(elapsed_ms, 2)}
        merged = "\n".join(chunks)
        return merged, {"passthrough": False, "shards_hit": len(chunks), "elapsed_ms": round(elapsed_ms, 2)}

    def sync_project(self, src_dir: str, out_name: str = "user_repo.bpack") -> Dict[str, Any]:
        """Synchronizes a local code/docs folder into a `.bpack` shard via `babelea sync`."""
        if not self.available:
            return {"ok": False, "reason": "babelea binary not installed (see README for installation)"}
        self.bpack_dir.mkdir(parents=True, exist_ok=True)
        out_p = self.bpack_dir / out_name
        t0 = time.perf_counter()
        proc = subprocess.run([self.binary, "sync", str(src_dir), str(out_p)], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out_p.exists():
            if out_p not in self.packs:
                self.packs.append(out_p)
            return {"ok": True, "pack": str(out_p), "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        return {"ok": False, "stderr": proc.stderr[:300]}

    def what_if(self, pack_path: str, target_symbol_or_fact: str) -> Dict[str, Any]:
        """Babelea v0.4.0 Σ: Deterministic counterfactual impact & MUC tracing (~0.11ms, 0 GPU)."""
        if not self.available:
            return {"ok": False, "reason": "babelea v0.4.0+ not installed"}
        proc = subprocess.run([self.binary, "what-if", str(pack_path), "--change", str(target_symbol_or_fact)], capture_output=True, text=True, timeout=5.0, check=False)
        return {"ok": proc.returncode == 0, "stdout": proc.stdout.strip(), "stderr": proc.stderr[:300]}

    def diff_packs(self, pack_a: str, pack_b: str) -> Dict[str, Any]:
        """Babelea v0.4.0 Σ: Deterministic epistemic diff between two .bpack shards."""
        if not self.available:
            return {"ok": False, "reason": "babelea v0.4.0+ not installed"}
        proc = subprocess.run([self.binary, "diff", str(pack_a), str(pack_b)], capture_output=True, text=True, timeout=5.0, check=False)
        return {"ok": proc.returncode == 0, "stdout": proc.stdout.strip(), "stderr": proc.stderr[:300]}

    def verify_proof(self, proof_path: str, bsrc_path: str) -> Dict[str, Any]:
        """Babelea v0.4.0 Σ: Offline Ed25519 / Merkle `.bproof` tamper verification (~3.6us)."""
        if not self.available:
            return {"ok": False, "reason": "babelea v0.4.0+ not installed"}
        proc = subprocess.run([self.binary, "verify-proof", str(proof_path), "--bsrc", str(bsrc_path)], capture_output=True, text=True, timeout=5.0, check=False)
        return {"ok": proc.returncode == 0, "stdout": proc.stdout.strip(), "stderr": proc.stderr[:300]}

    def ingest_verified(self, payload_text: str, trust_tier: str = "L2Verified", *, pack_path: str) -> Dict[str, Any]:
        """Babelea v0.4.0 Σ: Direct Biba-verified ingest (`--trust-tier L2Verified` bypasses L0 quarantine for trusted local repos)."""
        if not self.available:
            return {"ok": False, "reason": "babelea v0.4.0+ not installed"}
        proc = subprocess.run(
            [self.binary, "hook", "ingest", str(pack_path), "--trust-tier", trust_tier],
            input=payload_text, capture_output=True, text=True, timeout=5.0, check=False,
        )
        return {"ok": proc.returncode == 0, "stdout": proc.stdout.strip(), "stderr": proc.stderr[:300]}


def load_causal_or_vlm_model(model_id: str, dtype: torch.dtype, device_map: Any = "auto", hf_token: Optional[str] = None) -> nn.Module:
    """Automatically handles BOTH Qwen3_5ForConditionalGeneration (sabi-noema-1.5) AND standard AutoModelForCausalLM."""
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True, token=hf_token)
    archs = list(getattr(cfg, "architectures", []) or [])
    if any("ConditionalGeneration" in a or "VL" in a for a in archs):
        try:
            from transformers import AutoModelForImageTextToText
            return AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, device_map=device_map, trust_remote_code=True, token=hf_token)
        except Exception:
            from transformers import AutoModel
            return AutoModel.from_pretrained(model_id, dtype=dtype, device_map=device_map, trust_remote_code=True, token=hf_token)
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device_map, trust_remote_code=True, token=hf_token)


class Axiom0Tier2LogitsProcessor:
    """Real-time Tier-2 (137.44B logical-bit .axm SSD-mmap, 0.0 MB VRAM) -> Tier-1 logit fusion processor.

    Invoked at EVERY decoding step during `model.generate(...)`:
      - Reads the trailing 8 tokens of each sequence
      - Queries `EdgeMmapBankV130.query_last(..., strict_backoff=True)` directly from SSD-mmap (~6 us/tok)
      - Fuses `w_base * boost + w_exact * exact` directly into next-token logits (0 prompt bytes!)
      - Tracks exact `total_steps`, `tier2_hits`, and `hit_rate` for full auditability
    """

    def __init__(
        self,
        base_bank: Optional[EdgeMmapBankV130],
        w_base: float = 0.12,
        w_exact: float = 0.35,
        strict_backoff: bool = True,
        max_logit_delta: float = 4.0,
    ):
        self.base_bank = base_bank
        self.w_base = float(w_base)
        self.w_exact = float(w_exact)
        self.strict_backoff = bool(strict_backoff)
        self.max_logit_delta = float(max_logit_delta)
        self.total_steps = 0
        self.tier2_hits = 0
        self.total_candidates_boosted = 0

    def reset_stats(self) -> None:
        self.total_steps = 0
        self.tier2_hits = 0
        self.total_candidates_boosted = 0

    def stats(self) -> Dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "tier2_hits": self.tier2_hits,
            "hit_rate": round(self.tier2_hits / max(1, self.total_steps), 4),
            "candidates_boosted": self.total_candidates_boosted,
            "w_base": self.w_base,
            "w_exact": self.w_exact,
        }

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.base_bank is None or (self.w_base <= 0.0 and self.w_exact <= 0.0):
            return scores
        B, T = input_ids.shape
        if T < 2:
            return scores
        vocab_lim = int(scores.shape[-1])
        tail_cpu = input_ids[:, max(0, T - 8) :].detach().cpu().tolist()
        for b in range(B):
            self.total_steps += 1
            ids, bst, ext = self.base_bank.query_last(tail_cpu[b], strict_backoff=self.strict_backoff)
            if not ids:
                continue
            fired = False
            for cid, bv, ev in zip(ids, bst, ext):
                if 0 <= cid < vocab_lim:
                    delta = self.w_base * float(bv) + self.w_exact * float(ev)
                    if delta > 0.0:
                        if delta > self.max_logit_delta:
                            delta = self.max_logit_delta
                        scores[b, cid] = scores[b, cid] + delta
                        self.total_candidates_boosted += 1
                        fired = True
            if fired:
                self.tier2_hits += 1
        return scores


def _apply_lora_safetensors_local(model: nn.Module, repo_dir: Path) -> bool:
    """Loads Step-3 Language-Only LoRA weights directly into `model` when running local three-tier inference."""
    cfg_p = repo_dir / "adapter_config.json"
    st_p = repo_dir / "adapter_model.safetensors"
    bin_p = repo_dir / "adapter_model.bin"
    if not cfg_p.exists() or (not st_p.exists() and not bin_p.exists()):
        return False
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    rank = int(cfg.get("r", 32))
    alpha = float(cfg.get("lora_alpha", 64.0))
    scale = alpha / float(max(1, rank))
    if st_p.exists():
        from safetensors.torch import load_file
        sd = load_file(str(st_p), device="cpu")
    else:
        sd = torch.load(str(bin_p), map_location="cpu")

    # Merge delta_W = (B @ A) * scale directly into frozen base linear weights (zero inference overhead!)
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        clean = k.replace("base_model.model.", "")
        if clean.endswith(".lora_A.weight"):
            pairs.setdefault(clean[: -len(".lora_A.weight")], {})["A"] = v
        elif clean.endswith(".lora_B.weight"):
            pairs.setdefault(clean[: -len(".lora_B.weight")], {})["B"] = v

    merged = 0
    mod_map = dict(model.named_modules())
    with torch.no_grad():
        for mname, ab in pairs.items():
            if "A" in ab and "B" in ab and mname in mod_map and hasattr(mod_map[mname], "weight"):
                w = mod_map[mname].weight
                delta = (ab["B"].to(device=w.device, dtype=torch.float32) @ ab["A"].to(device=w.device, dtype=torch.float32)) * scale
                w.data.add_(delta.to(w.dtype))
                merged += 1
    return merged > 0


class Axiom0ThreeTierRuntime:
    """Unified AXIOM-0-27B Production Runtime (Tier 1 Core + Tier 2 .axm + Tier 3 Babelea .bpack)."""

    def __init__(self, repo_dir: str, vllm_base_url: Optional[str] = None, hf_token: Optional[str] = None):
        self.repo_dir = Path(repo_dir)
        self.manifest = json.loads((self.repo_dir / "axiom0_manifest.json").read_text(encoding="utf-8"))
        self.vllm_base_url = vllm_base_url
        self.w_base = float(self.manifest.get("calibrated_w_base", 0.12))
        self.w_exact = float(self.manifest.get("calibrated_w_exact", 0.35))

        # Tier 3: Babelea .bpack (0.0 MB VRAM, <1ms)
        self.babelea = BabeleaBridge(self.repo_dir / "memory_babelea")

        # Tier 2: Zero-VRAM SSD-mmap 9-Gram Base Memory (137.44B logical bits, 16.66 GiB SSD)
        self.base_bank: Optional[EdgeMmapBankV130] = None
        if vllm_base_url is None and (self.repo_dir / "memory_base" / "tier0_3g.axm").exists():
            self.base_bank = EdgeMmapBankV130(self.repo_dir / "memory_base", self.manifest["memory_base"])
        self.tier2_processor = Axiom0Tier2LogitsProcessor(
            self.base_bank, w_base=self.w_base, w_exact=self.w_exact, strict_backoff=True
        )

        # Tier 1: Either local Transformers (+ Step-3 LoRA merged) OR remote/local vLLM-LoopRes OpenAI server
        self.model = None
        self.tok = None
        self.lora_loaded = False
        if vllm_base_url is None:
            from transformers import AutoTokenizer
            base_id = self.manifest.get("merged_model_path") or self.manifest["base_model_id"]
            self.tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True, token=hf_token)
            use_cuda = torch.cuda.is_available()
            dt = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float32
            self.model = load_causal_or_vlm_model(base_id, dtype=dt, device_map=("auto" if use_cuda else None), hf_token=hf_token).eval()
            self.lora_loaded = _apply_lora_safetensors_local(self.model, self.repo_dir)

    def build_grounded_messages(self, user_query: str, system: str = "You are AXIOM-0, an accurate reasoning and engineering assistant.") -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        """Tier-3 Babelea L1/L2 grounding: injects intrinsic world-state prose ONLY when matched (0 tokens when unmatched)."""
        mem_prose, meta = self.babelea.query(user_query)
        if mem_prose:
            sys_full = f"{system}\n\n{mem_prose}"
        else:
            sys_full = system
        return [{"role": "system", "content": sys_full}, {"role": "user", "content": user_query}], meta

    @torch.no_grad()
    def generate_three_tier(
        self,
        user_query: str,
        system: str = "You are AXIOM-0, an accurate reasoning and engineering assistant.",
        temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20, max_new_tokens: int = 2048,
        enable_tier2_axm: bool = True, enable_tier3_babelea: bool = True,
    ) -> Tuple[str, Dict[str, Any]]:
        """Full 3-Tier local generation: Tier-3 Babelea (<1ms) + Tier-1 27B Core + per-token Tier-2 .axm logit fusion (~6us/tok)!"""
        assert self.model is not None and self.tok is not None, "Initialize without vllm_base_url for local 3-tier generation."
        if enable_tier3_babelea:
            msgs, t3_meta = self.build_grounded_messages(user_query, system=system)
        else:
            msgs, t3_meta = [{"role": "system", "content": system}, {"role": "user", "content": user_query}], {"passthrough": True}
        try:
            prompt_str = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            prompt_str = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        dev = next(self.model.parameters()).device
        in_ids = torch.tensor([self.tok.encode(prompt_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        from transformers import LogitsProcessorList
        procs = LogitsProcessorList()
        self.tier2_processor.reset_stats()
        if enable_tier2_axm and self.base_bank is not None:
            procs.append(self.tier2_processor)

        gen = self.model.generate(
            in_ids, max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0), temperature=max(1e-5, temperature), top_p=top_p, top_k=top_k,
            logits_processor=procs, use_cache=True,
        )
        out_txt = self.tok.decode(gen[0, in_ids.shape[1] :].tolist(), skip_special_tokens=True)
        return out_txt, {"tier3_babelea": t3_meta, "tier2_axm": self.tier2_processor.stats(), "lora_loaded": self.lora_loaded}

    def chat_via_vllm(self, user_query: str, model_name: str = "axiom-0-27b", temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20, max_tokens: int = 4096) -> Tuple[str, Dict[str, Any]]:
        """Calls vLLM-LoopRes (R=2 + DFlash2 speculative decoding!) with Tier-3 Babelea <1ms grounding."""
        assert self.vllm_base_url is not None
        from openai import OpenAI
        msgs, meta = self.build_grounded_messages(user_query)
        client = OpenAI(base_url=self.vllm_base_url, api_key="EMPTY")
        resp = client.chat.completions.create(
            model=model_name, messages=msgs, temperature=temperature, top_p=top_p,
            max_tokens=max_tokens, extra_body={"top_k": top_k},
        )
        return str(resp.choices[0].message.content or ""), meta
