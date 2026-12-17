"""Optional AXIOM-0 Tier 2 for vLLM 0.34 Model Runner V2."""
import json
import logging
import os
from pathlib import Path

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

logger = logging.getLogger(__name__)


def _tail_kernel():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def gather(history, stride, prompt_len, mapping, pos, local_pos, inputs, out):
        row = tl.program_id(0)
        slot = tl.load(mapping + row).to(tl.int64)
        end = tl.load(pos + row) + 1
        local = tl.load(local_pos + row)
        # Row zero's input is already committed. Subsequent draft tokens
        # live only in this request's contiguous block of logits rows.
        committed = end - local
        offsets = tl.arange(0, 8)
        idx = end - 8 + offsets
        valid = (end >= tl.load(prompt_len + slot)) & (idx >= 0)
        base = tl.load(history + slot * stride + idx, valid & (idx < committed), -1)
        draft = tl.load(inputs + row - 7 + offsets, valid & (idx >= committed), -1)
        tl.store(out + row * 8 + offsets, tl.where(idx < committed, base, draft))

    return gather


class Axiom0Tier2VllmLogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        self.bank = None
        root = os.environ.get("AXIOM0_TIER2_DIR")
        if not root:
            return
        try:
            from axiom0.runtime import EdgeMmapBankV130
        except ImportError:
            from axiom0_infer import EdgeMmapBankV130

        cfg = json.loads((Path(root) / "axiom0_manifest.json").read_text())
        self.bank = EdgeMmapBankV130(Path(root) / "memory_base", cfg["memory_base"])
        self.base = float(cfg["calibrated_w_base"])
        self.exact = float(cfg["calibrated_w_exact"])
        self.strict = bool(cfg["tier2_strict_backoff"])
        self.states = req_states
        self.gather = _tail_kernel()
        self.reported = False

    def add_request(self, req_idx, sampling_params):
        return self.bank is not None

    def apply(self, logits, ctx):
        if self.bank is None or not logits.shape[0]:
            return logits
        import torch

        history = self.states.all_token_ids.gpu
        tails = logits.new_empty((logits.shape[0], 8), dtype=torch.int32)
        self.gather[(logits.shape[0],)](
            history, history.stride(0), self.states.prompt_len.gpu,
            ctx.expanded_idx_mapping, ctx.pos, ctx.expanded_local_pos, ctx.input_ids, tails,
        )
        # One transfer per batch. Reuse the mmap reader and scoring rules
        # shipped with this checkpoint instead of maintaining a second scorer.
        rows, columns, deltas = [], [], []
        for row, tail in enumerate(tails.cpu().tolist()):
            tokens = [t for t in tail if t >= 0]
            if len(tokens) < 2:
                continue
            ids, boost, exact = self.bank.query_last(tokens, strict_backoff=self.strict)
            for token, b, e in zip(ids, boost, exact):
                delta = min(4.0, self.base * b + self.exact * e)
                if 0 <= token < logits.shape[1] and delta > 0:
                    rows.append(row)
                    columns.append(token)
                    deltas.append(delta)
        if deltas:
            r, c = torch.tensor([rows, columns], device=logits.device)
            old = logits[r, c]
            logits[r, c] = torch.where(old > -1e20, old + logits.new_tensor(deltas), old)
            if not self.reported:
                logger.info("AXIOM-0 Tier-2 first batch with matches: %d candidates", len(deltas))
                self.reported = True
        return logits
