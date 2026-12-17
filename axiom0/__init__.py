"""AXIOM-0: Single-GPU, Fully Offline Three-Tier Multimodal Intelligence."""
from .chat import prepare_chat
from .runtime import (
    Axiom0ThreeTierRuntime,
    Axiom0Tier2LogitsProcessor,
    BabeleaBridge,
    EdgeMmapBankV130,
    ctx_hashes_9g,
    load_causal_or_vlm_model,
    score_1bit_row,
)

__version__ = "1.3.0"
__all__ = [
    "Axiom0ThreeTierRuntime",
    "Axiom0Tier2LogitsProcessor",
    "BabeleaBridge",
    "EdgeMmapBankV130",
    "ctx_hashes_9g",
    "load_causal_or_vlm_model",
    "prepare_chat",
    "score_1bit_row",
]
