"""Standalone CI & offline verification suite for the AXIOM-0 GitHub repository."""
import ast
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
import torch.nn as nn

from axiom0.runtime import (
    Axiom0Tier2LogitsProcessor,
    BabeleaBridge,
    ctx_hashes_9g,
)
from axiom0.rlvr_data import (
    build_production_rlvr_stream,
    verify_abstention_boundary,
    verify_code_sandbox_v130,
    verify_math_v130,
)
import run_2lane_bench as bench
import plot_bench_bw as plotter

# 1) AST & Zero-#include CUDA Kernel Audit
for py_p in list((ROOT / "axiom0").glob("*.py")) + list((ROOT / "scripts").glob("*.py")):
    ast.parse(py_p.read_text(encoding="utf-8"))
cu_src = (ROOT / "axiom0" / "kernels" / "axiom0_kernels_9g.cu").read_text(encoding="utf-8")
assert "#include" not in cu_src, "NVRTC kernel must remain strictly zero-#include!"
print("1) AST & zero-#include CUDA kernel audit PASS")

# 2) Tier-2 9-Gram Hash Chain & Per-Token Logit Fusion Processor Audit
hs = ctx_hashes_9g([10, 20, 30, 40, 50, 60, 70, 80], 8)
assert len(hs) == 4 and len(set(hs)) == 4

mock_bank = type("MockBank", (), {"query_last": lambda self, ctx, strict_backoff=True: ([7], [2.0], [1.5])})()
proc = Axiom0Tier2LogitsProcessor(mock_bank, w_base=0.12, w_exact=0.35, strict_backoff=True)
scores = proc(torch.tensor([[1, 2, 3, 4]]), torch.zeros((1, 16)))
assert abs(float(scores[0, 7].item()) - (0.12 * 2.0 + 0.35 * 1.5)) < 1e-5
assert proc.stats()["tier2_hits"] == 1 and proc.stats()["hit_rate"] == 1.0
print(f"2) Tier-2 9-Gram hash chain & logit fusion PASS: {proc.stats()}")

# 3) Tier-3 Babelea Safe Passthrough Audit
with tempfile.TemporaryDirectory() as td:
    bb = BabeleaBridge(Path(td) / "empty")
    prose, meta = bb.query("Unmatched query test")
    assert prose == "" and meta["passthrough"] is True
print("3) Tier-3 Babelea safe passthrough PASS")

# 4) 4-Pillar Deterministic Verifiers & Benchmark Utilities Audit
assert verify_math_v130("<think>3/4</think> \\boxed{\\frac{3}{4}}", "0.75") == (1.0, True)
assert verify_math_v130("Answer: 42", "42") == (1.0, True)
assert verify_code_sandbox_v130("```python\ndef sq(x): return x*x\n```", "assert sq(5)==25") == (1.0, True)
assert verify_abstention_boundary("Launch site is Tanegashima, budget is unknown.", ["Tanegashima"], True) == (1.0, True)
assert bench.parse_mc_choice("<think>check</think> \\boxed{G}", "ABCDEFGHIJ") == "G"
ci = bench.paired_bootstrap_ci([0, 0, 1, 0, 1, 0], [1, 1, 1, 1, 1, 1], n_boot=2000, seed=42)
assert ci["b_beats_a_ci"] is True
stream = build_production_rlvr_stream(total_tasks=16, offline_only=True)
assert len(stream) == 16
print("4) Verifiers, stream, MC parser & paired CI PASS")

# 5) Pure B&W Swiss-Editorial Chart Rendering Audit
with tempfile.TemporaryDirectory() as td:
    out_png = Path(td) / "ci_chart.png"
    plotter.render_bw_benchmark_chart(
        {
            "results": {
                "mmlu_pro": {"n": 56, "base_acc": 0.82, "lane_a_acc": 0.84, "lane_b_acc": 0.88},
                "gpqa_diamond": {"n": 64, "base_acc": 0.90, "lane_a_acc": 0.91, "lane_b_acc": 0.92},
                "math_500": {"n": 64, "base_acc": 0.88, "lane_a_acc": 0.91},
                "zero_prompt_0bp_recall": {"overall_acc": 0.91, "facts_ingest_ms": 0.4},
            },
            "babelea_audit": {"p50_ms": 0.3, "p95_ms": 0.8},
        },
        out_png,
    )
    assert out_png.exists() and out_png.stat().st_size > 20_000
print("5) Swiss-Editorial B&W chart render PASS")
print("ALL AXIOM-0 GitHub CI checks PASSED!")
