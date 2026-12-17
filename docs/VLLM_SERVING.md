# Serving AXIOM-0 with LoopRes and Optional Tier 2 (`vLLM 0.34.0`)

Run these commands from a local checkout of [`Negix/AXIOM-0-27B`](https://huggingface.co/Negix/AXIOM-0-27B) with the full memory bank and adapter files downloaded. Use a dedicated `vllm==0.34.0` environment on NVIDIA hardware. The V2 sampler Tier-2 plugin is opt-in and remains inactive unless `AXIOM0_TIER2_DIR` is set in the server process.

## 1. Merge the Root RLVR LoRA Once on CPU

Use the unmodified sharded BF16 checkpoint of `sabicap/sabi-noema-1.5` as the first argument. The third argument must be a new directory with space for another full checkpoint. The script merges the 400 root LoRA pairs in FP32 and rounds once to BF16 shard-by-shard, copies `loopres_adapter/`, and writes the index last. Do not apply the same LoRA again at serving time.

```bash
python scripts/merge_axiom_lora.py /models/sabi-noema-1.5 "$PWD" /models/axiom-merged
```

## 2. Start a Single-GPU vLLM 0.34.0 Server

```bash
pip install "vllm==0.34.0"
pip install --no-build-isolation --no-deps ./vllm-loopres
export PYTHONPATH="$PWD/runtime${PYTHONPATH:+:$PYTHONPATH}"
export AXIOM0_TIER2_DIR="$PWD"
export VLLM_LOOPRES_USE_TRITON=1
vllm serve /models/axiom-merged \
  --served-model-name axiom-0-27b --dtype bfloat16 --enforce-eager \
  --max-model-len 4096 --max-num-seqs 2 --gpu-memory-utilization 0.83 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --hf-overrides '{"architectures":["LoopResQwen3_5ForConditionalGeneration"]}' \
  --enable-prefix-caching --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml
```

## 3. Client-Side Chat Preparation (`reasoning_effort` & Multi-Turn Safety)

```python
from axiom0.chat import prepare_chat

fields = prepare_chat(messages, reasoning_effort="high", combine_system=True)
reply = client.chat.completions.create(model="axiom-0-27b", **fields)
```
