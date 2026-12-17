"""Merge the AXIOM-0 root LoRA into a local sharded BF16 Sabi-Noema checkpoint."""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


@torch.no_grad()
def merge(base: Path, axiom: Path, output: Path):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    cfg = json.loads((axiom / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    weights = load_file(axiom / "adapter_model.safetensors")
    index = "model.safetensors.index.json"
    mapping = json.loads((base / index).read_text())["weight_map"]
    pairs = {}
    for key, a in weights.items():
        if not key.endswith(".lora_A.weight"):
            continue
        prefix = key.removesuffix(".lora_A.weight")
        name = prefix.removeprefix("base_model.model.") + ".weight"
        b = weights[prefix + ".lora_B.weight"]
        if name not in mapping or a.shape[0] != cfg["r"] or b.shape[1] != cfg["r"]:
            raise ValueError(f"Incompatible adapter: {name}")
        pairs[name] = a, b
    if not pairs or len(pairs) * 2 != len(weights):
        raise ValueError("Unpaired or unsupported adapter tensors")
    output.mkdir(parents=True)
    count = 0
    for shard in sorted(set(mapping.values())):
        if Path(shard).name != shard:
            raise ValueError(shard)
        with safe_open(base / shard, framework="pt", device="cpu") as src:
            tensors = {key: src.get_tensor(key) for key in src.keys()}
            for key, w in tensors.items():
                if key not in pairs:
                    continue
                a, b = pairs.pop(key)
                if w.dtype != torch.bfloat16 or w.shape != (b.shape[0], a.shape[1]):
                    raise ValueError(f"Expected a matching BF16 matrix: {key}")
                result = torch.addmm(w.float(), b.float(), a.float(), alpha=scale).bfloat16()
                if not torch.isfinite(result).all() or torch.equal(result, w):
                    raise ValueError(f"Invalid or unchanged merged weight: {key}")
                tensors[key] = result
                count += 1
            save_file(tensors, output / shard, metadata=src.metadata())
            print(shard, count, "modules merged so far", flush=True)
            del tensors
    if pairs:
        raise ValueError(f"Missing base tensors: {list(pairs)}")
    for name in ("config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "processor_config.json", "chat_template.jinja"):
        shutil.copy2(base / name, output / name)
    shutil.copytree(axiom / "loopres_adapter", output / "loopres_adapter")
    shutil.copy2(base / index, output / index)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "axiom", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    merge(args.base, args.axiom, args.output)
