import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from scripts.merge_axiom_lora import merge


class TestMerge(unittest.TestCase):
    def test_merge_and_preserve(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, ax, out = [Path(tmp) / name for name in ("base", "ax", "out")]
            base.mkdir()
            (ax / "loopres_adapter").mkdir(parents=True)
            (ax / "loopres_adapter" / "adapter_config.json").write_text('{"num_loops":2}')
            for name in ("config.json", "generation_config.json", "tokenizer.json",
                         "tokenizer_config.json", "processor_config.json", "chat_template.jinja"):
                (base / name).write_text("{}")
            (ax / "adapter_config.json").write_text('{"r":1,"lora_alpha":2}')
            w = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
            a = torch.tensor([[0.25, 0.5]], dtype=torch.bfloat16)
            b = torch.tensor([[0.75], [1.0]], dtype=torch.bfloat16)
            save_file({"base_model.model.q.lora_A.weight": a,
                       "base_model.model.q.lora_B.weight": b}, ax / "adapter_model.safetensors")
            mapping = {"q.weight": "1.safetensors", "other": "2.safetensors"}
            for key, name in mapping.items():
                save_file({key: w}, base / name)
            (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            self.assertEqual(merge(base, ax, out), 1)
            expected = (w.float() + 2 * (b.float() @ a.float())).bfloat16()
            self.assertTrue(torch.equal(load_file(out / "1.safetensors")["q.weight"], expected))
            self.assertTrue(torch.equal(load_file(out / "2.safetensors")["other"], w))
            self.assertTrue(torch.equal(load_file(base / "1.safetensors")["q.weight"], w))
            self.assertTrue((out / "loopres_adapter/adapter_config.json").is_file())
            with self.assertRaises(FileExistsError):
                merge(base, ax, out)
