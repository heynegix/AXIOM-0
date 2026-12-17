import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from axiom0.runtime import Axiom0ThreeTierRuntime


class TestVllmClient(unittest.TestCase):
    def test_remote_client_does_not_open_local_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "axiom0_manifest.json").write_text('{"memory_base": {}}')
            (repo / "memory_base").mkdir()
            (repo / "memory_base/tier0_3g.axm").touch()
            with patch("axiom0.runtime.EdgeMmapBankV130") as bank:
                client = Axiom0ThreeTierRuntime(tmp, vllm_base_url="http://localhost:8000/v1")
                bank.assert_not_called()
                self.assertIsNone(client.base_bank)
