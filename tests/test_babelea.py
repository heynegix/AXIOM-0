import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from axiom0.runtime import BabeleaBridge


def response(**kwargs):
    record = dict(passthrough=False, hits=1, confidence="grounded", pack="source")
    record.update(kwargs)
    return subprocess.CompletedProcess([], 0, json.dumps(record), "")


@patch("axiom0.runtime.subprocess.run")
class TestBridge(unittest.TestCase):
    def setUp(self):
        with patch("shutil.which", return_value="babelea"):
            self.bridge = BabeleaBridge(Path("unused"))
        self.bridge.packs = [Path("a.bpack")]

    def test_only_pack_text_enters_prompt(self, run):
        self.bridge.packs *= 4
        run.side_effect = [
            response(hits=0), response(passthrough=True),
            response(confidence="insufficient"), response(confidence="partial", pack="OK"),
        ]
        text, meta = self.bridge.query("question")
        self.assertEqual(text, "OK")
        self.assertEqual(meta["shards_hit"], 1)
        self.assertEqual(run.call_args.args[0], ["babelea", "pipe", "a.bpack", "--budget", "80"])

    def test_misses_and_cli_errors(self, run):
        for result in [
            response(hits=0, passthrough=True, pack=""), response(pack="  "),
            response(hits="1"), response(confidence=None),
            subprocess.CompletedProcess([], 0, "usage: ..."),
            subprocess.CompletedProcess([], 0, "hits: 0, packed: 0"),
            subprocess.CompletedProcess([], 1, response().stdout),
            subprocess.TimeoutExpired("pipe", 10),
        ]:
            with self.subTest(result=result):
                run.side_effect = [result]
                text, meta = self.bridge.query("question")
                self.assertEqual(text, "")
                self.assertTrue(meta["passthrough"])

    def test_queries_are_one_json_record_on_stdin(self, run):
        run.return_value = response()
        for question in ["-h", "-abc", '日本語\n{"budget":1}', "x" * 131072]:
            self.assertEqual(self.bridge.query(question)[0], "source")
            self.assertNotIn(question, run.call_args.args[0])
            line = run.call_args.kwargs["input"]
            self.assertEqual(line.count("\n"), 1)
            self.assertEqual(json.loads(line), {"query": question})

    def test_required_arguments(self, run):
        run.return_value = response()
        self.bridge.what_if("a.bpack", "f")
        self.assertEqual(run.call_args.args[0][1:], ["what-if", "a.bpack", "--change", "f"])
        self.bridge.verify_proof("p", "src")
        self.assertEqual(run.call_args.args[0][1:], ["verify-proof", "p", "--bsrc", "src"])
        self.bridge.ingest_verified("body", pack_path="a.bpack")
        self.assertEqual(run.call_args.args[0][1:], ["hook", "ingest", "a.bpack", "--trust-tier", "L2Verified"])
        self.assertEqual(run.call_args.kwargs["input"], "body")
