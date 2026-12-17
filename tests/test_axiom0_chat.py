import unittest

from axiom0.chat import prepare_chat


class TestChat(unittest.TestCase):
    def test_opt_in_system_and_effort(self):
        msgs = [{"role": "system", "content": "first"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:..."}}]},
                {"role": "system", "content": "second"}]
        with self.assertRaises(ValueError):
            prepare_chat(msgs)
        req = prepare_chat(msgs, reasoning_effort="high", grounding="source", combine_system=True)
        self.assertEqual(req["messages"][0]["content"], "first\n\nsecond\n\nsource")
        self.assertEqual(req["messages"][1], msgs[1])
        self.assertEqual(req["extra_body"]["chat_template_kwargs"]["reasoning_effort"], "xhigh")
        self.assertEqual(msgs[0]["content"], "first")

    def test_arguments(self):
        for args in [None, "", {}, "{}"]:
            msgs = [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": args}}]}]
            req = prepare_chat(msgs)
            self.assertEqual(req["messages"][0]["tool_calls"][0]["function"]["arguments"], "{}")
        for args in ["[1]", "broken", 1]:
            with self.assertRaises(ValueError):
                prepare_chat([{"role": "assistant", "tool_calls": [{"function": {"arguments": args}}]}])
