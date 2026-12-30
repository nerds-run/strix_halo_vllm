import asyncio
import importlib.util
import pathlib
import unittest

PATH = pathlib.Path(__file__).parents[2] / (
    "ansible_collections/nerdsrun/strix_halo_vllm/roles/osmos_service/files/token_line.py")
spec = importlib.util.spec_from_file_location("token_line", PATH)
tl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tl)

ONE = {"output_tokens": 1240, "completion_tokens": 1240, "completion_tokens_details": {"reasoning_tokens": 360},
       "predicted_per_second": 57.2, "prompt_tokens": 11179}


def run(message):
    sent = []

    async def emit(event):
        sent.append(event)

    body = {"messages": [message]}
    assert asyncio.run(tl.Filter().outlet(body, emit)) is body
    return sent


class TokenLine(unittest.TestCase):
    def test_one_call(self):
        self.assertEqual(tl.line(ONE), "1,240 tokens (360 thinking) · 57 tok/s · 12,419 in context")

    def test_reply_with_tools_adds_up_tokens_but_not_speed(self):
        got = tl.line({**ONE, "output_tokens": 20430, "completion_tokens": 223, "prompt_tokens": 95730,
                       "output_tokens_details": {"reasoning_tokens": 0}})
        self.assertEqual(got, "20,430 tokens · 57 tok/s on the last step · 95,953 in context")

    def test_server_without_timings(self):
        self.assertEqual(tl.line({"output_tokens": 5}), "5 tokens")

    def test_status_is_sent_and_the_reply_is_untouched(self):
        sent = run({"role": "assistant", "content": "hi", "usage": ONE})
        self.assertEqual([e["type"] for e in sent], ["status"])
        self.assertTrue(sent[0]["data"]["done"])

    def test_nothing_to_show(self):
        self.assertEqual(run({"role": "assistant", "content": "hi", "usage": {"incomplete": True}}), [])
        self.assertEqual(run({"role": "assistant", "content": "hi", "usage": None}), [])


if __name__ == "__main__":
    unittest.main()
