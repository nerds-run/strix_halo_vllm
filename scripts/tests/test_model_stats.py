import importlib.util
import pathlib
import unittest

PATH = pathlib.Path(__file__).parents[1] / "model_stats.py"
spec = importlib.util.spec_from_file_location("model_stats", PATH)
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

TEXT = """# HELP vllm:num_requests_running Number of requests
vllm:num_requests_running{model_name="chunk"} 1
vllm:request_success_total{model_name="chunk",finished_reason="stop"} 90
vllm:request_success_total{model_name="chunk",finished_reason="length"} 4
vllm:request_decode_time_seconds_bucket{model_name="chunk",le="0.3"} 7
vllm:request_generation_tokens_sum{model_name="chunk"} 38851
vllm:request_decode_time_seconds_sum{model_name="chunk"} 780.0626
vllm:request_prefill_kv_computed_tokens_sum{model_name="chunk"} 100
vllm:prompt_tokens_cached_total{model_name="chunk"} 900
osmos_loop_stuck_total 0
host_gpu_c 45
"""


class ModelStats(unittest.TestCase):
    def test_report(self):
        got = ms.report(*ms.parse(TEXT))
        for want in ("chunk", "1 chats", "94", "38,851 tokens at 50 tok/s", "900 tokens (90%)", "GPU 45 °C"):
            self.assertIn(want, got)

    def test_no_engine(self):
        self.assertIn("no osmos model", ms.report(*ms.parse("NO_ENGINE\nhost_gpu_c 45\n")))


if __name__ == "__main__":
    unittest.main()
