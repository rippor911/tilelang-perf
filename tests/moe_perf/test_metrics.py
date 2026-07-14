import math
import unittest

from tools.moe_perf import metrics


class MetricsTest(unittest.TestCase):
    def test_flops_use_six_times_token_hidden_expert(self):
        self.assertEqual(metrics.useful_flops(2, 3, 5), 180)
        self.assertEqual(metrics.padded_flops(4, 3, 5), 360)

    def test_tflops_and_padding_ratios(self):
        self.assertAlmostEqual(metrics.useful_tflops(2_000_000_000_000, 2.0), 1000.0)
        self.assertEqual(metrics.padding_ratio(100, 128), 1.28)
        self.assertAlmostEqual(metrics.padding_waste_ratio(100, 128), 28 / 128)
        self.assertTrue(math.isinf(metrics.padding_ratio(0, 128)))
        self.assertEqual(metrics.padding_waste_ratio(0, 0), 0.0)

    def test_group_metrics(self):
        result = metrics.expert_group_metrics([0, 1, 128, 129], block_m=128)
        self.assertEqual(result["valid_tokens"], 258)
        self.assertEqual(result["padded_tokens"], 512)
        self.assertEqual(result["empty_experts"], 1)
        self.assertEqual(result["padded_per_expert"], [0, 128, 128, 256])
        self.assertGreater(result["imbalance_ratio"], 1.0)

    def test_estimate_bytes(self):
        result = metrics.estimate_bytes(
            valid_tokens=10,
            padded_tokens=128,
            d_hidden=4,
            d_expert=8,
            n_experts=2,
        )
        self.assertEqual(result["input_bytes"], 80)
        self.assertEqual(result["weights_bytes"], 384)
        self.assertEqual(result["workspace_bytes"], 2048)
        self.assertGreater(result["total_bytes"], result["workspace_bytes"])

    def test_latency_summary(self):
        result = metrics.latency_summary([3.0, 1.0, 2.0, 4.0])
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["median_ms"], 2.5)
        self.assertEqual(result["p50_ms"], 2.0)
        self.assertEqual(result["p90_ms"], 4.0)


if __name__ == "__main__":
    unittest.main()
