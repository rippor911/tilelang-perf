import unittest
import tempfile
from pathlib import Path

from tools.moe_perf import profile_sample


class ProfileSampleMetricsTest(unittest.TestCase):
    def test_group_padding_metrics_are_not_config_constant(self):
        cfg = {"bs": 1, "seqlen": 258, "nexpertspertoken": 1, "seed": 81394}
        group_metrics = profile_sample.group_metrics_from_counts([1, 128, 129, 0], block_m=128, cfg=cfg)
        self.assertEqual(group_metrics["seed"], 81394)
        self.assertEqual(group_metrics["expert_token_counts"], [1, 128, 129, 0])
        self.assertEqual(group_metrics["group_sizes"], [1, 128, 129, 0])
        self.assertEqual(group_metrics["expected_routed_tokens"], 258)
        self.assertEqual(group_metrics["observed_routed_tokens"], 258)
        self.assertTrue(group_metrics["token_count_consistent"])
        self.assertEqual(group_metrics["padded_tokens"], 512)
        self.assertEqual(group_metrics["valid_tokens"], 258)
        self.assertGreater(group_metrics["padding_ratio"], 1.0)
        self.assertEqual(group_metrics["empty_experts"], 1)
        self.assertTrue(group_metrics["same_case_config_seed_input_weights"])

    def test_case_metrics_use_real_group_metrics(self):
        cfg = {"bs": 1, "seqlen": 258, "nexpertspertoken": 1, "dhidden": 4, "dexpert": 8, "seed": 81394}
        group_metrics = profile_sample.group_metrics_from_counts([1, 128, 129, 0], block_m=128, cfg=cfg)
        result = profile_sample._compute_case_metrics(cfg, latency_ms=1.0, group_metrics=group_metrics)
        self.assertEqual(result["padded_tokens"], 512)
        self.assertNotEqual(result["padding_ratio"], 1.0)
        self.assertEqual(result["metric_source"], "instrumented_group_metrics")

    def test_mismatched_token_count_invalidates_padding_conclusion(self):
        cfg = {"bs": 1, "seqlen": 999, "nexpertspertoken": 1, "dhidden": 4, "dexpert": 8, "seed": 7}
        group_metrics = profile_sample.group_metrics_from_counts([1, 2], block_m=128, cfg=cfg)
        self.assertEqual(group_metrics["status"], "invalid")
        self.assertFalse(group_metrics["token_count_consistent"])
        self.assertFalse(group_metrics["padding_conclusion_trusted"])
        self.assertIsNone(group_metrics["padded_tokens"])
        self.assertIsNone(group_metrics["padding_ratio"])
        result = profile_sample._compute_case_metrics(cfg, latency_ms=1.0, group_metrics=group_metrics)
        self.assertEqual(result["status"], "invalid")
        self.assertNotIn("useful_tflops", result)

    def test_markdown_report_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            sample = profile_sample._write_markdown(output_dir, "whole-call", [])
            diagnostic = profile_sample._write_markdown(output_dir, "diagnostic-stage", [])
            self.assertEqual(sample.name, "sample_report.md")
            self.assertEqual(diagnostic.name, "diagnostic_report.md")
            self.assertIn("comparison: not performed", sample.read_text(encoding="utf-8"))
            self.assertIn("diagnostic_only: true", diagnostic.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
