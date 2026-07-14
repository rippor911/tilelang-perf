import tempfile
import textwrap
import unittest
from pathlib import Path

from tools.moe_perf import static_audit


def _write_minimal_repo(root: Path, submission: str) -> None:
    moe = root / "race_tests" / "moe"
    moe.mkdir(parents=True)
    (root / ".git").mkdir()
    (moe / "custom_fusedmoe.py").write_text(
        textwrap.dedent(
            """
            import tilelang
            import tilelang.language as T

            @tilelang.jit()
            def build():
                @T.prim_func
                def kernel(a, b):
                    with T.Kernel(1, threads=128) as bx:
                        c = T.alloc_fragment((128, 128), dtype=T.float32)
                        T.clear(c)
                        T.gemm(a, b, c)
                return kernel
            """
        ),
        encoding="utf-8",
    )
    (moe / "fusedmoe_benchmark.py").write_text(
        textwrap.dedent(
            """
            def custom_kernel(data):
                return data

            def run_moe_test(config, test_type, warm_up=10, iteration=100):
                start_event = torch.cuda.Event(enable_timing=True)
                custom_kernel(config)
            """
        ),
        encoding="utf-8",
    )
    (moe / "ref_fusedmoe.py").write_text("def ref_kernel(data):\n    return data\n", encoding="utf-8")
    (moe / "submission.py").write_text(textwrap.dedent(submission), encoding="utf-8")


def _write_minimal_repo_without_submission(root: Path) -> None:
    _write_minimal_repo(
        root,
        """
        def run_kernel(
            stacked_expert_tokens,
            gate_w,
            up_w,
            down_w,
            routed_expert_weights,
            group_sizes,
            group_offsets,
            group_padded_offsets,
            group_idx_for_bx,
            out,
        ):
            out[:] = stacked_expert_tokens
        """,
    )
    (root / "race_tests" / "moe" / "submission.py").unlink()


class StaticAuditTest(unittest.TestCase):
    def test_run_kernel_signature_passes(self):
        submission = """
        def run_kernel(
            stacked_expert_tokens,
            gate_w,
            up_w,
            down_w,
            routed_expert_weights,
            group_sizes,
            group_offsets,
            group_padded_offsets,
            group_idx_for_bx,
            out,
        ):
            out[:] = stacked_expert_tokens
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_repo(root, submission)
            result = static_audit.audit(root)
            statuses = {item["id"]: item["status"] for item in result["findings"]}
            self.assertEqual(statuses["run_kernel_signature"], "PASS")
            self.assertEqual(statuses["output_parameter_name"], "PASS")

    def test_run_kernel_forbidden_patterns_fail(self):
        submission = """
        import torch
        import time

        def run_kernel(
            stacked_expert_tokens,
            gate_w,
            up_w,
            down_w,
            routed_expert_weights,
            group_sizes,
            group_offsets,
            group_padded_offsets,
            group_idx_for_bx,
            out,
        ):
            print("bad")
            torch.cuda.synchronize()
            x = stacked_expert_tokens.cpu().numpy()
            y = torch.matmul(stacked_expert_tokens, gate_w[0])
            now = time.perf_counter()
            out = y
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_repo(root, submission)
            result = static_audit.audit(root)
            failed_ids = {item["id"] for item in result["findings"] if item["status"] == "FAIL"}
            self.assertIn("run_kernel_no_print", failed_ids)
            self.assertIn("run_kernel_no_synchronize", failed_ids)
            self.assertIn("run_kernel_no_cpu_readback", failed_ids)
            self.assertIn("run_kernel_no_pytorch_gpu_compute", failed_ids)
            self.assertIn("run_kernel_no_timing", failed_ids)
            self.assertIn("run_kernel_no_replace_out", failed_ids)

    def test_run_kernel_wrong_signature_fails(self):
        submission = """
        def run_kernel(stacked_expert_tokens, gate_w, out):
            out[:] = stacked_expert_tokens
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_repo(root, submission)
            result = static_audit.audit(root)
            signature_items = [item for item in result["findings"] if item["id"] == "run_kernel_signature"]
            self.assertEqual(signature_items[0]["status"], "FAIL")

    def test_async_copy_is_review_not_fail(self):
        submission = """
        def run_kernel(
            stacked_expert_tokens,
            gate_w,
            up_w,
            down_w,
            routed_expert_weights,
            group_sizes,
            group_offsets,
            group_padded_offsets,
            group_idx_for_bx,
            out,
        ):
            # async copy would be illegal on the target
            out[:] = stacked_expert_tokens
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_repo(root, submission)
            result = static_audit.audit(root)
            async_items = [item for item in result["findings"] if item["id"] == "async_copy_review"]
            self.assertEqual(async_items[0]["status"], "REVIEW")

    def test_missing_submission_is_skip_not_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_minimal_repo_without_submission(root)
            result = static_audit.audit(root)
            statuses = {item["id"]: item["status"] for item in result["findings"]}
            self.assertEqual(statuses["submission_exists"], "SKIP")
            self.assertEqual(statuses["run_kernel_exists"], "SKIP")
            self.assertEqual(result["counts"]["FAIL"], 0)


if __name__ == "__main__":
    unittest.main()
