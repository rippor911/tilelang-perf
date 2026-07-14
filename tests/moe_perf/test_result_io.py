import tempfile
import unittest
from pathlib import Path

from tools.moe_perf import result_io


class ResultIoTest(unittest.TestCase):
    def test_jsonl_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "records.jsonl"
            records = [{"b": 2, "a": 1}, {"name": "case", "value": 3.5}]
            result_io.write_jsonl(path, records)
            self.assertEqual(result_io.read_jsonl(path), records)

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.csv"
            records = [{"a": 1, "b": "two"}, {"a": 3, "b": "four"}]
            result_io.write_csv(path, records)
            read_back = result_io.read_csv(path)
            self.assertEqual(read_back[0]["a"], "1")
            self.assertEqual(read_back[1]["b"], "four")

    def test_flatten_record(self):
        flat = result_io.flatten_record({"a": {"b": 1}, "c": [1, 2]})
        self.assertEqual(flat["a.b"], 1)
        self.assertEqual(flat["c"], "[1, 2]")


if __name__ == "__main__":
    unittest.main()
