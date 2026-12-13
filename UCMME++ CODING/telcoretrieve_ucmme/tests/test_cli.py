import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from telcoretrieve_ucmme.run import main


class CommandLineTests(unittest.TestCase):
    def test_benchmark_command_writes_per_query_and_metrics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            documents = root / "documents.jsonl"
            benchmark = root / "benchmark.jsonl"
            output = root / "results.json"
            documents.write_text(
                json.dumps({
                    "id": "ts-38-331",
                    "text": "TS 38.331 Release 18 defines radio access control.",
                }) + "\n",
                encoding="utf-8",
            )
            benchmark.write_text(
                json.dumps({
                    "query": "What does TS 38.331 Release 18 define?",
                    "relevant_doc_ids": ["ts-38-331"],
                }) + "\n",
                encoding="utf-8",
            )
            config = Path(__file__).parents[1] / "configs" / "baseline.json"
            argv = [
                "telcoretrieve_ucmme",
                "--docs", str(documents),
                "--benchmark", str(benchmark),
                "--config", str(config),
                "--output", str(output),
                "--seed", "42",
            ]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()

            records = json.loads(output.read_text(encoding="utf-8"))
            metrics = json.loads(output.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(records[0]["ranked_doc_ids"], ["ts-38-331"])
            self.assertEqual(metrics["metrics"]["recall@10"], 1.0)
            self.assertEqual(metrics["seed"], 42)


if __name__ == "__main__":
    unittest.main()
