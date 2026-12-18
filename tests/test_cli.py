import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

from main import describe_date, main


class TestCli(unittest.TestCase):
    def test_describe_date_labels_updated_time(self):
        self.assertEqual(describe_date("2024-01-01T00:00:00+00:00", None), "2024-01-01T00:00:00+00:00")
        self.assertEqual(describe_date(None, "2024-01-02T00:00:00+00:00"),
                         "updated 2024-01-02T00:00:00+00:00")
        self.assertEqual(describe_date(None, None), "no date in feed")

    def test_list_on_empty_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "test.db")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["--db", db, "list"])
            self.assertEqual(code, 0)
            self.assertIn("Showing 0 of 0 stored items.", out.getvalue())

    def test_log_file_captures_output_and_restores_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "logs" / "judy.log"
            code = main(["--log-file", str(log), "sources"])
            self.assertEqual(code, 0)
            text = log.read_text(encoding="utf-8")
            self.assertIn("=====", text)
            self.assertIn("openai_news", text)
        self.assertIs(sys.stdout, sys.__stdout__)

    def test_unknown_source_is_rejected_without_network(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["collect", "--dry-run", "--source", "no_such_source"])
        self.assertEqual(code, 2)
        self.assertIn("Unknown source id", out.getvalue())


if __name__ == "__main__":
    unittest.main()
