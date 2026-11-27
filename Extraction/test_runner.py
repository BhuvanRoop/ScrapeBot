"""Verify the subprocess protocol without starting a web server."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

RUNNER = Path(__file__).resolve().with_name("runner.py")
REFERENCE = os.getenv("SAMPLE_REPORT_PATH")


class RunnerTests(unittest.TestCase):
    def run_runner(self, data=b"", *arguments):
        return subprocess.run(
            [sys.executable, "-B", str(RUNNER), *map(str, arguments)],
            input=data,
            capture_output=True,
            timeout=30,
            cwd=RUNNER.parent.parent,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )

    def assert_rejected(self, result, message):
        self.assertEqual(result.returncode, 1, result.stderr.decode("utf-8"))
        self.assertEqual(result.stdout, b"")
        detail = json.loads(result.stderr)["detail"]
        self.assertIn(message, detail)

    def test_empty_input(self):
        self.assert_rejected(self.run_runner(), "empty")

    def test_non_pdf_input(self):
        self.assert_rejected(self.run_runner(b"not a pdf"), "not a PDF")

    def test_corrupt_pdf(self):
        self.assert_rejected(self.run_runner(b"%PDF-corrupt"), "could not be read")

    def test_oversized_input(self):
        self.assert_rejected(
            self.run_runner(b"%PDF-" + b"x" * (5 * 1024 * 1024)),
            "5 MB or smaller",
        )

    def test_missing_file(self):
        result = self.run_runner(b"", RUNNER.parent / "missing-report-for-test.pdf")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, b"")
        self.assertIsInstance(json.loads(result.stderr)["detail"], str)

    def test_invalid_options_json_is_reported_as_a_readable_error(self):
        self.assert_rejected(self.run_runner(b"%PDF-test","--options-json","{"),"Expecting")

    def test_runner_passes_selection_to_the_extractor(self):
        from test_report_extractor import summary_pdf
        data=summary_pdf(["Sample Name","Inj","Area","Vial"],["STD-1","030-A-001_RT_1hr_1","030-A-002_RT_1hr_1"],False)
        options={"reportType":"dissolution","batchNumbers":["030-A-002"],"components":[]}
        result=self.run_runner(data,"--options-json",json.dumps(options))
        self.assertEqual(result.returncode,0,result.stderr.decode("utf-8"))
        rows=json.loads(result.stdout)["variables"]
        self.assertEqual([r["variable"] for r in rows],["STD-1","030-A-002_RT_1hr_1"])

    @unittest.skipUnless(REFERENCE, "Set SAMPLE_REPORT_PATH to the reference PDF.")
    def test_reference_file_and_stdin_return_identical_json(self):
        report = Path(REFERENCE)
        from_file = self.run_runner(b"", report)
        from_stdin = self.run_runner(report.read_bytes())
        for result in (from_file, from_stdin):
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8"))
            self.assertEqual(result.stderr, b"")

        extracted = json.loads(from_file.stdout)
        self.assertEqual(extracted, json.loads(from_stdin.stdout))
        self.assertEqual(set(extracted), {"variables"})
        self.assertGreater(len(extracted["variables"]), 0)
        for record in extracted["variables"]:
            self.assertEqual(set(record), {"variable", "inj", "area"})
            self.assertIsInstance(record["variable"], str)
            self.assertIsInstance(record["inj"], int)
            self.assertGreater(record["inj"], 0)
            self.assertIsInstance(record["area"], str)
            self.assertNotEqual(record["area"], "")


if __name__ == "__main__":
    unittest.main()
