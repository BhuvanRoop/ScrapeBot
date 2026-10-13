# PDF extraction subprocess

This folder runs independently of the frontend and either backend. It contains a
the application's Python report extractor. No FastAPI server or database is required.

## Files

- report_extractor.py: coordinate-based Empower Sample Summary extraction.
- runner.py: command-line/subprocess adapter for PDF bytes and JSON.
- requirements.txt: extraction dependencies only.
- test_runner.py: subprocess success and failure checks.
- test_report_extractor.py: summary-only pages and layout variation regressions.

## Install and run

From the ScrapeBot repository root, using the Python interpreter that Express
will launch:

    python -m pip install -r Extraction/requirements.txt
    python -B Extraction/runner.py "C:\Users\bhuva\Downloads\030-A-003.pdf"

On this Windows installation, the interpreter can be specified explicitly:

    & 'C:\Program Files\Python314\python.exe' -B .\Extraction\runner.py 'C:\Users\bhuva\Downloads\030-A-003.pdf'

For an Express subprocess, launch runner.py without a filename, then send the
uploaded PDF Buffer to its stdin. Collect stdout until the child process closes,
check its exit code, and parse stdout as JSON only on success. Also handle child
startup errors, stdin errors, and a timeout in the Express integration.

The runner resolves its extractor next to itself, so the caller does not need to
use Extraction as its working directory. Paths passed as filename arguments may
be absolute; relative filename arguments are relative to the caller's directory.

## Subprocess contract

Input: raw PDF bytes over stdin, or an optional PDF path argument.
Upload limit: 5 MB. The PDF signature and table layout are checked by the
extractor. Scanned PDFs require OCR and are rejected.

Success:
- Exit code 0.
- stdout contains one UTF-8 JSON object: {"variables": [...]}.
- Each record contains variable (string), inj (positive integer), area (string).
- AREA precision and scientific notation are preserved; thousands commas are
  removed.
- Blank AREA rows are skipped, just as in the current application.
- Duplicate sample names are retained as separate records, in report order.
- Statistics-only pages (Mean, Std. Dev., %RSD) are accepted and contribute no
  sample records. The complete report must contain at least one measured AREA.
- Headers may repeat, span two lines, or omit unrelated columns such as Amount.
  Sample Name, Inj and Area remain necessary; their coordinates define the cells.
- Wrapped sample names are joined. Source names, including batch-label spelling,
  are preserved instead of inferred or corrected.

Failure:
- Exit code 1 for an invalid report, empty/oversized input, or a file read error.
- Exit code 2 for missing dependencies or an unexpected extraction failure.
- stdout is empty.
- stderr contains {"detail": "..."}; library diagnostics may also appear there.
- Command-line usage/help output follows argparse's standard conventions.

Neither PDFs nor extracted JSON are saved by the runner. Express decides whether
to save the returned data.

## Deployment

Include this entire folder with the Express backend in an image that has Python.
Install this folder's requirements with the same Python executable used for the
subprocess. A copied Windows venv is not needed.

The folder in this repository is named Extraction with a capital E. Linux paths
are case-sensitive. If the image uses /app/extraction, copy it explicitly:

    COPY Extraction/ /app/extraction/

Then launch /app/extraction/runner.py with the image's Python interpreter, such as
/opt/venv/bin/python. There is no extraction endpoint or separate server process
to deploy. Docker and Express configuration are outside this folder's scope.

## Verification

From the repository root:

    python -B -m unittest discover -s Extraction -p "test_*.py" -v

To also check your real PDF with both stdin and filename input, in PowerShell:

    $env:SAMPLE_REPORT_PATH = 'C:\Users\bhuva\Downloads\030-A-003.pdf'
    $env:VARIANT_REPORT_PATH = 'C:\Users\bhuva\Downloads\030-A-011 & 012.pdf'
    python -B -m unittest discover -s Extraction -p "test_*.py" -v
