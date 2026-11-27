"""Run PDF extraction as a subprocess: PDF bytes in, JSON out."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

# Keep subprocess execution from creating cache files in the application tree.
sys.dont_write_bytecode = True

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def read_pdf(filename):
    """Read at most 5 MB plus one byte to detect oversized uploads."""
    if filename is None:
        data = sys.stdin.buffer.read(MAX_UPLOAD_BYTES + 1)
    else:
        with filename.open("rb") as source:
            data = source.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise ValueError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("The PDF must be 5 MB or smaller.")
    return data


def write_error(message, exit_code):
    payload = json.dumps({"detail": message}, ensure_ascii=False)
    sys.stderr.buffer.write((payload + "\n").encode("utf-8"))
    sys.stderr.buffer.flush()
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "filename",
        nargs="?",
        type=Path,
        help="Optional PDF path. When omitted, read PDF bytes from stdin.",
    )
    parser.add_argument("--options-json", help="JSON reportType, batchNumbers and assay components supplied by Express.")
    args = parser.parse_args(argv)

    try:
        options = json.loads(args.options_json) if args.options_json else {}
        if not isinstance(options, dict) or set(options) - {"reportType", "batchNumbers", "components"}:
            raise ValueError("Extraction options must contain only reportType, batchNumbers and components.")
        data = read_pdf(args.filename)
    except (OSError, ValueError) as error:
        return write_error(str(error), 1)

    try:
        # Imports or future extractor print statements must not corrupt stdout.
        with redirect_stdout(sys.stderr):
            if __package__:
                from .report_extractor import ExtractionError, extract_report
            else:
                from report_extractor import ExtractionError, extract_report
    except ImportError as error:
        return write_error(
            "Extraction dependencies could not be loaded. Install "
            f"Extraction/requirements.txt with this Python interpreter. {error}",
            2,
        )

    try:
        with redirect_stdout(sys.stderr):
            result = extract_report(data, report_type=options.get("reportType"), batch_numbers=options.get("batchNumbers"),
                                    components=options.get("components") if options.get("reportType") == "assay" else None)
            payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    except ExtractionError as error:
        return write_error(str(error), 1)
    except Exception as error:
        return write_error(f"Extraction failed unexpectedly: {error}", 2)

    # Write explicit UTF-8 bytes on Windows as well as Linux.
    sys.stdout.buffer.write((payload + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
