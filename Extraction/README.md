# PDF extraction subprocess

Single- and multi-component assay summaries are also supported. Only summary table regions
are read; chromatograms, blank samples and blank AREA cells are ignored. Assay
rows carry an additional `component` string so identically named standards cannot
be mixed between components. This metadata is saved in Variables. The existing
dissolution response retains its three-field reading contract. Set
`ASSAY_REPORT_PATH` to run the supplied seven-page assay PDF regression test.
Component captions and verified column geometry carry across pages. Wrapped
names, headerless continuation pages, repeated/reordered headings and pages
finishing one component before starting another are supported. There is no fixed
page, component, batch or test count. This still requires readable PDF text and
identifiable table headings; scans require OCR and arbitrary unlabeled layouts
are not inferred.

This folder runs independently of the frontend and either backend. It contains a
the application's Python report extractor. No FastAPI server or database is required.

## Upload selections

The upload form supplies a `reportType` (`dissolution` or `assay`), a list of
test `batchNumbers`, and, for assay, a list of `components`. Express validates
these selections and passes them to the Python subprocess using `--options-json`.
The PDF continues to be sent on stdin. Existing callers without options retain
automatic detection and the previous JSON response contract.

An explicit type takes precedence over automatic detection. Assay component
names match captions case-insensitively with normalized whitespace. Only selected
component tables are interpreted. Batch matching uses the complete batch prefix,
not a substring (030-A-01 does not match 030-A-012); underscore/hyphen batch
separators are accepted. Original extracted names and decimal values are retained.
Common standard and bracketing variables are kept for the selected components
regardless of batch selection. Unknown reference names remain available for review.

No matching test readings produces a clear extraction error. If some selected
batches/components are absent but other selected tests exist, `warnings` lists
the missing selections. The upload page shows these warnings before saving.
Type and selections are saved in Variables so prefill uses the selected workflow.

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
  Sample Name (or SampleName/Variable Name), Inj/Injection and Area/Peak Area
  are identified by their names, in any column order. Other columns, including
  Vial, Date Acquired, Height, Amount and percentage AREA, are not returned.
- Both Sample Summary and Component Summary tables are supported. When vertical
  table rules are present, they define the column boundaries. This separates
  SampleName from Vial and prevents left-aligned dates from entering the narrow
  Inj cell beneath a centered Date Acquired heading. PDFs without usable rules
  use header positions and injection alignment. Ambiguous or missing required
  headings/readings are rejected instead of silently returning wrong data.
- Later pages may omit headings: columns are carried forward only within the
  current PDF. Wrapped names can continue across a page boundary and are joined
  before returning JSON. Hyphen-delimited names are rejoined without inserting
  spaces into the identifier.
- A headerless first page is accepted only for the verified ruled, eight-column
  Component Summary format (row, sample, vial, injection, acquisition date/time,
  component name, RT, AREA). Its title and multiple agreeing rows are checked;
  this fallback does not guess AREA from an arbitrary unlabelled numeric table.
- Wrapped sample names are joined. Source names, including batch-label spelling,
  are preserved instead of inferred or corrected.
- Names for both dissolution and assay are preserved. The dissolution response stays
  `{ "variables": [{ "variable": "...", "inj": 1, "area": "123.4500" }] }`;
  assay readings also carry `component`. The assay path omits blank/diluent/media
  rows and blank AREA cells; measured values retain their original precision.

## Naming convention and dissolution prefill

The supplied naming procedure and older reports are supported by
`shared/reportNames.js`, used by `backend/services/reportPrefill.js`:

- Standard preparation: STD-1, STANDARD-1, Standard solution-1 and
  Standard_Solution_1 (likewise preparation 2). Both preparations are retained in
  extracted JSON and saved in Variables. All dissolution drafts share preparation
  1 for Dn and preparation 2 (injections 1 and 2) for the similarity factor.
- Brackets: BKT STD-1, BKT_STD_1, B.STD-1, B.Standard-1 and B.Standard -1.
  Brackets remain sorted numerically and are not associated with sampling times.
- Dissolution: 031-A-001-Initial-5MIN-1 and
  031-A-001-1M-40C/75%RH-PVC/Aclar-0.25HOURS-1; older underscore names remain valid.
- Time: minutes/min/mins/m and hours/hour/hr/hrs/h, including decimal values.
- Conditions: Initial, RT, 1M-40C/75%RH, 3M-60C, 6M-30C/65%RH,
  1M-25C/60%RH; the procedure's shortened 75% spelling is recognized as humidity.
- Packs: Glass bottle, HDPE bottle, PVC/ACLAR and ALU/ALU.
- Assay: 031-A-001, 031-A-001-Initial--1 and
  031-A-001-1M-40C/75%RH-PVC/Aclar--1. Component-labelled assay data uses the
  assay calculation workflow and never becomes a fabricated dissolution time point.

Dissolution drafts are separate for each batch/condition/pack combination.
The original variable string is retained, including separators and spelling.
Column detection is independent of these naming conventions. Scans still need
OCR; this implementation does not claim to infer arbitrary unlabeled tables.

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
    $env:COMPONENT_REPORT_PATH = 'C:\Users\bhuva\Downloads\030-A-016.pdf'
    $env:HEADERLESS_REPORT_PATH = 'C:\Users\bhuva\Downloads\031-A-001 1M Sample Set report-2.pdf'
    $env:CONTINUATION_REPORT_PATH = 'C:\Users\bhuva\Downloads\184582 1M & 031-A-001 Ini Sample Set report-1.pdf'
    python -B -m unittest discover -s Extraction -p "test_*.py" -v
