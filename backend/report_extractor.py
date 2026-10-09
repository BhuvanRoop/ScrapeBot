from decimal import Decimal
import io
import re

import pdfplumber


class ExtractionError(ValueError):
    """The report cannot be reliably interpreted with this template."""


AREA_PATTERN = re.compile(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[Ee][+-]?\d+)?")


def normalize_area(text):
    text = text.strip()
    if not text:
        return None
    if not AREA_PATTERN.fullmatch(text):
        raise ExtractionError(f"Unrecognized AREA value: {text!r}.")
    value = text.replace(",", "")
    if not Decimal(value).is_finite():
        raise ExtractionError("AREA must be a finite number.")
    return value


def group_rows(words, tolerance=2):
    """PDF storage order can be column-wise; match words by vertical position."""
    def center(word):
        return (word["top"] + word["bottom"]) / 2

    rows = []
    for word in sorted(words, key=lambda w: (center(w), w["x0"])):
        if not rows or abs(center(word) - center(rows[-1][0])) > tolerance:
            rows.append([])
        rows[-1].append(word)
    return [sorted(row, key=lambda w: w["x0"]) for row in rows]


def extract_page(words, page_number):
    if not words:
        raise ExtractionError(f"Page {page_number} has no readable text. Scanned PDFs require OCR, which is not supported by this route.")
    rows = group_rows(words)
    required = {"sample", "name", "inj", "channel", "rt", "area", "height", "amount"}
    headers = [(i, row) for i, row in enumerate(rows) if required <= {w["text"].casefold() for w in row}]
    if len(headers) != 1:
        raise ExtractionError(f"Page {page_number}: expected one Empower summary table with Sample Name, Inj and Area columns.")
    header_index, header = headers[0]

    def heading(label):
        matches = [word for word in header if word["text"].casefold() == label]
        if len(matches) != 1:
            raise ExtractionError(f"Page {page_number}: ambiguous {label} heading.")
        return matches[0]

    inj, channel, rt, area, height = [heading(label) for label in ("inj", "channel", "rt", "area", "height")]
    if not inj["x0"] < channel["x0"] < rt["x0"] < area["x0"] < height["x0"]:
        raise ExtractionError(f"Page {page_number}: unsupported column order.")
    inj_left = inj["x0"] - 2
    inj_right = (inj["x1"] + channel["x0"]) / 2
    area_left = (rt["x1"] + area["x0"]) / 2
    area_right = (area["x1"] + height["x0"]) / 2

    def cell_words(row, left, right):
        return [word for word in row if left <= (word["x0"] + word["x1"]) / 2 < right]

    records = []
    for row in rows[header_index + 1:]:
        name_words = [word for word in row if word["x0"] < inj_left]
        if not name_words:
            continue
        first = name_words[0]["text"]
        if first in {"Mean", "Std.", "%"}:
            break
        if not first.isdigit():
            continue
        variable = " ".join(word["text"] for word in name_words[1:]).strip()
        if not variable:
            raise ExtractionError(f"Page {page_number}, row {first}: missing Sample Name.")
        injections = cell_words(row, inj_left, inj_right)
        if len(injections) != 1 or not re.fullmatch(r"[0-9]+", injections[0]["text"]):
            raise ExtractionError(f"Page {page_number}, row {first}: missing or invalid Inj value.")
        injection = int(injections[0]["text"])
        if injection < 1:
            raise ExtractionError(f"Page {page_number}, row {first}: Inj must be a positive integer.")
        areas = cell_words(row, area_left, area_right)
        if len(areas) > 1:
            raise ExtractionError(f"Page {page_number}, row {first}: ambiguous AREA cell.")
        if(areas):
            if (normalize_area(areas[0]["text"])is not None):
                records.append({
                    "row_number": int(first),
                    "variable": variable,
                    "inj": injection,
                    "area": normalize_area(areas[0]["text"] ),
                })
    if not records:
        raise ExtractionError(f"Page {page_number}: no numbered sample rows found.")
    return records


def extract_report(data):
    if not data.startswith(b"%PDF-"):
        raise ExtractionError("The uploaded content is not a PDF.")
    records = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as document:
            # if not 1 <= len(document.pages) <= 50:
            #     raise ExtractionError("Reports must contain between 1 and 50 pages.")
            for number, page in enumerate(document.pages, 1):
                records.extend(extract_page(page.extract_words(x_tolerance=1, y_tolerance=2), number))
    except ExtractionError:
        raise
    except Exception as error:
        raise ExtractionError("The PDF could not be read.") from error
    # if [record["row_number"] for record in records] != list(range(1, len(records) + 1)):
    #     raise ExtractionError("Sample rows are missing, duplicated or out of order. Check the report layout.")
    # print(records)
    return {"variables": [
        {"variable": record["variable"], "inj": record["inj"], "area": record["area"]}
        for record in records
    ]}
