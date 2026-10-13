from decimal import Decimal
import io
import re

import pdfplumber


class ExtractionError(ValueError):
    """The report cannot be reliably interpreted with this template."""


AREA_PATTERN = re.compile(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[Ee][+-]?\d+)?")
INJECTION_LABELS = {"inj", "injection", "injections"}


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
    """PDF text can be column-wise; group by vertical position first."""
    def center(word):
        return (word["top"] + word["bottom"]) / 2

    rows = []
    for word in sorted(words, key=lambda item: (center(item), item["x0"])):
        if not rows or abs(center(word) - center(rows[-1][0])) > tolerance:
            rows.append([])
        rows[-1].append(word)
    return [sorted(row, key=lambda word: word["x0"]) for row in rows]


def label(word):
    return re.sub(r"[^a-z0-9]", "", word["text"].casefold())


def find_headers(rows, page_number):
    """Recognize required columns without requiring RT/Height/Amount."""
    headers = []
    seen = set()
    for start, row in enumerate(rows):
        # Two-line headings such as "Sample" over "Name" are supported.
        windows = [(start, row)]
        has_heading_part = any(
            label(word) in INJECTION_LABELS | {"area", "sample", "samplename"}
            for word in row
        )
        if has_heading_part and start + 1 < len(rows):
            next_row = rows[start + 1]
            if next_row[0]["top"] - row[0]["top"] <= 16:
                windows.append((start + 1, row + next_row))
        for end, words in windows:
            injections = [word for word in words if label(word) in INJECTION_LABELS]
            areas = [word for word in words if label(word) == "area"]
            if not injections or not areas:
                continue
            inj = injections[0]
            left_labels = {label(word) for word in words if word["x0"] < inj["x0"]}
            if not ("samplename" in left_labels or {"sample", "name"} <= left_labels):
                continue
            if len(injections) != 1 or len(areas) != 1:
                raise ExtractionError(f"Page {page_number}: ambiguous Inj or Area heading.")
            area = areas[0]
            if inj["x0"] >= area["x0"]:
                raise ExtractionError(f"Page {page_number}: unsupported Sample Name/Inj/Area order.")
            key = (inj["x0"], inj["top"])
            if key not in seen:
                headers.append((start, end, words, inj, area))
                seen.add(key)
            break
    if not headers:
        raise ExtractionError(
            f"Page {page_number}: expected a summary table with Sample Name, Inj and Area columns."
        )
    return headers


def extract_page(words, page_number):
    if not words:
        raise ExtractionError(
            f"Page {page_number} has no readable text. Scanned PDFs require OCR, "
            "which is not supported by this route."
        )
    rows = group_rows(words)
    headers = find_headers(rows, page_number)
    records = []

    for table_index, (_, header_end, header, inj, area) in enumerate(headers):
        # Compute cell boundaries from this table's actual column headings.
        inj_left = inj["x0"] - 2
        following_inj = [word["x0"] for word in header if word["x0"] >= inj["x1"]]
        inj_right = (inj["x1"] + min(following_inj)) / 2
        preceding_area = [word["x1"] for word in header if word["x1"] <= area["x0"]]
        area_left = (max(preceding_area) + area["x0"]) / 2
        following_area = [word["x0"] for word in header if word["x0"] >= area["x1"]]
        area_right = (area["x1"] + min(following_area)) / 2 if following_area else float("inf")

        def cell_words(row, left, right):
            return [
                word for word in row
                if left <= (word["x0"] + word["x1"]) / 2 < right
            ]

        pending = None

        def flush():
            if pending is not None and pending["area"] is not None:
                records.append({
                    "row_number": pending["row_number"],
                    "variable": pending["variable"],
                    "inj": pending["inj"],
                    "area": pending["area"],
                })

        table_end = headers[table_index + 1][0] if table_index + 1 < len(headers) else len(rows)
        for row in rows[header_end + 1:table_end]:
            name_words = [word for word in row if word["x0"] < inj_left]
            if not name_words:
                continue
            first = name_words[0]["text"]
            # Statistics and print footers are never sample readings.
            if label(name_words[0]) in {"mean", "std", "stdev", "average", "printed", "page"} or first.startswith("%"):
                flush()
                pending = None
                break

            injections = cell_words(row, inj_left, inj_right)
            other_columns = [word for word in row if word["x0"] >= inj_left]
            # Append indented, name-only continuation lines to the previous row.
            if (pending is not None and not other_columns
                    and name_words[0]["x0"] >= pending["name_left"] - 2):
                pending["variable"] += " " + " ".join(word["text"] for word in name_words)
                continue

            numbered = first.isdigit()
            if not numbered and not injections:
                continue
            flush()
            pending = None
            variable_words = name_words[1:] if numbered else name_words
            variable = " ".join(word["text"] for word in variable_words).strip()
            context = f"Page {page_number}, row {first}"
            if not variable:
                raise ExtractionError(f"{context}: missing Sample Name.")
            if len(injections) != 1 or not re.fullmatch(r"[0-9]+", injections[0]["text"]):
                raise ExtractionError(f"{context}: missing or invalid Inj value.")
            injection = int(injections[0]["text"])
            if injection < 1:
                raise ExtractionError(f"{context}: Inj must be a positive integer.")
            areas = cell_words(row, area_left, area_right)
            if len(areas) > 1:
                raise ExtractionError(f"{context}: ambiguous AREA cell.")
            pending = {
                "row_number": int(first) if numbered else None,
                "variable": variable,
                "inj": injection,
                "area": normalize_area(areas[0]["text"]) if areas else None,
                "name_left": variable_words[0]["x0"],
            }
        flush()

    # A page may contain only statistics, an empty table, or blank AREA rows.
    # Require measured readings across the entire document instead.
    return records


def extract_report(data):
    if not data.startswith(b"%PDF-"):
        raise ExtractionError("The uploaded content is not a PDF.")
    records = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as document:
            for number, page in enumerate(document.pages, 1):
                records.extend(extract_page(
                    page.extract_words(x_tolerance=1, y_tolerance=2), number
                ))
    except ExtractionError:
        raise
    except Exception as error:
        raise ExtractionError("The PDF could not be read.") from error
    if not records:
        raise ExtractionError("The report contains no sample rows with an AREA value.")
    return {"variables": [
        {"variable": row["variable"], "inj": row["inj"], "area": row["area"]}
        for row in records
    ]}
