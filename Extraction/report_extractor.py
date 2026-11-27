from decimal import Decimal
import io
import re
import unicodedata

import pdfplumber


class ExtractionError(ValueError):
    """The report cannot be reliably interpreted with this template."""


AREA_PATTERN = re.compile(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[Ee][+-]?\d+)?")
INJECTION_LABELS = {"inj", "injection", "injections", "injno", "injectionno", "injectionnumber"}
FOOTER_LABELS = {"mean", "std", "stdev", "average", "printed", "page",
                 "analysed", "analyzed", "checked", "reported"}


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


def enclosing(words):
    return {"x0": min(word["x0"] for word in words),
            "x1": max(word["x1"] for word in words),
            "top": min(word["top"] for word in words),
            "bottom": max(word["bottom"] for word in words)}


def name_heading(words):
    """Identify the sample/variable heading independently of column order."""
    combined = [word for word in words if label(word) in {"samplename", "variablename", "sampleid"}]
    if len(combined) == 1:
        return enclosing(combined)
    if combined:
        return None
    for first in words:
        if label(first) not in {"sample", "variable"}:
            continue
        names = [word for word in words if label(word) == "name"
                 and abs(word["top"] - first["top"]) <= 16
                 and abs(word["x0"] - first["x0"]) <= 65]
        if names:
            return enclosing([first, min(names, key=lambda word: abs(word["x0"] - first["x0"]))])
        if label(first) == "variable":
            return enclosing([first])
    return None


def area_heading(word, words):
    if label(word) not in {"area", "peakarea"} or "%" in word["text"]:
        return False
    # Percentage/relative-area columns are not the requested absolute AREA.
    return not any(other is not word and other["text"].strip() in {"%", "Percent"}
                   and abs(other["top"] - word["top"]) <= 2
                   and min(abs(other["x0"] - word["x1"]), abs(word["x0"] - other["x1"])) < 12
                   for other in words)


def find_headers(rows, page_number, required=True):
    """Find columns by name; their position and unrelated columns may vary."""
    headers = []
    seen = set()
    for start, row in enumerate(rows):
        # Two-line headings such as "Sample" over "Name" are supported.
        windows = [(start, row)]
        has_heading_part = any(
            label(word) in INJECTION_LABELS | {"area", "sample", "samplename", "variable", "variablename"}
            for word in row
        )
        if has_heading_part and start + 1 < len(rows):
            next_row = rows[start + 1]
            if next_row[0]["top"] - row[0]["top"] <= 16:
                windows.append((start + 1, row + next_row))
        for end, words in windows:
            injections = [word for word in words if label(word) in INJECTION_LABELS]
            areas = [word for word in words if area_heading(word, words)]
            if not injections or not areas:
                continue
            inj = injections[0]
            if name_heading(words) is None:
                continue
            if len(injections) != 1 or len(areas) != 1:
                raise ExtractionError(f"Page {page_number}: ambiguous Inj or Area heading.")
            area = areas[0]
            peak = [word for word in words if label(word) == "peak"
                    and 0 <= area["x0"] - word["x1"] <= 12
                    and abs(word["top"] - area["top"]) <= 2]
            if peak:
                area = enclosing([peak[-1], area])
            key = (inj["x0"], inj["top"])
            if key not in seen:
                headers.append((start, end, words, inj, area))
                seen.add(key)
            break
    if not headers and required:
        raise ExtractionError(
            f"Page {page_number}: expected a summary table with Sample Name, Inj and Area columns."
        )
    return headers


def column_bounds(heading, header, edges):
    """Use vertical rules crossing the heading, rather than centered text gaps."""
    y = (heading["top"] + heading["bottom"]) / 2
    rules = sorted({edge["x0"] for edge in edges
                    if edge.get("orientation") == "v"
                    and edge["top"] - 1 <= y <= edge["bottom"] + 1})
    left = [x for x in rules if x <= heading["x0"] + 1]
    right = [x for x in rules if x >= heading["x1"] - 1]
    if not left or not right:
        return None
    bounds = (max(left), min(right))
    # An outer frame alone is not a column. Fall back if this enclosure also
    # contains another heading, instead of assigning a whole table to one cell.
    for word in header:
        center = (word["x0"] + word["x1"]) / 2
        if bounds[0] < center < bounds[1] and not heading["x0"] <= center <= heading["x1"]:
            return None
    return bounds


def heading_bounds(heading, header, edges):
    ruled = column_bounds(heading, header, edges)
    if ruled:
        return ruled
    before = [word["x1"] for word in header if word["x1"] <= heading["x0"]]
    after = [word["x0"] for word in header if word["x0"] >= heading["x1"]]
    return ((max(before) + heading["x0"]) / 2 if before else float("-inf"),
            (heading["x1"] + min(after)) / 2 if after else float("inf"))


def vertical_rules(edges, y):
    """Merge duplicate PDF drawing coordinates for the same table rule."""
    values = sorted(edge["x0"] for edge in edges if edge.get("orientation") == "v"
                    and edge["top"] - 1 <= y <= edge["bottom"] + 1)
    rules = []
    for value in values:
        if not rules or value - rules[-1] > 0.75:
            rules.append(value)
    return rules


def inferred_component_header(rows, edges):
    """Recognize the specific ruled Empower component table when headings are omitted.

    Require its title, eight cells, and multiple rows agreeing on row number,
    sample, vial, injection, acquisition date/time, component, RT and AREA.
    An arbitrary unlabelled numeric table must not be interpreted as this format.
    """
    title = " ".join(word["text"] for row in rows[:5] for word in row).casefold()
    if "component summary table" not in title:
        return None
    matches = []
    for row in rows:
        rules = vertical_rules(edges, (row[0]["top"] + row[0]["bottom"]) / 2)
        if len(rules) != 9:
            continue
        cells = [[word["text"] for word in row if left <= (word["x0"] + word["x1"]) / 2 < right]
                 for left, right in zip(rules, rules[1:])]
        integer = lambda values: len(values) == 1 and re.fullmatch(r"[0-9]+", values[0]) and int(values[0]) > 0
        date = " ".join(cells[4])
        if (integer(cells[0]) and cells[1] and integer(cells[2]) and integer(cells[3])
                and re.match(r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s", date, re.I)
                and re.search(r"\b\d{1,2}:\d{2}:\d{2}\b", date)
                and cells[5] and any(re.search(r"[A-Za-z]", value) for value in cells[5])
                and len(cells[6]) == 1 and AREA_PATTERN.fullmatch(cells[6][0])
                and len(cells[7]) <= 1 and (not cells[7] or AREA_PATTERN.fullmatch(cells[7][0]))):
            matches.append((row, rules, bool(cells[7])))
    if len(matches) < 2 or not any(measured for _, _, measured in matches):
        return None
    _, rules, _ = matches[0]
    if any(any(abs(a - b) > 1 for a, b in zip(rules, other)) for _, other, _ in matches):
        return None
    y = matches[0][0][0]["top"]
    labels = ["Row", "SampleName", "Vial", "Inj", "Date Acquired", "Name", "RT", "Area"]
    header = []
    for text, left, right in zip(labels, rules, rules[1:]):
        center = (left + right) / 2
        half = min(6, (right - left) / 4)
        header.append({"text": text, "x0": center - half, "x1": center + half, "top": y, "bottom": y + 8})
    first_row = rows.index(matches[0][0])
    return (first_row, first_row - 1, header, header[3], header[7])


def continued_header(rows, previous):
    """Reuse the same document's established columns on an unlabelled next page."""
    y = next((row[0]["top"] for row in rows if row[0]["text"].isdigit()), rows[0][0]["top"])
    header = [{**word, "top": y, "bottom": y + 8} for word in previous]
    inj = next(word for word in header if label(word) in INJECTION_LABELS)
    area = next(word for word in header if area_heading(word, header))
    return (0, -1, header, inj, area)


def append_name(prefix, suffix):
    separator = "" if prefix.endswith(("-", "_", "/")) or suffix.startswith(("-", "_", "/")) else " "
    return prefix + separator + suffix


def extract_page(words, page_number, edges=(), context=None):
    if not words:
        raise ExtractionError(
            f"Page {page_number} has no readable text. Scanned PDFs require OCR, "
            "which is not supported by this route."
        )
    rows = group_rows(words)
    headers = find_headers(rows, page_number, required=False)
    if not headers:
        if context and context.get("header"):
            headers = [continued_header(rows, context["header"])]
        else:
            inferred = inferred_component_header(rows, edges)
            if inferred:
                headers = [inferred]
            else:
                find_headers(rows, page_number)  # Preserve the explicit missing-column error.
    records = []

    for table_index, (_, header_end, header, inj, area) in enumerate(headers):
        sample_heading = name_heading(header)
        name_left, name_right = heading_bounds(sample_heading, header, edges)
        inj_left, inj_right = heading_bounds(inj, header, edges)
        area_left, area_right = heading_bounds(area, header, edges)
        if column_bounds(inj, header, edges) is None:
            # In borderless tables a centered Date Acquired heading leaves a
            # large apparent gap. Keep the injection aligned with its heading.
            margin = max(4, (inj["x1"] - inj["x0"]) / 4)
            inj_left = max(inj_left, inj["x0"] - margin)
            inj_right = min(inj_right, inj["x1"] + margin)

        def cell_words(row, left, right):
            return [
                word for word in row
                if left <= (word["x0"] + word["x1"]) / 2 < right
            ]

        pending = None
        leading = True
        carried = False
        continuation = context.get("continuation") if context is not None and table_index == 0 else None

        def flush():
            if pending is not None and pending["area"] is not None:
                record = {
                    "row_number": pending["row_number"],
                    "variable": pending["variable"],
                    "inj": pending["inj"],
                    "area": pending["area"],
                }
                records.append(record)
                return record
            return None

        table_end = headers[table_index + 1][0] if table_index + 1 < len(headers) else len(rows)
        for row in rows[header_end + 1:table_end]:
            if all(label(word) in {"no", "number"} or word["text"].strip() == "#" for word in row):
                continue
            row_number = None
            first = row[0]["text"]
            # Statistics and print footers are never sample readings.
            if label(row[0]) in FOOTER_LABELS or first.startswith("%"):
                flush()
                pending = None
                break
            # Unlabelled row numbers can sit to the left of the first heading.
            # Remove only this prefix, never numeric AREA or a numeric name.
            data_row = row
            if first.isdigit() and len(row) > 1 and row[0]["x1"] < min(word["x0"] for word in header) - 8:
                row_number = int(first)
                data_row = row[1:]
            name_words = cell_words(data_row, name_left, name_right)
            if name_words and (label(name_words[0]) in FOOTER_LABELS or name_words[0]["text"].startswith("%")):
                flush()
                pending = None
                break
            injections = cell_words(row, inj_left, inj_right)
            areas = cell_words(data_row, area_left, area_right)
            other_columns = [word for word in data_row if word not in name_words]
            # Append indented, name-only continuation lines to the previous row.
            if (pending is not None and name_words and not other_columns
                    and name_words[0]["x0"] >= pending["name_left"] - 2):
                pending["variable"] = append_name(pending["variable"], " ".join(word["text"] for word in name_words))
                continue
            if leading and continuation and name_words and not other_columns:
                previous = continuation["record"]
                previous["variable"] = append_name(previous["variable"], " ".join(word["text"] for word in name_words))
                carried = True
                continue

            if not name_words and not injections and not areas:
                continue
            if row_number is None and not injections and not areas:
                continue
            flush()
            pending = None
            leading = False
            variable_words = name_words
            variable = " ".join(word["text"] for word in variable_words).strip()
            location = f"Page {page_number}, row {first}"
            if not variable:
                raise ExtractionError(f"{location}: missing Sample Name.")
            if len(injections) != 1 or not re.fullmatch(r"[0-9]+", injections[0]["text"]):
                raise ExtractionError(f"{location}: missing or invalid Inj value.")
            injection = int(injections[0]["text"])
            if injection < 1:
                raise ExtractionError(f"{location}: Inj must be a positive integer.")
            if len(areas) > 1:
                raise ExtractionError(f"{location}: ambiguous AREA cell.")
            pending = {
                "row_number": row_number,
                "variable": variable,
                "inj": injection,
                "area": normalize_area(areas[0]["text"]) if areas else None,
                "name_left": variable_words[0]["x0"],
            }
        tail = flush()
        if context is not None:
            context["header"] = header
            context["continuation"] = {"record": tail} if tail is not None else continuation if leading and carried else None

    # A page may contain only statistics, an empty table, or blank AREA rows.
    # Require measured readings across the entire document instead.
    return records


def component_key(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def batch_key(value):
    value = unicodedata.normalize("NFC", value).casefold().strip()
    value = re.sub(r"[\u2010-\u2015]", "-", value)
    value = re.sub(r"\s*([/_-])\s*", r"\1", value)
    return re.sub(r"[\s_-]+", "-", value)


def extract_report(data, report_type=None, batch_numbers=None, components=None):
    if report_type not in (None, "assay", "dissolution"):
        raise ExtractionError("Choose dissolution or assay as the report type.")
    for values, title in [(batch_numbers, "Batch numbers"), (components, "Components")]:
        if values is not None and (not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values)):
            raise ExtractionError(title + " must be a list of nonempty text values.")
    result = _extract_report(data, report_type, components)
    if report_type is None and not batch_numbers and not components:
        return result  # Preserve the legacy subprocess contract.
    rows = result["variables"]
    warnings = []
    if report_type == "assay" and components:
        allowed = {component_key(c) for c in components}
        rows = [r for r in rows if component_key(r.get("component", "")) in allowed]
        found = {component_key(r.get("component", "")) for r in rows}
        missing = [c for c in components if component_key(c) not in found]
        if missing:
            warnings.append("No measured summary rows found for components: " + ", ".join(missing))
    if batch_numbers:
        def matches(name, batch):
            value, prefix = batch_key(name), batch_key(batch)
            return value == prefix or (value.startswith(prefix) and value[len(prefix):len(prefix)+1] in {"-", "/", "("})
        def reference(name):
            return bool(re.match(r"^(?:(?:b[_. -]*)?(?:standard|std)|bkt|bracket)", name, re.I))
        tests = [r for r in rows if not reference(r["variable"]) and any(matches(r["variable"], b) for b in batch_numbers)]
        if not tests:
            raise ExtractionError("No test variables matched the selected batch numbers and components. Check the entered names against the summary tables.")
        missing = [b for b in batch_numbers if not any(matches(r["variable"], b) for r in tests)]
        if missing:
            warnings.append("No test variables found for batches: " + ", ".join(missing))
        rows = [r for r in rows if reference(r["variable"]) or any(matches(r["variable"], b) for b in batch_numbers)]
    if not rows:
        raise ExtractionError("No measured summary rows matched the selected components.")
    return {"variables": rows, **({"warnings": warnings} if warnings else {})}


def _extract_report(data, report_type=None, selected_components=None):
    if not data.startswith(b"%PDF-"):
        raise ExtractionError("The uploaded content is not a PDF.")
    records = []
    context = {}
    try:
        with pdfplumber.open(io.BytesIO(data)) as document:
            component_records = []
            components = set()
            component_context = {}
            current_component = None
            for number, page in enumerate(document.pages if report_type != "dissolution" else [], 1):
                words = page.extract_words(x_tolerance=1, y_tolerance=2)
                rows = group_rows(words)
                headers = find_headers(rows, number, required=False)
                text = " ".join(w["text"] for w in words)
                if not headers and re.search(r"\bchromatogram\b", text, re.I):
                    continue
                # Component captions, rather than page boundaries, delimit tables.
                # A page can finish one component before starting another table.
                titles = []
                for i, row in enumerate(rows):
                    match = re.match(r"^(?:Component\s+)?Name:\s*(.+)$",
                                     " ".join(w["text"] for w in row), re.I)
                    if match:
                        titles.append((i, match.group(1).strip()))
                segments = [(0, titles[0][0] if titles else len(rows), None)]
                segments += [(i + 1, titles[j + 1][0] if j + 1 < len(titles) else len(rows), name)
                             for j, (i, name) in enumerate(titles)]
                for start, end, name in segments:
                    if name:
                        if name != current_component:
                            # Retain verified geometry, but never join names across components.
                            component_context = {k: v for k, v in component_context.items() if k == "header"}
                        current_component = name
                        components.add(name)
                    block_rows = rows[start:end]
                    if not current_component or not block_rows:
                        continue
                    if selected_components and component_key(current_component) not in {component_key(c) for c in selected_components}:
                        continue
                    block_headers = find_headers(block_rows, number, required=False)
                    if not block_headers and not component_context.get("header"):
                        continue
                    # Preserve a continuation at the top even if a new header follows.
                    boundaries = [h[0] for h in block_headers]
                    starts = ([0] if not boundaries or boundaries[0] > 0 else []) + boundaries
                    for j, first in enumerate(starts):
                        last = starts[j + 1] if j + 1 < len(starts) else len(block_rows)
                        if first == 0 and boundaries and boundaries[0] > 0 and not component_context.get("header"):
                            continue
                        selected = block_rows[first:last]
                        if first not in boundaries:
                            # Document metadata before a repeated heading is not a
                            # continuation. Keep any real top-of-page rows preceding it.
                            for i, row in enumerate(selected):
                                line = " ".join(w["text"] for w in row)
                                if re.search(r"\bsummary\s+(?:table|report)\b|^OQ\b|^Database\s+Service:", line, re.I):
                                    selected = selected[:i]
                                    break
                        block = [w for row in selected for w in row]
                        if not block:
                            continue
                        for record in extract_page(block, number, page.edges, component_context):
                            record["component"] = current_component
                            # Keep the same dict: a following page can finish its name.
                            component_records.append(record)
            measured = [r for r in component_records if not re.match(r"^(blank|diluent|media|medium)(?:\b|_)",r["variable"],re.I)]
            tests = [r for r in measured if not re.search(r"standard|\bstd\b|bkt",r["variable"],re.I)]
            single_assay = bool(components and tests and not any(re.search(r"\d+(?:\.\d+)?\s*(?:hours?|hrs?|h|minutes?|mins?|m)[_-]\d+",r["variable"],re.I) for r in tests))
            if report_type == "assay" or (report_type is None and (len(components)>1 or single_assay)):
                if not measured:
                    raise ExtractionError("No measured assay rows were found for the requested components. Check the component names against the summary table captions.")
                return {"variables":[{"component":r["component"],"variable":r["variable"].replace("\ufffdC", "\u00b0C"),"inj":r["inj"],"area":r["area"]} for r in measured]}
            for number, page in enumerate(document.pages, 1):
                records.extend(extract_page(
                    page.extract_words(x_tolerance=1, y_tolerance=2), number, page.edges, context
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
