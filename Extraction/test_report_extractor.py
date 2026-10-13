import os
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from report_extractor import ExtractionError, extract_page, extract_report


def word(text, x, y, width=None):
    return {"text": text, "x0": x, "x1": x + (width if width is not None else len(text) * 4),
            "top": y, "bottom": y + 8}


def header(y=0, optional=True):
    words = [word("Sample", 70, y), word("Name", 104, y),
             word("Inj.", 180, y), word("AREA", 340, y)]
    if optional:
        words += [word("RT", 280, y), word("Height", 420, y)]
    return words


def reading(number=1, name="Batch_15mins_1", inj="1", area="123.4500", y=20):
    words = [word(str(number), 20, y), word(name, 50, y, 110)]
    if inj is not None:
        words.append(word(inj, 185, y, 8))
    if area is not None:
        words.append(word(area, 340, y, 30))
    return words


class ExtractorLayoutTests(unittest.TestCase):
    def test_statistics_only_page_is_valid_but_contributes_no_variables(self):
        words = header() + [word("Mean", 20, 20), word("999", 340, 20)]
        self.assertEqual(extract_page(words, 3), [])

    def test_optional_columns_and_heading_case_punctuation(self):
        rows = extract_page(header(optional=False) + reading(), 1)
        self.assertEqual(rows[0]["area"], "123.4500")
        self.assertEqual(rows[0]["variable"], "Batch_15mins_1")

    def test_repeated_headers_do_not_drop_the_last_row_before_the_header(self):
        words = header() + reading(y=20) + header(y=30) + reading(2, y=50)
        rows = extract_page(words, 1)
        self.assertEqual([row["row_number"] for row in rows], [1, 2])

    def test_wrapped_variable_name_and_footer(self):
        words = header() + reading(name="Batch_15mins_1")
        words += [word("(15mg)", 50, 30), word("Printed", 20, 50)]
        rows = extract_page(words, 1)
        self.assertEqual(rows[0]["variable"], "Batch_15mins_1 (15mg)")

    def test_two_line_header(self):
        words = [word("Sample", 70, 0), word("Name", 104, 10),
                 word("Inj", 180, 10), word("Area", 340, 10)]
        self.assertEqual(len(extract_page(words + reading(y=30), 1)), 1)

    def test_blank_areas_are_skipped_and_zero_is_retained(self):
        rows = extract_page(header() + reading(area=None) + reading(2, area="0", y=40), 1)
        self.assertEqual([row["area"] for row in rows], ["0"])

    def test_duplicates_and_decimal_precision_are_retained(self):
        value = "1,234.4500"
        rows = extract_page(header() + reading(area=value) + reading(2, area=value, y=40), 1)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["area"], "1234.4500")

    def test_invalid_injection_or_ambiguous_area_is_not_silently_skipped(self):
        with self.assertRaisesRegex(ExtractionError, "invalid Inj"):
            extract_page(header() + reading(inj=None), 1)
        with self.assertRaisesRegex(ExtractionError, "ambiguous AREA"):
            extract_page(header() + reading() + [word("456", 375, 20, 10)], 1)

    def test_statistics_only_document_has_no_measurements(self):
        document = MagicMock()
        document.__enter__.return_value.pages = [MagicMock()]
        document.__enter__.return_value.pages[0].extract_words.return_value = (
            header() + [word("Mean", 20, 20)]
        )
        with patch("report_extractor.pdfplumber.open", return_value=document):
            with self.assertRaisesRegex(ExtractionError, "no sample rows"):
                extract_report(b"%PDF-test")

    def test_scanned_and_unrecognized_layouts_have_clear_errors(self):
        with self.assertRaisesRegex(ExtractionError, "OCR"):
            extract_page([], 1)
        with self.assertRaisesRegex(ExtractionError, "Sample Name"):
            extract_page([word("Unrelated", 20, 0)], 1)

    @unittest.skipUnless(os.getenv("VARIANT_REPORT_PATH"), "Set VARIANT_REPORT_PATH.")
    def test_real_report_with_statistics_only_final_page(self):
        rows = extract_report(Path(os.environ["VARIANT_REPORT_PATH"]).read_bytes())["variables"]
        self.assertEqual(len(rows), 49)
        self.assertEqual(rows[0], {"variable": "B.Standard 1", "inj": 1, "area": "1287294"})
        self.assertEqual(rows[-1], {"variable": "03-A-012_24hrs_3", "inj": 1, "area": "1120094"})
        self.assertFalse(any(row["variable"].startswith(("Mean", "Std.", "%")) for row in rows))


if __name__ == "__main__":
    unittest.main()
