import os
import itertools
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from report_extractor import ExtractionError, extract_page, extract_report


def summary_pdf(columns, names, ruled):
    """Small real text PDF fixture using only stdlib, without an authoring dependency."""
    commands = []
    def text(x, y, value):
        escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        commands.append(f"BT /F1 6 Tf {x} {y} Td ({escaped}) Tj ET")
    for index, heading in enumerate(columns):
        text(70 + index * 170, 360, heading)
    for row, name in enumerate(names):
        text(20, 340 - row * 20, str(row + 1))
        values = {"Area": "1234567.4500", "Vial": "99", "Sample Name": name, "Inj": "2"}
        for column, heading in enumerate(columns):
            text(75 + column * 170, 340 - row * 20, values[heading])
    if ruled:
        for index in range(5):
            x = 60 + index * 170
            commands.append(f"{x} 220 m {x} 380 l S")
    stream = "\n".join(commands).encode("ascii")
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 800 400] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
               b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    output = b"%PDF-1.4\n"
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output += str(index).encode() + b" 0 obj\n" + obj + b"\nendobj\n"
    xref = len(output)
    output += b"xref\n0 6\n0000000000 65535 f \n"
    output += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:])
    return output + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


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


def component_table(inj="1", extra_area=False):
    # Representative coordinates from 030-A-016: the date header is centered,
    # but Saturday starts directly beside the narrow injection cell.
    headings = [word("SampleName", 99, 0, 51), word("Vial", 176, 0, 14),
                word("Inj", 198, 0, 9), word("Date", 272, 0),
                word("Acquired", 292, 0), word("Name", 400, 0),
                word("RT", 446, 0), word("Area", 477, 0, 17)]
    words = headings + [word("3", 54, 20), word("BKT_STD_9", 80, 20, 47),
                        word("2", 176, 20), word("Saturday,", 214, 20, 35),
                        word("October", 252, 20), word("17,", 283, 20),
                        word("2026", 297, 20), word("upadacitinib", 388, 20, 46),
                        word("3.625", 441, 20, 21), word("1317656", 469, 20, 33)]
    if inj is not None:
        words.append(word(inj, 202, 20, 5))
    if extra_area:
        words.append(word("99", 490, 20, 8))
    edges = [{"orientation": "v", "x0": x, "top": -4, "bottom": 100}
             for x in [36, 76.5, 172.3, 194.2, 210.7, 384.3, 437.4, 465.6, 505.4]]
    return words, edges


class ExtractorLayoutTests(unittest.TestCase):
    def document(self, *pages):
        document = MagicMock()
        document.__enter__.return_value.pages = []
        for words, edges in pages:
            page = MagicMock()
            page.extract_words.return_value = words
            page.edges = edges
            document.__enter__.return_value.pages.append(page)
        return document

    def test_unlabelled_next_page_reuses_columns_and_completes_the_previous_name(self):
        document = self.document(
            (header() + reading(name="031-A-001-Initial-", area="100"), []),
            ([word("15MIN-1",50,0)] + reading(2,name="031-A-001-Initial-",area="200") +
             [word("30MIN-1",50,30)], []),
        )
        with patch("report_extractor.pdfplumber.open", return_value=document):
            self.assertEqual(extract_report(b"%PDF-test"), {"variables":[
                {"variable":"031-A-001-Initial-15MIN-1","inj":1,"area":"100"},
                {"variable":"031-A-001-Initial-30MIN-1","inj":1,"area":"200"},
            ]})

    def test_name_only_continuation_page_does_not_lose_the_pending_record(self):
        document = self.document(
            (header() + reading(name="031-A-001-Initial-", area="100"), []),
            ([word("15MIN-",50,0)], []), ([word("1",50,0)], []),
        )
        with patch("report_extractor.pdfplumber.open", return_value=document):
            rows = extract_report(b"%PDF-test")["variables"]
        self.assertEqual(rows, [{"variable":"031-A-001-Initial-15MIN-1","inj":1,"area":"100"}])

    def test_headerless_component_table_requires_a_verified_eight_column_structure(self):
        original, edges = component_table()
        words = [word("Component",100,-30),word("Summary",150,-30),word("Table",190,-30)]
        for y in [20,40]:
            words += [{**item,"top":y,"bottom":y+8} for item in original if item["top"]==20]
            words += [word("7:09:19",323,y,31),word("PM",358,y,12),word("IST",372,y,10)]
        rows = extract_page(words,1,edges)
        self.assertEqual([row["variable"] for row in rows],["BKT_STD_9","BKT_STD_9"])
        self.assertEqual([row["area"] for row in rows],["1317656","1317656"])
        with self.assertRaisesRegex(ExtractionError,"Sample Name"):
            extract_page(words[3:],1,edges)  # Missing the component-summary identity.
        with self.assertRaisesRegex(ExtractionError,"Sample Name"):
            extract_page([item for item in words if item["text"]!="Saturday,"],1,edges)

    def test_column_context_does_not_leak_between_separate_documents(self):
        first = self.document((header()+reading(),[]))
        with patch("report_extractor.pdfplumber.open", return_value=first):
            self.assertEqual(len(extract_report(b"%PDF-test")["variables"]),1)
        second = self.document((reading(),[]))
        with patch("report_extractor.pdfplumber.open", return_value=second):
            with self.assertRaisesRegex(ExtractionError,"Sample Name"):
                extract_report(b"%PDF-test")

    def test_real_pdf_column_order_and_naming_do_not_change_the_response_contract(self):
        names = ["STD-1", "B.Standard -1", "031-A-001-Initial--1",
                 "031-A-001-1M-40C/75%RH-PVC/Aclar-0.25HOURS-1"]
        for columns in [["Sample Name", "Vial", "Inj", "Area"], ["Area", "Inj", "Sample Name", "Vial"]]:
            for ruled in [False, True]:
                with self.subTest(columns=columns, ruled=ruled):
                    result = extract_report(summary_pdf(columns, names, ruled))
                    self.assertEqual(result, {"variables": [{"variable": name, "inj": 2, "area": "1234567.4500"}
                                                            for name in names]})

    def test_numeric_sample_name_is_not_mistaken_for_a_row_counter(self):
        words = header() + [word("1350518", 50, 20, 35), word("(15mg)", 95, 20),
                            word("1", 185, 20, 8), word("123.4500", 340, 20, 30)]
        self.assertEqual(extract_page(words,1)[0]["variable"], "1350518 (15mg)")

    def test_statistics_are_skipped_when_the_name_column_is_not_the_first_column(self):
        words=[word("Area",70,0),word("Inj",240,0),word("SampleName",410,0),
               word("100",75,20),word("1",245,20),word("STD-1",415,20),
               word("100",75,40),word("Mean",415,40)]
        rows=extract_page(words,1)
        self.assertEqual([row["variable"] for row in rows],["STD-1"])

    def test_required_columns_can_be_reordered_among_other_columns_with_or_without_rules(self):
        name = "031-A-001-1M-40C/75%RH-PVC/Aclar-0.25HOURS-1"
        for order in itertools.permutations(["Area", "Vial", "Sample Name", "Inj"]):
            for ruled in [False, True]:
                with self.subTest(order=order, ruled=ruled):
                    words = [word("1",20,20)]
                    values = {"Area":"1234567.4500","Vial":"99","Sample Name":name,"Inj":"2"}
                    for index,heading in enumerate(order):
                        x=70+index*170
                        words.append(word(heading,x,0))
                        words.append(word(values[heading],x+5,20,150 if heading=="Sample Name" else 60 if heading=="Area" else 8))
                    edges=[{"orientation":"v","x0":60+index*170,"top":-4,"bottom":50} for index in range(5)] if ruled else []
                    self.assertEqual(extract_page(words,1,edges),[{
                        "row_number":1,"variable":name,"inj":2,"area":"1234567.4500",
                    }])

    def test_borderless_component_table_uses_injection_alignment_instead_of_date_heading_gap(self):
        words,_=component_table()
        self.assertEqual(extract_page(words,1)[0]["variable"],"BKT_STD_9")
        self.assertEqual(extract_page(words,1)[0]["inj"],1)

    def test_assay_and_dissolution_names_are_preserved_and_percentage_area_is_ignored(self):
        names=["STD-1","STANDARD-2","BKT STD-1","B.STD-2","B.Standard -3",
               "031-A-001-Initial--1","031-A-001-1M-40C/75%RH-PVC/Aclar--1",
               "031-A-001-Initial-5MIN-1"]
        words=header()+[word("%Area",480,0)]
        for index,name in enumerate(names):
            words+=reading(index+1,name=name,y=20+index*20)+[word("98.5",480,20+index*20)]
        rows=extract_page(words,1)
        self.assertEqual([row["variable"] for row in rows],names)
        self.assertTrue(all(row["area"]=="123.4500" for row in rows))

    def test_centered_date_header_does_not_expand_injection_or_append_vial(self):
        words, edges = component_table()
        words += [word("Analysed", 40, 50), word("By:", 75, 50),
                  word("1", 202, 50), word("999", 477, 50)]
        self.assertEqual(extract_page(words, 1, edges), [{
            "row_number": 3, "variable": "BKT_STD_9", "inj": 1, "area": "1317656",
        }])

    def test_column_rules_do_not_hide_invalid_injection_or_ambiguous_area(self):
        for inj in [None, "bad"]:
            words, edges = component_table(inj=inj)
            with self.assertRaisesRegex(ExtractionError, "invalid Inj"):
                extract_page(words, 1, edges)
        words, edges = component_table(extra_area=True)
        with self.assertRaisesRegex(ExtractionError, "ambiguous AREA"):
            extract_page(words, 1, edges)

    def test_outer_page_frame_alone_uses_the_existing_heading_fallback(self):
        edges = [{"orientation": "v", "x0": x, "top": -4, "bottom": 100}
                 for x in [0, 500]]
        self.assertEqual(extract_page(header() + reading(), 1, edges),
                         extract_page(header() + reading(), 1))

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

    @unittest.skipUnless(os.getenv("COMPONENT_REPORT_PATH"), "Set COMPONENT_REPORT_PATH.")
    def test_real_component_report_with_vial_and_date_columns(self):
        rows = extract_report(Path(os.environ["COMPONENT_REPORT_PATH"]).read_bytes())["variables"]
        self.assertEqual(len(rows), 70)
        self.assertEqual(rows[0], {"variable": "BKT_STD_9", "inj": 1, "area": "1317656"})
        self.assertEqual(rows[-1], {"variable": "030_A_016_RT_24hr_3", "inj": 1, "area": "1173950"})
        self.assertEqual([row["inj"] for row in rows if row["variable"] == "Standard_Solution_1"],
                         [1, 2, 3, 4, 5])
        self.assertEqual([row["inj"] for row in rows if row["variable"] == "Standard_Solution_2"], [1, 2])
        self.assertEqual(sum(row["variable"].startswith("BKT_STD_") for row in rows), 9)
        self.assertEqual(sum(row["variable"].startswith(("1350518_RT_", "030_A_016_RT_"))
                             for row in rows), 54)
        self.assertFalse(any(row["variable"].startswith(("Mean", "Std.", "%", "Blank")) for row in rows))

    @unittest.skipUnless(os.getenv("HEADERLESS_REPORT_PATH"), "Set HEADERLESS_REPORT_PATH.")
    def test_real_headerless_report_reconstructs_names_across_page_boundaries(self):
        rows=extract_report(Path(os.environ["HEADERLESS_REPORT_PATH"]).read_bytes())["variables"]
        self.assertEqual(len(rows),49)
        self.assertEqual(rows[0],{"variable":"B.STD-6","inj":1,"area":"22245980"})
        by_area={row["area"]:row for row in rows}
        for area,suffix in [("7525902","0.5HOURS-1"),("18903419","1HOURS-1"),("20118665","4HOURS-2")]:
            self.assertEqual(by_area[area]["variable"],"031-A-001-1M-40C/75%RH-PVC/Aclar-"+suffix)
        samples=[row for row in rows if row["variable"].startswith("031-A-001-")]
        expected={"031-A-001-1M-40C/75%RH-PVC/Aclar-"+time+"HOURS-"+str(unit)
                  for time in ["0.25","0.5","0.75","1","2","4"] for unit in range(1,7)}
        self.assertEqual({row["variable"] for row in samples},expected)
        self.assertEqual(len(samples),36)

    @unittest.skipUnless(os.getenv("CONTINUATION_REPORT_PATH"), "Set CONTINUATION_REPORT_PATH.")
    def test_real_report_with_headings_only_on_the_first_page(self):
        rows=extract_report(Path(os.environ["CONTINUATION_REPORT_PATH"]).read_bytes())["variables"]
        self.assertEqual(len(rows),35)
        self.assertEqual(rows[0],{"variable":"BKT STD-4","inj":1,"area":"1325638"})
        self.assertEqual(rows[-1],{"variable":"184582-1M-40C/75%RH-PVC/ACLAR-30MIN-3","inj":1,"area":"837219"})
        self.assertTrue(any(row["variable"]=="184582-1M-40C/75%RH-PVC/ACLAR-15MIN-2" and row["area"]=="744894" for row in rows))
        self.assertFalse(any(row["variable"].startswith("Blank") for row in rows))


if __name__ == "__main__":
    unittest.main()
