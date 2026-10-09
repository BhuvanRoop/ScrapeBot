import os
import threading
from pathlib import Path
import unittest
from unittest.mock import patch

import httpx
import pdfplumber

import app as app_module
from report_extractor import ExtractionError, extract_page, normalize_area

REPORT = Path(os.environ.get('SAMPLE_REPORT_PATH', str(Path.home() / 'Downloads' / '030-A-003.pdf')))
EXPECTED_AREAS = [None, None,
    '440665', '439703', '439710', '439494', '440328', '440385', '440045',
    '439416', '439351', '439446', '439162', '440716', '479284', '479250', '443689',
    '165875', '162347', '164005', '175936', '154966', '149544', '223554',
    '227011', '223363', '246597', '224233', '216702', '288362', '290535', '284884',
    '313716', '293224', '286276', '331172', '333410', '327411', '361308', '340641',
    '333008', '376262', '377403', '372280', '409768', '386880', '382583', '383494',
    '384226', '380255', '419443', '393970', '390405', '389202', '390059', '396940',
    '422356', '397949', '393760']


class UploadTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_module.app),
            base_url='http://test',
            headers={'Origin': 'http://localhost:5173'},
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    @unittest.skipUnless(REPORT.exists(), 'Set SAMPLE_REPORT_PATH to the reference report.')
    async def test_all_three_columns_from_reference_pdf(self):
        response = await self.client.post('/upload', files={'file': ('report.pdf', REPORT.read_bytes(), 'application/pdf')})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers['access-control-allow-origin'], 'http://localhost:5173')
        rows = response.json()['variables']
        self.assertEqual(len(rows), 59)
        self.assertEqual([row['area'] for row in rows], EXPECTED_AREAS)
        self.assertEqual([row['inj'] for row in rows], [1, 2] + [1] * 7 + [4, 2, 3, 1, 5, 1, 2] + [1] * 43)
        self.assertTrue(all(set(row) == {'variable', 'inj', 'area'} for row in rows))
        self.assertEqual(rows[20], {'variable': '030-A-003_Initial_2hr_1 (15mg)', 'inj': 1, 'area': '175936'})
        self.assertEqual(rows[51], {'variable': '030-C-003_Initial_14hr_2 (15mng)', 'inj': 1, 'area': '393970'})
        self.assertEqual(rows[-1], {'variable': '030-C-003_Initial_16hr_3 (15mng)', 'inj': 1, 'area': '393760'})
        self.assertEqual([row['area'] for row in rows if row['variable'] == '030-C-003_Initial_6hr_3 (15mg)'], ['313716', '293224', '286276'])
        self.assertEqual(sum(row['variable'] == 'Standard solution-1' for row in rows), 5)

    async def test_invalid_uploads(self):
        cases = [
            ('report.pdf', b'', 'application/pdf', 400),
            ('report.txt', b'%PDF-test', 'text/plain', 415),
            ('report.pdf', b'not a pdf', 'application/pdf', 415),
            ('report.pdf', b'%PDF-corrupt', 'application/pdf', 422),
            ('report.pdf', b'%PDF-test', 'image/png', 415),
        ]
        for name, data, mime, expected in cases:
            with self.subTest(name=name, data=data, mime=mime):
                response = await self.client.post('/upload', files={'file': (name, data, mime)})
                self.assertEqual(response.status_code, expected, response.text)
                self.assertEqual(response.headers['access-control-allow-origin'], 'http://localhost:5173')
                self.assertIsInstance(response.json()['detail'], str)

    async def test_size_limit(self):
        with patch.object(app_module, 'MAX_UPLOAD_BYTES', 10):
            response = await self.client.post('/upload', files={'file': ('report.pdf', b'%PDF-' + b'x' * 10, 'application/pdf')})
        self.assertEqual(response.status_code, 413)

    async def test_missing_file(self):
        self.assertEqual((await self.client.post('/upload')).status_code, 422)

    async def test_original_routes(self):
        self.assertEqual((await self.client.get('/')).status_code, 200)
        self.assertEqual((await self.client.get('/report?report_id=0')).json(), {'Summary Report ': app_module.summary_reports[0]})

    async def test_cors_preflight(self):
        for origin in ('http://localhost:5173', 'http://127.0.0.1:5173'):
            response = await self.client.options('/upload', headers={
                'Origin': origin,
                'Access-Control-Request-Method': 'POST',
                'Access-Control-Request-Headers': 'content-type',
            })
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers['access-control-allow-origin'], origin)

    async def test_extraction_runs_outside_event_loop(self):
        event_loop_thread = threading.get_ident()
        parser_threads = []
        expected = {'variables': [{'variable': 'Standard', 'inj': 1, 'area': '123.4500'}]}

        def parser(data):
            parser_threads.append(threading.get_ident())
            return expected

        with patch.object(app_module, 'extract_report', side_effect=parser):
            response = await self.client.post('/upload', files={'file': ('report.pdf', b'%PDF-test', 'application/pdf')})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        self.assertEqual(len(parser_threads), 1)
        self.assertNotEqual(parser_threads[0], event_loop_thread)

    async def test_cors_headers_on_unhandled_server_errors(self):
        transport = httpx.ASGITransport(app=app_module.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            with patch.object(app_module, 'extract_report', side_effect=RuntimeError('Test parser failure')):
                response = await client.post('/upload',
                    headers={'Origin': 'http://localhost:5173'},
                    files={'file': ('report.pdf', b'%PDF-test', 'application/pdf')})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.headers['access-control-allow-origin'], 'http://localhost:5173')

    async def test_cors_headers_on_response_validation_errors(self):
        transport = httpx.ASGITransport(app=app_module.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            with patch.object(app_module, 'extract_report', return_value={'variables': {'variables': []}}):
                response = await client.post('/upload',
                    headers={'Origin': 'http://localhost:5173'},
                    files={'file': ('report.pdf', b'%PDF-test', 'application/pdf')})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.headers['access-control-allow-origin'], 'http://localhost:5173')


class ParserTests(unittest.TestCase):
    def test_exact_decimals_and_null(self):
        self.assertEqual(normalize_area('123,456.2500'), '123456.2500')
        self.assertEqual(normalize_area('4.40665E5'), '4.40665E5')
        self.assertEqual(normalize_area('0'), '0')
        self.assertIsNone(normalize_area(''))
        for text in ['NaN', '12,34', 'O123', '-1']:
            with self.subTest(text=text), self.assertRaises(ExtractionError):
                normalize_area(text)

    def test_empty_page_requires_ocr(self):
        with self.assertRaisesRegex(ExtractionError, 'OCR'):
            extract_page([], 1)

    @unittest.skipUnless(REPORT.exists(), 'Set SAMPLE_REPORT_PATH to the reference report.')
    def test_missing_injection_is_not_silently_accepted(self):
        with pdfplumber.open(REPORT) as document:
            words = document.pages[0].extract_words(x_tolerance=1, y_tolerance=2)
        words = [w for w in words if not (232 < w['x0'] < 239 and 347 < w['top'] < 350)]
        with self.assertRaisesRegex(ExtractionError, 'Inj'):
            extract_page(words, 1)


if __name__ == '__main__':
    unittest.main()
