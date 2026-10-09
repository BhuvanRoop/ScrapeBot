import unittest

import httpx

import app as app_module


class SaveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_module.app),
            base_url="http://test",
            headers={"Origin": "http://localhost:5173"},
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_receives_edited_reports_from_json_body(self):
        reports = [
            {"filename": "one.pdf", "variables": [
                {"variable": "Standard", "inj": 1, "area": "123456789012345.4500"},
                {"variable": "Standard", "inj": 2, "area": None},
            ]},
            {"filename": "two.pdf", "variables": [
                {"variable": "Standard", "inj": 1, "area": "0"},
            ]},
        ]
        response = await self.client.post("/save", json=reports)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {
            "message": "Reports received.", "report_count": 2, "reports": reports,
        })
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")

    async def test_rejects_invalid_report_shapes(self):
        invalid_payloads = [
            [],
            {"reports": []},
            [{"filename": "one.pdf", "variables": {"variable": "Standard"}}],
            [{"filename": "one.pdf", "variables": []}],
            [{"variables": [{"variable": "Standard", "inj": 1, "area": None}]}],
            [{"filename": "one.pdf", "variables": [{"variable": "Standard", "inj": "invalid", "area": None}]}],
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                response = await self.client.post("/save", json=payload)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["detail"][0]["loc"][0], "body")
                self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")

    async def test_rejects_unserialized_frontend_body(self):
        response = await self.client.post("/save", content="[object Object]")
        self.assertEqual(response.status_code, 422)

    async def test_save_json_preflight(self):
        response = await self.client.options("/save", headers={
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5173")


if __name__ == "__main__":
    unittest.main()
