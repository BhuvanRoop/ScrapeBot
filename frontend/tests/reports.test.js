import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { extractPdf, saveReports } from "../src/api/reports.js";

const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; });

test("sends the PDF as multipart file and preserves duplicates and null areas", async () => {
  const file = new File(["%PDF-test"], "report.pdf", { type: "application/pdf" });
  const expected = { variables: [
    { variable: "Standard", inj: 1, area: "123.4500" },
    { variable: "Standard", inj: 2, area: null },
  ] };
  globalThis.fetch = async (url, options) => {
    assert.equal(url, "http://localhost:3000/upload");
    assert.equal(options.method, "POST");
    assert.equal(options.headers, undefined);
    assert.ok(options.body instanceof FormData);
    assert.deepEqual([...options.body.keys()], ["file"]);
    const uploaded = options.body.get("file");
    assert.equal(uploaded.name, file.name);
    assert.equal(await uploaded.text(), await file.text());
    return new Response(JSON.stringify(expected), { status: 200 });
  };
  assert.deepEqual(await extractPdf(file), expected);
});

test("surfaces backend extraction errors", async () => {
  globalThis.fetch = async () => new Response(JSON.stringify({ detail: "No Area column found." }), { status: 422 });
  await assert.rejects(extractPdf(new File(["bad"], "report.pdf")), /No Area column found/);
});

test("handles server errors without JSON", async () => {
  globalThis.fetch = async () => new Response("Internal Server Error", { status: 500 });
  await assert.rejects(extractPdf(new File(["bad"], "report.pdf")), /HTTP 500/);
});

test("handles unavailable backend", async () => {
  globalThis.fetch = async () => { throw new TypeError("Failed to fetch"); };
  await assert.rejects(extractPdf(new File(["bad"], "report.pdf")), /backend is running/);
});

test("rejects an unexpected response structure", async () => {
  globalThis.fetch = async () => new Response(JSON.stringify({ "result ": { variables: [] } }), { status: 200 });
  await assert.rejects(extractPdf(new File(["bad"], "report.pdf")), /invalid extraction result/);
});

test("surfaces FastAPI validation messages", async () => {
  globalThis.fetch = async () => new Response(JSON.stringify({ detail: [{ msg: "Field required" }] }), { status: 422 });
  await assert.rejects(extractPdf(new File(["bad"], "report.pdf")), /Field required/);
});

test("submits edited reports as a JSON array with precision and nulls preserved", async () => {
  const reports = [
    { filename: "one.pdf", variables: [
      { variable: "Standard", inj: 1, area: "123456789012345.4500" },
      { variable: "Standard", inj: 2, area: null },
    ] },
    { filename: "two.pdf", variables: [{ variable: "Standard", inj: 1, area: "0" }] },
  ];
  const expected = { message: "Reports received.", report_count: 2, reports };
  globalThis.fetch = async (url, options) => {
    assert.equal(url, "http://localhost:3000/save");
    assert.equal(options.method, "POST");
    assert.equal(options.headers["Content-Type"], "application/json");
    assert.equal(typeof options.body, "string");
    assert.deepEqual(JSON.parse(options.body), reports);
    return new Response(JSON.stringify(expected), { status: 200 });
  };
  assert.deepEqual(await saveReports(reports), expected);
});

test("submission surfaces the validation field and message", async () => {
  globalThis.fetch = async () => new Response(JSON.stringify({
    detail: [{ loc: ["body", 0, "variables"], msg: "Field required" }],
  }), { status: 422 });
  await assert.rejects(saveReports([]), /0.variables: Field required/);
});

test("submission handles network and non-JSON server failures", async () => {
  globalThis.fetch = async () => { throw new TypeError("Failed to fetch"); };
  await assert.rejects(saveReports([]), /backend is running/);
  globalThis.fetch = async () => new Response("Internal Server Error", { status: 500 });
  await assert.rejects(saveReports([]), /HTTP 500/);
});

test("submission rejects an unexpected success response", async () => {
  globalThis.fetch = async () => new Response("null", { status: 200 });
  await assert.rejects(saveReports([]), /invalid report submission result/);
});
