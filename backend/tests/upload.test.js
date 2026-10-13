import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import express from "express";
import jwt from "jsonwebtoken";
import { ExtractionError, extractPdf } from "../services/extractionService.js";

process.env.NODE_ENV = "test";
process.env.ACCESS_TOKEN_SECRET = "upload-integration-test-secret";
process.env.UPSTASH_REDIS_REST_URL = "https://example.upstash.io";
process.env.UPSTASH_REDIS_REST_TOKEN = "upload-test-token";

let server;
let baseURL;
let authorization;

before(async () => {
  const { default: uploadRoutes } = await import("../routes/uploadRoutes.js");
  const app = express();
  app.use("/uploads", uploadRoutes);
  server = await new Promise((resolve, reject) => {
    const listener = app.listen(0, "127.0.0.1", () => resolve(listener));
    listener.on("error", reject);
  });
  baseURL = "http://127.0.0.1:" + server.address().port;
  authorization = "Bearer " + jwt.sign(
    { code: "test-user", name: "Test User" },
    process.env.ACCESS_TOKEN_SECRET,
    { expiresIn: "5m" }
  );
});

after(async () => {
  if (server) {
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

async function upload(files, authenticated = true) {
  const form = new FormData();
  for (const file of files) {
    form.append(
      file.field || "quotations",
      new Blob([file.data], { type: file.type || "application/pdf" }),
      file.name || "report.pdf"
    );
  }
  const response = await fetch(baseURL + "/uploads", {
    method: "POST",
    headers: authenticated ? { Authorization: authorization } : {},
    body: form,
  });
  return { status: response.status, data: await response.json() };
}

test("upload authentication is preserved", async () => {
  assert.equal((await upload([], false)).status, 401);
});

test("missing files return JSON with status 400", async () => {
  const response = await upload([]);
  assert.equal(response.status, 400);
  assert.match(response.data.detail, /at least one PDF/);
});

test("incorrect multipart field returns status 400", async () => {
  assert.equal((await upload([{ data: "%PDF-test", field: "variables" }])).status, 400);
});

test("non-PDF extension and content type are rejected", async () => {
  for (const file of [
    { name: "report.txt", data: "%PDF-test" },
    { name: "report.pdf", type: "image/png", data: "%PDF-test" },
  ]) {
    assert.equal((await upload([file])).status, 415);
  }
});

test("empty uploads are rejected", async () => {
  assert.equal((await upload([{ data: "" }])).status, 400);
});

test("a .pdf filename does not bypass PDF signature validation", async () => {
  assert.equal((await upload([{ data: "not a pdf" }])).status, 415);
});

test("a corrupt PDF returns the Python error with status 422", async () => {
  const response = await upload([{ data: "%PDF-corrupt" }]);
  assert.equal(response.status, 422);
  assert.match(response.data.detail, /could not be read/);
});

test("the 5 MB limit is enforced by the multipart parser", async () => {
  const response = await upload([{ data: Buffer.alloc(5 * 1024 * 1024 + 1) }]);
  assert.equal(response.status, 413);
  assert.match(response.data.detail, /5 MB/);
});

test("more than five PDFs are rejected", async () => {
  const response = await upload(
    Array.from({ length: 6 }, () => ({ data: "%PDF-test" }))
  );
  assert.equal(response.status, 400);
});

const referencePath = process.env.SAMPLE_REPORT_PATH;

test("real PDF returns the previous variables response", {
  skip: !referencePath && "Set SAMPLE_REPORT_PATH to the reference PDF.",
}, async () => {
  const response = await upload([{ data: await readFile(referencePath) }]);
  assert.equal(response.status, 200, JSON.stringify(response.data));
  assert.deepEqual(Object.keys(response.data), ["variables"]);
  assert.equal(response.data.variables.length, 57);
  assert.deepEqual(response.data.variables[0], {
    variable: "B.Standard-1", inj: 1, area: "440665",
  });
  assert.equal(
    response.data.variables.filter(row => row.variable === "Standard solution-1").length,
    5
  );
});

test("multiple PDFs retain separate filenames and variables", {
  skip: !referencePath && "Set SAMPLE_REPORT_PATH to the reference PDF.",
}, async () => {
  const data = await readFile(referencePath);
  const response = await upload([
    { name: "first.pdf", data }, { name: "second.pdf", data },
  ]);
  assert.equal(response.status, 200, JSON.stringify(response.data));
  assert.deepEqual(response.data.reports.map(report => report.filename), [
    "first.pdf", "second.pdf",
  ]);
  assert.equal(response.data.reports[0].variables.length, 57);
  assert.deepEqual(response.data.reports[0].variables, response.data.reports[1].variables);
});

const childOptions = {
  pythonExecutable: process.execPath,
  runnerPath: fileURLToPath(new URL("./fixtures/extractionChild.js", import.meta.url)),
};

test("subprocess JSON keeps strings and Unicode intact", async () => {
  const result = await extractPdf(Buffer.from("valid"), childOptions);
  assert.deepEqual(result, {
    variables: [{ variable: "Standard é", inj: 1, area: "123.4500" }],
  });
});

test("invalid JSON or record shapes are treated as server failures", async () => {
  for (const mode of ["invalid-json", "invalid-shape"]) {
    await assert.rejects(extractPdf(Buffer.from(mode), childOptions), error =>
      error instanceof ExtractionError && error.status === 500
    );
  }
});

test("Python errors remain readable after diagnostic stderr lines", async () => {
  await assert.rejects(
    extractPdf(Buffer.from("diagnostic-error"), childOptions),
    error => error.status === 422 && error.message === "Unsupported table layout."
  );
});

test("a stalled subprocess is terminated and returns a timeout", async () => {
  await assert.rejects(
    extractPdf(Buffer.from("timeout"), { ...childOptions, timeoutMs: 200 }),
    error => error.status === 504
  );
});

test("oversized subprocess output is rejected", async () => {
  await assert.rejects(
    extractPdf(Buffer.from("large-output"), childOptions),
    error => error.status === 500 && /too large/.test(error.message)
  );
});

test("missing Python executable produces a handled failure", async () => {
  await assert.rejects(
    extractPdf(Buffer.from("valid"), {
      ...childOptions, pythonExecutable: "nonexistent-python-upload-test",
    }),
    error => error.status === 500 && /Could not start Python/.test(error.message)
  );
});

test("disconnect cancellation terminates the subprocess", async () => {
  const abort = new AbortController();
  const promise = extractPdf(Buffer.from("timeout"), {
    ...childOptions, signal: abort.signal,
  });
  abort.abort();
  await assert.rejects(promise, error => error.status === 499);
});
