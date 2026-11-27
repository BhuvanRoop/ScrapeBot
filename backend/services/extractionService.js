import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const RUNNER = fileURLToPath(new URL("../../Extraction/runner.py", import.meta.url));
const MAX_OUTPUT_BYTES = 10 * 1024 * 1024;
const MAX_ERROR_BYTES = 128 * 1024;

export class ExtractionError extends Error {
  constructor(message, status = 500) {
    super(message);
    this.name = "ExtractionError";
    this.status = status;
  }
}

function errorDetail(stderr) {
  // PDF-library diagnostics may precede the runner's JSON error.
  for (const line of stderr.trim().split(/\r?\n/).reverse()) {
    try {
      const parsed = JSON.parse(line);
      if (typeof parsed.detail === "string") return parsed.detail;
    } catch {
      // This line is a diagnostic rather than JSON.
    }
  }
  return "The PDF could not be extracted.";
}

function validResult(data) {
  return data && Array.isArray(data.variables) && data.variables.every(row =>
    row && typeof row.variable === "string" &&
    Number.isSafeInteger(row.inj) && row.inj > 0 &&
    typeof row.area === "string"
  );
}

// Executable paths and process limits are server-configured. Validated selection
// data is passed as one JSON argument with shell execution disabled.
export function extractPdf(buffer, {
  signal,
  pythonExecutable = process.env.PYTHON_EXECUTABLE ||
    (process.platform === "win32" ? "python" : "python3"),
  runnerPath = RUNNER,
  timeoutMs = 30_000,
  extractionOptions = {},
} = {}) {
  if (signal?.aborted) {
    return Promise.reject(new ExtractionError("Extraction canceled.", 499));
  }

  return new Promise((resolve, reject) => {
    const args = [runnerPath];
    if (Object.keys(extractionOptions).length) args.push("--options-json", JSON.stringify(extractionOptions));
    const child = spawn(pythonExecutable, args, {
      shell: false,
      windowsHide: true,
      stdio: ["pipe", "pipe", "pipe"],
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
    });
    const output = [];
    const errors = [];
    let outputBytes = 0;
    let errorBytes = 0;
    let settled = false;

    function finish(error, result) {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener("abort", abort);
      if (error) {
        child.kill();
        reject(error);
      } else {
        resolve(result);
      }
    }

    function abort() {
      finish(new ExtractionError("Extraction canceled.", 499));
    }

    const timer = setTimeout(() => {
      finish(new ExtractionError("PDF extraction timed out. Please try again.", 504));
    }, timeoutMs);
    timer.unref();
    signal?.addEventListener("abort", abort, { once: true });
    if (signal?.aborted) abort();

    child.on("error", () => {
      finish(new ExtractionError(
        "Could not start Python. Check PYTHON_EXECUTABLE and the Python installation."
      ));
    });

    child.stdout.on("data", chunk => {
      if (settled) return;
      outputBytes += chunk.length;
      if (outputBytes > MAX_OUTPUT_BYTES) {
        finish(new ExtractionError("The extraction output is too large."));
        return;
      }
      output.push(chunk);
    });

    child.stderr.on("data", chunk => {
      if (settled) return;
      errorBytes += chunk.length;
      if (errorBytes > MAX_ERROR_BYTES) {
        finish(new ExtractionError("The extraction process produced too many errors."));
        return;
      }
      errors.push(chunk);
    });

    child.stdin.on("error", error => {
      // Python may close stdin early when rejecting input. Its exit code and
      // stderr determine the response in that case.
      if (error.code !== "EPIPE") {
        finish(new ExtractionError("Could not send the PDF to Python."));
      }
    });

    child.on("close", code => {
      if (settled) return;
      const stderr = Buffer.concat(errors).toString("utf8");
      if (code === 1) {
        finish(new ExtractionError(errorDetail(stderr), 422));
        return;
      }
      if (code !== 0) {
        console.error("Python extraction failed:", stderr);
        finish(new ExtractionError(
          "extraction failed."
        ));
        return;
      }

      try {
        const result = JSON.parse(Buffer.concat(output).toString("utf8"));
        if (!validResult(result)) throw new Error("Unexpected extraction response.");
        if(result.warnings != null && (!Array.isArray(result.warnings)||result.warnings.some(w=>typeof w!=="string")))throw new Error("Invalid extraction warnings.");
        finish(null, { variables: result.variables, ...(result.warnings?.length?{warnings:result.warnings}:{}) });
      } catch {
        finish(new ExtractionError("Python returned an invalid extraction response."));
      }
    });

    if (!settled) child.stdin.end(buffer);
  });
}
