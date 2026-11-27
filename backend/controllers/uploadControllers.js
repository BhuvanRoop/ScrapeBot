import { ExtractionError, extractPdf } from "../services/extractionService.js";
import {normalizeExtractionOptions} from "../../shared/extractionOptions.js";

function uploadOptions(body = {}) {
  const parse = key => {
    if (body[key] == null) return undefined;
    if (typeof body[key] !== "string") throw new ExtractionError(key + " must be a JSON array.", 400);
    try {return JSON.parse(body[key]);}
    catch {throw new ExtractionError(key + " must be a JSON array.", 400);}
  };
  try {return normalizeExtractionOptions({reportType:body.reportType,batchNumbers:parse("batchNumbers"),components:parse("components")});}
  catch(error) {throw new ExtractionError(error.message,400);}
}

const MAX_FILE_BYTES = 5 * 1024 * 1024;
const PDF_SIGNATURE = Buffer.from("%PDF-");

function validateFile(file) {
  if (!file.originalname?.toLowerCase().endsWith(".pdf")) {
    throw new ExtractionError("Upload a file with a .pdf extension.", 415);
  }
  if (file.mimetype && !["application/pdf", "application/octet-stream"].includes(
    file.mimetype.toLowerCase()
  )) {
    throw new ExtractionError("The uploaded file must have a PDF content type.", 415);
  }
  if (!Buffer.isBuffer(file.buffer) || !file.buffer.length) {
    throw new ExtractionError("The uploaded file is empty.", 400);
  }
  if (file.buffer.length > MAX_FILE_BYTES) {
    throw new ExtractionError("The PDF must be 5 MB or smaller.", 413);
  }
  if (!file.buffer.subarray(0, PDF_SIGNATURE.length).equals(PDF_SIGNATURE)) {
    throw new ExtractionError("The uploaded content is not a PDF.", 415);
  }
}

export async function uploadFiles(req, res) {
  const files = req.files;
  if (!Array.isArray(files) || !files.length) {
    return res.status(400).json({ detail: "Upload at least one PDF in the variables field." });
  }

  const abortController = new AbortController();
  const cancel = () => {
    if (!res.writableEnded) abortController.abort();
  };
  res.once("close", cancel);
  let currentFile;

  try {
    const options = uploadOptions(req.body);
    // Validate the entire batch before starting extraction.
    for (const file of files) {
      currentFile = file;
      validateFile(file);
    }

    const reports = [];
    // Run one Python child at a time per request.
    for (const file of files) {
      currentFile = file;
      const result = await extractPdf(file.buffer, {
        signal: abortController.signal,
        extractionOptions: options,
      });
      reports.push({ filename: file.originalname, ...result, ...options });
    }

    if (res.destroyed) return;
    // Preserve the previous single-PDF response shape.
    return res.status(200).json(
      reports.length === 1
        ? Object.fromEntries(Object.entries(reports[0]).filter(([key])=>key!=="filename"))
        : { reports }
    );
  } catch (error) {
    if (res.destroyed || res.writableEnded) return;
    if (error instanceof ExtractionError) {
      return res.status(error.status).json({
        detail: error.message,
        filename: currentFile?.originalname,
      });
    }
    console.error("Upload extraction failed:", error);
    return res.status(500).json({ detail: "The PDF could not be extracted." });
  } finally {
    res.off("close", cancel);
  }
}
