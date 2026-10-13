import { ExtractionError, extractPdf } from "../services/extractionService.js";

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
    return res.status(400).json({ detail: "Upload at least one PDF in the quotations field." });
  }

  const abortController = new AbortController();
  const cancel = () => {
    if (!res.writableEnded) abortController.abort();
  };
  res.once("close", cancel);
  let currentFile;

  try {
    // Validate the entire batch before starting extraction.
    for (const file of files) {
      currentFile = file;
      validateFile(file);
    }

    const reports = [];
    // Run one Python child at a time per request.
    for (const file of files) {
      currentFile = file;
      const { variables } = await extractPdf(file.buffer, {
        signal: abortController.signal,
      });
      reports.push({ filename: file.originalname, variables });
    }

    if (res.destroyed) return;
    // Preserve the previous single-PDF response shape.
    return res.status(200).json(
      reports.length === 1
        ? { variables: reports[0].variables }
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
