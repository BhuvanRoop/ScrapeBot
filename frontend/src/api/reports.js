const API_BASE_URL = (import.meta.env?.VITE_API_BASE_URL || "http://localhost:3000").replace(/\/+$/, "");

export async function extractPdf(file) {
  const formData = new FormData();
  // Match the FastAPI UploadFile parameter; let the browser set the multipart boundary.
  formData.append("file", file, file.name);

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/upload`, {
      method: "POST",
      body: formData,
    });
  } catch {
    throw new Error("Cannot reach the extraction server. Check that the backend is running.");
  }

  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof data?.detail === "string"
      ? data.detail
      : Array.isArray(data?.detail)
        ? data.detail.map((item) => item.msg).filter(Boolean).join("; ")
        : null;
    throw new Error(detail || `Extraction failed (HTTP ${response.status}).`);
  }

  if (!Array.isArray(data?.variables) || data.variables.some((row) =>
    !row || typeof row.variable !== "string" ||
    !Number.isInteger(row.inj) || row.inj < 1 ||
    (row.area !== null && typeof row.area !== "string")
  )) {
    throw new Error("The server returned an invalid extraction result.");
  }
  return data;
}

export async function saveReports(reports) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/save`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reports),
    });
  } catch {
    throw new Error("Cannot reach the server. Check that the backend is running.");
  }

  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof data?.detail === "string"
      ? data.detail
      : Array.isArray(data?.detail)
        ? data.detail.map((item) => {
            const location = item.loc?.filter((part) => part !== "body").join(".");
            return location ? `${location}: ${item.msg}` : item.msg;
          }).filter(Boolean).join("; ")
        : null;
    throw new Error(detail || `Report submission failed (HTTP ${response.status}).`);
  }
  if (data?.report_count !== reports.length || !Array.isArray(data?.reports)) {
    throw new Error("The server returned an invalid report submission result.");
  }
  return data;
}
