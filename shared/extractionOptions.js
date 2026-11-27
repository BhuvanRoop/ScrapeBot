export const REPORT_TYPES = ["dissolution", "assay"];

export function normalizeExtractionOptions(input = {}, {required = false} = {}) {
  const fail = message => { throw Object.assign(new Error(message), {status:400}); };
  const supplied = input.reportType != null || input.batchNumbers != null || input.components != null;
  if (!supplied && !required) return {};
  if (!REPORT_TYPES.includes(input.reportType)) fail("Choose dissolution or assay as the report type.");
  function list(value, label) {
    if (!Array.isArray(value) || value.some(v => typeof v !== "string" || v.length > 200))
      fail(label + " must be a list of text values of up to 200 characters each.");
    const seen = new Set();
    return value.map(v => v.trim()).filter(v => {
      if (!v) return false;
      const key = v.normalize("NFC").toLowerCase().replace(/\s+/g," ");
      if (seen.has(key)) return false;
      seen.add(key); return true;
    });
  }
  const batchNumbers = list(input.batchNumbers, "Batch numbers");
  const components = input.reportType === "assay" ? list(input.components, "Components") : [];
  if (!batchNumbers.length) fail("Enter at least one test batch number.");
  if (input.reportType === "assay" && !components.length) fail("Enter at least one assay component.");
  return {reportType:input.reportType, batchNumbers, components};
}
