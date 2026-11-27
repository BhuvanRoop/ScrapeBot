import Variables from "../models/variables.js";
import Report from "../models/report.js";
import { mapSavedVariables } from "../services/reportPrefill.js";
import { calculateReportResults } from "../../shared/dissolution.js";
import {toIsoDate} from "../../shared/dates.js";
import {saveAssay} from "./assayReportController.js";
import {normalizeExtractionOptions} from "../../shared/extractionOptions.js";

const validId = value => typeof value === "string" && /^[a-f\d]{24}$/i.test(value);

function handleError(res, error, message) {
  if (error.name === "ValidationError" || error.name === "CastError") {
    return res.status(422).json({
      message: "Check the report fields.",
      errors: error.errors
        ? Object.entries(error.errors).map(([path, value]) => ({ path, message: value.message }))
        : [{ path: error.path, message: error.message }],
    });
  }
  if (error.code === 11000) {
    if(error.keyPattern?.readingKeys)return res.status(409).json({message:"A selected test reading is already assigned to another saved report."});
    return res.status(409).json({ message: "Extracted variables for this filename already exist." });
  }
  if (error.status) return res.status(error.status).json({ message: error.message });
  console.error(message, error);
  return res.status(500).json({ message });
}

// Preserve the upload page's existing POST /reports/save contract.
export async function saveExtractedVariables(req, res) {
  try {
    const reports = req.body?.reports;
    if (!Array.isArray(reports) || reports.length !== 1 ||
      typeof reports[0]?.filename !== "string" ||
      !Array.isArray(reports[0]?.variables) || !reports[0].variables.length) {
      return res.status(400).json({ message: "Supply one filename and a nonempty variables array." });
    }
    const { filename, variables } = reports[0];
    const options = normalizeExtractionOptions(reports[0]);
    if(options.reportType==="assay" && variables.some(row=>typeof row.component!=="string"||!row.component.trim()))
      return res.status(422).json({message:"Each assay reading needs its extracted component."});
    const extractionWarnings = Array.isArray(reports[0].warnings) ? reports[0].warnings.filter(w=>typeof w==="string") : [];
    const saved = await Variables.create({ filename, variables, ...options, ...(extractionWarnings.length?{extractionWarnings}:{}) });
    return res.status(201).json({
      message: "Extracted variables saved.", id: saved._id,
    });
  } catch (error) {
    return handleError(res, error, "Unable to save extracted variables.");
  }
}

export async function getPrefillData(req, res) {
  try {
    if (!validId(req.params.id)) {
      return res.status(400).json({ message: "Invalid Variables document ID." });
    }
    const saved = await Variables.findById(req.params.id).lean();
    if (!saved) return res.status(404).json({ message: "Extracted variables not found." });
    if (!Array.isArray(saved.variables) || !saved.variables.length) {
      return res.status(422).json({ message: "This document has no extracted variables." });
    }
    return res.status(200).json(mapSavedVariables(saved, req.query.sampleOrder));
  } catch (error) {
    return handleError(res, error, "Unable to get report data.");
  }
}

export async function deleteReport(req, res) {
  try {
    const sourceVariablesId = req.query.sourceVariablesId;
    if (!validId(req.params.id) || !validId(sourceVariablesId)) {
      return res.status(400).json({ message: "Supply valid report and source extraction IDs." });
    }
    const deleted = await Report.findOneAndDelete({ _id: req.params.id, sourceVariablesId });
    if (!deleted) return res.status(404).json({ message: "Report not found in this extraction." });
    return res.status(200).json({ message: "Calculation report deleted.", id: deleted._id });
  } catch (error) {
    return handleError(res, error, "Unable to delete calculation report.");
  }
}

// Save exactly one batch's calculation sheet per request.
export async function createReport(req, res) {
  try {
    const data = req.body?.report;
    if (!data || typeof data !== "object" || Array.isArray(data) || !validId(data.sourceVariablesId)) {
      return res.status(400).json({ message: "Supply a report with a valid sourceVariablesId." });
    }
    const source = await Variables.findById(data.sourceVariablesId).lean();
    if (!source) return res.status(404).json({ message: "Source extracted variables not found." });
    const mapped = mapSavedVariables(source);
    if(mapped.reportType==="assay")return await saveAssay(data,mapped,res);
    const sourceBatchNo = typeof (data.sourceBatchNo ?? data.batchNo) === "string"
      ? (data.sourceBatchNo ?? data.batchNo).trim() : "";
    const candidates = mapped.reports.filter(report => report.batchNo === sourceBatchNo);
    const original = data.sourceReportKey
      ? candidates.find(report => report.sourceReportKey === data.sourceReportKey)
      : candidates.length === 1 ? candidates[0] : null;
    if (!original) {
      return res.status(422).json({ message: "Select a valid original batch, stability condition and pack from the source extraction." });
    }
    if (!data.standard2 || typeof data.standard2 !== "object" || Array.isArray(data.standard2)) {
      return res.status(422).json({message:"Complete the Standard 2 readings, weights and dilution details.",
        errors:[{path:"standard2",message:"Standard 2 is required for new calculation reports."}]});
    }

    // Allow only schema fields; never accept client IDs or timestamps.
    const allowed = [
      "sourceVariablesId", "sampleNumber", "batchNo", "sourceBatchNo", "sourceReportKey", "condition", "pack",
      "organisationName", "organisationLocation", "product", "experimentNo",
      "analysisDate", "wrsNo", "useBefore", "weightsAndDilutions", "standard", "standard2", "similarityFactor",
      "bracketingStandards", "timePoints", "analysedBy", "analysedDate",
      "checkedBy", "checkedDate", "sheetNo", "sopNo",
    ];
    const payload = Object.fromEntries(allowed
      .filter(key => Object.hasOwn(data, key)).map(key => [key, data[key]]));
    // Reviewed metadata is authoritative, including an explicitly cleared pack.
    payload.pack = data.pack ?? "";
    for (const key of ["analysisDate","useBefore","analysedDate","checkedDate"]) {
      if (payload[key] == null || payload[key] === "") {delete payload[key];continue;}
      const iso = toIsoDate(payload[key]);
      if (!iso) return res.status(422).json({message:"Check the report dates.",
        errors:[{path:key,message:"Enter a valid date in DD-MM-YYYY format."}]});
      payload[key] = iso;
    }
    payload.sourceBatchNo = sourceBatchNo;
    payload.sourceReportKey = original.sourceReportKey;
    const report = new Report(calculateReportResults(payload));
    await report.save();
    return res.status(201).json({
      message: "Calculation report saved.", id: report._id, batchNo: report.batchNo,
    });
  } catch (error) {
    return handleError(res, error, "Unable to save calculation report.");
  }
}
