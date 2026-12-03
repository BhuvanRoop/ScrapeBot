import { toIsoDate } from "../../shared/dates.js";
import {REPORT_TYPES} from "../../shared/extractionOptions.js";

function filterText(value, name) {
  if (value === undefined || value === "") return "";
  if (typeof value !== "string" || value.length > 200) {
    throw Object.assign(new Error(name + " must be a string of at most 200 characters."), { status: 400 });
  }
  return value.trim();
}
export function readFilters(query = {}) {
  const filters=Object.fromEntries(["product", "batchNo", "analysisDate", "reportType"].map(key => [key, filterText(query[key], key)]));
  if(filters.reportType&&!REPORT_TYPES.includes(filters.reportType))throw Object.assign(new Error("Report type must be dissolution or assay."),{status:400});
  return filters;
}
export function dateRange(day) {
  if (!/^(?:\d{4}-\d{2}-\d{2}|\d{2}[/-]\d{2}[/-]\d{4})$/.test(day)) return null;
  day = toIsoDate(day);
  if (!day) return null;
  const start = new Date(day + "T00:00:00.000Z");
  if (!Number.isFinite(start.getTime()) || start.toISOString().slice(0, 10) !== day) return null;
  return { $gte: start, $lt: new Date(start.getTime() + 86400000) };
}
export function buildReportFilter(query = {}) {
  const filters = readFilters(query);
  const result = {};
  if(filters.reportType==="assay")result.reportType="assay";
  if(filters.reportType==="dissolution")result.reportType={$in:["dissolution",null]}; // null includes legacy documents without a type.
  const escape = text => text.replace(/[.*+?^\x24{}()|[\]\\]/g, "\\$&");
  for (const key of ["product", "batchNo"]) {
    if (filters[key]) result[key] = { $regex: escape(filters[key]), $options: "i" };
  }
  if (filters.analysisDate) {
    const range = dateRange(filters.analysisDate);
    if (!range) throw Object.assign(new Error("Use a valid analysis date in DD/MM/YYYY format."), {status:400});
    result.analysisDate = range;
  }
  return result;
}
export function serializeReport(value) {
  if (value == null) return value;
  if (value._bsontype === "Decimal128" || value._bsontype === "ObjectId") return value.toString();
  if (value instanceof Date) return value.toISOString();
  if (Array.isArray(value)) return value.map(serializeReport);
  if (typeof value === "object") return Object.fromEntries(
    Object.entries(value).map(([key, item]) => [key, serializeReport(item)])
  );
  return value;
}
