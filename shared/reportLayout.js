import { formatCorrectedValue } from "./dissolution.js";
export { formatCorrectedValue };
export const UNITS = [1, 2, 3, 4, 5, 6];
export const WEIGHT_ROWS = [
  [["P", "P"], ["Ws", "Ws mg"], ["V2", "V2 mL"], ["Tv", "Tv mL"], ["V5", "V5 mL"]],
  [["averageArea", "S.A."], ["V1", "V1 mL"], ["V3", "V3 mL"], ["L", "L mg"], ["V4", "V4 mL"]],
];
export const SIGNATURE_FIELDS = [
  ["analysedBy", "Analysed by", "text"], ["checkedBy", "Checked by", "text"],
  ["analysedDate", "Analysed date", "date"], ["checkedDate", "Checked date", "date"],
  ["sheetNo", "Sheet No.", "text"], ["sopNo", "SOP No.", "text"],
];
export const RESULT_KEYS = ["average", "minimum", "maximum", "rsdPercent"];
export const RESULT_LABELS = ["AVG", "MIN", "MAX", "%RSD"];
export function valueText(value) {
  if (value == null) return "";
  if (typeof value === "object" && "$numberDecimal" in value) return value.$numberDecimal;
  return String(value);
}
export function dateText(value) { return valueText(value).slice(0, 10); }
export function timeText(point) {
  return (point.timeValue ?? point.timeHours) + " " + (point.timeUnit === "minutes" ? "Minutes" : "Hours");
}
export function weightValue(report, key) {
  return key === "averageArea" ? report.standard?.averageArea : report.weightsAndDilutions?.[key];
}
export function unitTable(report, field, title, corrected = false, raw = false) {
  return {
    title,
    head: ["TIME", ...UNITS.map(unit => "UNIT-" + unit), ...(corrected ? RESULT_LABELS : [])],
    body: (report.timePoints ?? []).map(point => [
      timeText(point),
      ...UNITS.map(unit => (corrected && !raw ? formatCorrectedValue : valueText)(
        corrected ? point.correctedResults?.units?.["unit" + unit] : point[field]?.["unit" + unit]
      )),
      ...(corrected ? RESULT_KEYS.map(key => (key !== "rsdPercent" && !raw ? formatCorrectedValue : valueText)(point.correctedResults?.[key])) : []),
    ]),
  };
}
