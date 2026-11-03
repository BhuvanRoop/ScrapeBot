import { formatCorrectedValue } from "./dissolution.js";
export { formatCorrectedValue };
export { dateText } from "./dates.js";
export const UNITS = [1, 2, 3, 4, 5, 6];
export const WEIGHT_ROWS = [
  [["P", "P"], ["Ws", "Ws mg"], ["V2", "V2 mL"], ["Tv", "Tv mL"], ["V5", "V5 mL"]],
  [["averageArea", "S.A."], ["V1", "V1 mL"], ["V3", "V3 mL"], ["L", "L mg"], ["V4", "V4 mL"]],
];
export const STANDARD2_WEIGHT_ROWS = [
  [["P", "P"], ["Ws", "Ws mg"], ["V2", "V2 mL"]],
  [["averageArea", "S.A."], ["V1", "V1 mL"], ["V3", "V3 mL"]],
];
export const SIMILARITY_FORMULA = "Similarity factor = (Average AREA of STD-2 / Average AREA of STD-1) x (STD-1 weight in mg / STD-2 weight in mg)";
export const SIGNATURE_FIELDS = [
  ["analysedBy", "Analysed by", "text"], ["checkedBy", "Checked by", "text"],
  ["analysedDate", "Analysed date", "date"], ["checkedDate", "Checked date", "date"],
  ["sheetNo", "Sheet No.", "text"], ["sopNo", "SOP No.", "text"],
];
export const RESULT_KEYS = ["average", "minimum", "maximum", "rsdPercent"];
export const RESULT_LABELS = ["AVG", "MIN", "MAX", "%RSD"];
export const BKT_RSD_NUMERATOR = "STDEV(S1, S2, S3, S4, S5, Bn)";
export const BKT_RSD_DENOMINATOR = "AVERAGE(S1, S2, S3, S4, S5, Bn)";
export const BKT_RSD_FORMULA = `% RSD BKT STD = (${BKT_RSD_NUMERATOR} x 100 / ${BKT_RSD_DENOMINATOR})`;
export const BKT_RSD_NOTE = "S1-S5: Standard Solution-1 AREAs; Bn: the individual bracket AREA. STDEV uses sample standard deviation (n - 1).";
export function valueText(value) {
  if (value == null) return "";
  if (typeof value === "object" && "$numberDecimal" in value) return value.$numberDecimal;
  return String(value);
}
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
