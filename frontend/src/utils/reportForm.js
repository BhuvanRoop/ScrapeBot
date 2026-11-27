import { calculateReportResults, STANDARD2_FIELDS, averageStandardArea } from "../../../shared/dissolution.js";
import { dateText, toIsoDate } from "../../../shared/dates.js";
import {calculateAssayReport,assayProblems} from "../../../shared/assay.js";

export const UNITS = [1, 2, 3, 4, 5, 6];
export const WEIGHT_FIELDS = ["P", "Ws", "V1", "V2", "V3", "V4", "V5", "Tv", "L"];
const decimal = /^(?:\d+)(?:\.\d+)?(?:[Ee][+-]?\d+)?$/;
const text = value => value == null ? "" : String(value);
const areaValue = value => text(value).trim() === "" ? null : text(value).trim().replaceAll(",", "");

export function formatTime(point) {
  const value = point.timeValue ?? point.timeHours;
  return value + " " + (point.timeUnit === "minutes" ? "Minutes" : "Hours");
}

export function buildTestAreas(readings) {
  return Object.fromEntries(UNITS.map(unit => {
    const rows = readings.filter(row => Number(row.unit) === unit);
    return ["unit" + unit, rows.length === 1 ? areaValue(rows[0].area) : null];
  }));
}

export function createReportForm(report) {
  if(report.reportType==="assay")return calculateAssayReport({...structuredClone(report),timePoints:[],
    ...Object.fromEntries(["analysisDate","analysedDate","checkedDate"].map(k=>[k,dateText(report[k])]))});
  const result = structuredClone(report);
  result.sourceBatchNo = report.sourceBatchNo ?? report.batchNo;
  for (const key of [
    "organisationName", "organisationLocation", "product", "experimentNo", "condition", "pack",
    "analysisDate", "wrsNo", "useBefore", "analysedBy", "analysedDate",
    "checkedBy", "checkedDate", "sheetNo", "sopNo",
  ]) result[key] = text(result[key]);
  for (const key of ["analysisDate", "useBefore", "analysedDate", "checkedDate"]) result[key] = dateText(result[key]);
  result.weightsAndDilutions = Object.fromEntries(
    WEIGHT_FIELDS.map(key => [key, text(result.weightsAndDilutions?.[key])])
  );
  result.standard = {
    ...result.standard,
    readings: result.standard.readings.map(row => ({ ...row, area: text(row.area) })),
    averageArea: text(result.standard.averageArea),
    rsdPercent: text(result.standard.rsdPercent),
  };
  if (result.standard2) result.standard2 = {
    ...result.standard2,
    readings:(result.standard2.readings ?? []).map(row=>({...row,area:text(row.area)})),
    averageArea:text(result.standard2.averageArea),
    weightsAndDilutions:Object.fromEntries(STANDARD2_FIELDS.map(key=>[key,text(result.standard2.weightsAndDilutions?.[key])])),
  };
  result.bracketingStandards = result.bracketingStandards.map(row => ({
    ...row, area: text(row.area), rsdPercent: text(row.rsdPercent),
  }));
  result.timePoints = result.timePoints.map(point => ({
    ...point,
    timeValue: point.timeValue ?? point.timeHours,
    timeUnit: point.timeUnit ?? "hours",
    readings: point.readings.map((row, index) => ({
      ...row, area: text(row.area),
      _mappingId: row._mappingId ?? String(row.sourceVariableId ??
        [report.sourceVariablesId, report.sourceReportKey ?? report.batchNo, point.timeUnit ?? "hours", point.timeValue ?? point.timeHours, index].join(":")),
    })),
    drugDissolvedPercent: Object.fromEntries(UNITS.map(unit => [
      "unit" + unit, text(point.drugDissolvedPercent?.["unit" + unit]),
    ])),
    correctionFactors: Object.fromEntries(UNITS.map(unit => [
      "unit" + unit, text(point.correctionFactors?.["unit" + unit]),
    ])),
    correctedResults: {
      units: Object.fromEntries(UNITS.map(unit => [
        "unit" + unit, text(point.correctedResults?.units?.["unit" + unit]),
      ])),
      ...Object.fromEntries(["average", "minimum", "maximum", "rsdPercent"].map(key => [
        key, text(point.correctedResults?.[key]),
      ])),
    },
  }));
  return recalculateForm(result);
}

export function recalculateForm(report) {
  if(report.reportType==="assay")return calculateAssayReport(report);
  const result = calculateReportResults(report);
  result.similarityFactor = text(result.similarityFactor);
  if (result.standard2) result.standard2.averageArea = text(result.standard2.averageArea);
  if (result.standard) result.standard.rsdPercent = text(result.standard.rsdPercent);
  for (const bracket of result.bracketingStandards ?? []) bracket.rsdPercent = text(bracket.rsdPercent);
  for (const point of result.timePoints) {
    for (const field of ["drugDissolvedPercent", "correctionFactors"]) {
      point[field] = Object.fromEntries(UNITS.map(unit => ["unit" + unit, text(point[field]["unit" + unit])]));
    }
    point.correctedResults.units = Object.fromEntries(UNITS.map(unit => [
      "unit" + unit, text(point.correctedResults.units["unit" + unit]),
    ]));
    for (const key of ["average", "minimum", "maximum", "rsdPercent"]) {
      point.correctedResults[key] = text(point.correctedResults[key]);
    }
  }
  return result;
}

export function getReportProblems(report) {
  if(report.reportType==="assay")return assayProblems(report);
  const problems = [];
  function checkRows(rows, label, positive = false) {
    if (!rows.length) problems.push(label + ": no readings supplied.");
    for (const row of rows) {
      const area = areaValue(row.area);
      if (!row.variable?.trim() || !Number.isSafeInteger(Number(row.inj)) || Number(row.inj) < 1 ||
        area === null || !decimal.test(area) ||
        (positive && !/[1-9]/.test(area.split(/[Ee]/)[0]))) {
        problems.push(label + ": each reading needs a variable name, positive injection number and valid AREA.");
        break;
      }
    }
  }
  if (!report.batchNo?.trim()) problems.push("Batch number is missing.");
  for (const [key, label] of [["analysisDate", "Analysis date"], ["useBefore", "Use before"],
    ["analysedDate", "Analysed date"], ["checkedDate", "Checked date"]]) {
    if (report[key] && !toIsoDate(report[key])) problems.push(label + ": enter a valid date in DD-MM-YYYY format.");
  }
  function checkPositive(value, label) {
    const cleaned = areaValue(value);
    if (cleaned === null || !decimal.test(cleaned) || !/[1-9]/.test(cleaned.split(/[Ee]/)[0])) {
      problems.push(label + " is required and must be a positive decimal.");
    }
  }
  for (const key of WEIGHT_FIELDS) checkPositive(report.weightsAndDilutions?.[key], key);
  checkPositive(report.standard?.averageArea, "S.A. / average standard AREA");
  if (report.standard2) {
    checkRows(report.standard2.readings ?? [], "Standard 2", true);
    if (averageStandardArea(report.standard2.readings ?? [],2) === null) {
      problems.push("Standard 2 needs exactly two valid readings, injections 1 and 2.");
    }
    for (const key of STANDARD2_FIELDS) checkPositive(report.standard2.weightsAndDilutions?.[key], "Standard 2 " + key);
  }
  for (const [key, label] of [["analysedBy", "Analysed by"], ["checkedBy", "Checked by"]]) {
    if (typeof report[key] !== "string" || !report[key].trim()) problems.push(label + " is required.");
  }
  checkRows(report.standard.readings, "Standard", true);
  if (new Set(report.standard.readings.map(row => Number(row.inj))).size !== report.standard.readings.length) {
    problems.push("Standard injection numbers must be distinct.");
  }
  checkRows(report.bracketingStandards, "B.Standard", true);
  const bracketKeys = report.bracketingStandards.map(row => row.number + ":" + Number(row.inj));
  if (new Set(bracketKeys).size !== bracketKeys.length) problems.push("B.Standard number/injection pairs must be distinct.");
  if (!report.timePoints.length) problems.push("No dissolution time points were found.");
  for (const point of report.timePoints) {
    checkRows(point.readings, formatTime(point));
    if (!Number.isFinite(Number(point.timeValue)) || Number(point.timeValue) < 0 ||
      !["minutes", "hours"].includes(point.timeUnit)) {
      problems.push("Each time point needs a valid duration and minutes/hours unit.");
    }
    if (point.readings.some(row => !UNITS.includes(Number(row.unit)))) {
      problems.push(formatTime(point) + ": select units 1 through 6.");
    }
    if (new Set(point.readings.map(row => Number(row.unit))).size !== point.readings.length) {
      problems.push(formatTime(point) + ": duplicate units; review the source readings below.");
    }
  }
  return problems;
}

export function toReportPayload(form) {
  if(form.reportType==="assay"){
    const report=calculateAssayReport(form);
    for(const k of ["warnings","issues","savedId","timePoints","_id","createdAt","updatedAt"])delete report[k];
    for(const k of ["analysisDate","analysedDate","checkedDate"]){if(report[k])report[k]=toIsoDate(report[k]);else delete report[k];}
    return report;
  }
  const { issues, warnings, savedId, ...report } = recalculateForm(form);
  void issues;
  void warnings;
  void savedId;
  report.batchNo = text(report.batchNo).trim();
  report.condition = text(report.condition).trim();
  report.pack = text(report.pack).trim();
  report.sourceBatchNo = text(report.sourceBatchNo || form.batchNo).trim();
  report.analysedBy = text(report.analysedBy).trim();
  report.checkedBy = text(report.checkedBy).trim();
  for (const key of ["analysisDate", "useBefore", "analysedDate", "checkedDate"]) {
    if (!report[key]) delete report[key];
    else {
      const iso = toIsoDate(report[key]);
      if (!iso) throw new Error("Enter a valid date in DD-MM-YYYY format.");
      report[key] = iso;
    }
  }
  const decimalObject = object => Object.fromEntries(
    Object.entries(object).map(([key, value]) => [key, areaValue(value)])
  );
  const reading = row => {
    const { _mappingId, ...values } = row;
    void _mappingId;
    return { ...values, inj: Number(row.inj), area: areaValue(row.area) };
  };
  report.weightsAndDilutions = decimalObject(report.weightsAndDilutions);
  report.standard = {
    readings: report.standard.readings.map(reading),
    averageArea: areaValue(report.standard.averageArea),
    rsdPercent: areaValue(report.standard.rsdPercent),
  };
  if (report.standard2) report.standard2 = {
    readings:report.standard2.readings.map(reading),
    averageArea:areaValue(report.standard2.averageArea),
    weightsAndDilutions:decimalObject(report.standard2.weightsAndDilutions),
  };
  report.similarityFactor = areaValue(report.similarityFactor);
  report.bracketingStandards = report.bracketingStandards.map(row => ({
    ...reading(row), number: Number(row.number), rsdPercent: areaValue(row.rsdPercent),
  })).sort((a, b) => a.number - b.number || a.inj - b.inj);
  report.timePoints = report.timePoints.map(point => ({
    timeValue: Number(point.timeValue),
    timeUnit: point.timeUnit,
    timeHours: point.timeUnit === "minutes" ? Number(point.timeValue) / 60 : Number(point.timeValue),
    readings: point.readings.map(row => ({ ...reading(row), unit: Number(row.unit) })),
    testAreas: buildTestAreas(point.readings),
    drugDissolvedPercent: decimalObject(point.drugDissolvedPercent),
    correctionFactors: decimalObject(point.correctionFactors),
    correctedResults: {
      units: decimalObject(point.correctedResults.units),
      ...decimalObject(Object.fromEntries(
        ["average", "minimum", "maximum", "rsdPercent"].map(key => [key, point.correctedResults[key]])
      )),
    },
  }));
  return report;
}
