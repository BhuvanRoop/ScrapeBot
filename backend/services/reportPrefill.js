import {parseVariableName, sourceReportKey} from "../../shared/reportNames.js";
import {mapAssayVariables} from "./assayPrefill.js";
import {averageStandardArea} from "../../shared/dissolution.js";
export {averageStandardArea} from "../../shared/dissolution.js";
const AREA_PATTERN = /^(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[Ee][+-]?\d+)?$/;

export function mapSavedVariables(saved, explicitOrder) {
  if(saved.reportType==="assay" || (!saved.reportType&&saved.variables.some(row=>row.component)))return mapAssayVariables(saved);
  const batches = new Map();
  const standardReadings = [];
  const standard2Readings = [];
  const bracketingStandards = [];
  const unmappedVariables = [];

  for (const [sourceIndex, raw] of saved.variables.entries()) {
    const variable = String(raw.variable ?? "").trim();
    const inj = Number(raw.inj);
    const rawArea = raw.area == null ? "" : String(raw.area).trim();
    const row = {
      variable, inj,
      area: rawArea ? rawArea.replaceAll(",", "") : null,
      ...(raw._id ? { sourceVariableId: String(raw._id) } : {}),
    };
    if (!variable || !Number.isSafeInteger(inj) || inj < 1 ||
      (rawArea && !AREA_PATTERN.test(rawArea))) {
      unmappedVariables.push({ ...row, sourceIndex, reason: "Invalid name, injection or AREA." });
      continue;
    }

    const parsed = parseVariableName(variable);
    if (parsed?.kind === "bracket") {
      bracketingStandards.push({ ...row, number: parsed.number, rsdPercent: null });
      continue;
    }
    if (parsed?.kind === "standard") {
      if (parsed.number === 1) standardReadings.push(row);
      else if (parsed.number === 2) standard2Readings.push(row);
      else unmappedVariables.push({
        ...row, sourceIndex, reason: "Only Standard Solution-1 and Standard Solution-2 are used for calculation reports.",
      });
      continue;
    }
    if (parsed?.kind !== "dissolution") {
      unmappedVariables.push({ ...row, sourceIndex, reason: parsed?.kind === "assay"
        ? "Assay reading retained in extracted data; it has no dissolution time point."
        : parsed?.kind === "blank" ? "Blank/diluent/media reading is not mapped to a dissolution unit."
          : "No matching naming rule." });
      continue;
    }
    const {batchNo,condition,pack,timeValue,timeUnit,unit} = parsed;
    if (!Number.isFinite(timeValue) || unit < 1 || unit > 6) {
      unmappedVariables.push({ ...row, sourceIndex, reason: "Unsupported time or unit." });
      continue;
    }
    const group = sourceReportKey(parsed);
    if (!batches.has(group)) batches.set(group, {batchNo,condition,pack,sourceReportKey:group,points:new Map()});
    const batch = batches.get(group);
    const key = timeUnit + ":" + timeValue;
    if (!batch.points.has(key)) batch.points.set(key, {
      timeValue, timeUnit,
      timeHours: timeUnit === "minutes" ? timeValue / 60 : timeValue,
      readings: [],
    });
    batch.points.get(key).readings.push({ ...row, unit });
  }

  let sampleOrder = [...batches.keys()];
  if (explicitOrder !== undefined) {
    if (typeof explicitOrder !== "string") {
      throw Object.assign(new Error("sampleOrder must be a comma-separated batch list."), { status: 400 });
    }
    const order = explicitOrder.split(",").map(value => value.trim());
    const resolved = order.map(key => {
      if (batches.has(key)) return key;
      const matches = [...batches.values()].filter(batch=>batch.batchNo === key);
      return matches.length === 1 ? matches[0].sourceReportKey : null;
    });
    if (resolved.length !== batches.size || new Set(resolved).size !== resolved.length || resolved.some(key=>!key)) {
      throw Object.assign(new Error("sampleOrder must list every detected batch exactly once."), { status: 400 });
    }
    sampleOrder = resolved; // Presentation order only; standards are always shared.
  }

  bracketingStandards.sort((a, b) => a.number - b.number || a.inj - b.inj);
  standardReadings.sort((a, b) => a.inj - b.inj);
  standard2Readings.sort((a, b) => a.inj - b.inj);
  const standard2Slots = structuredClone(standard2Readings);
  for (const inj of [1, 2]) {
    if (!standard2Slots.some(row => row.inj === inj)) standard2Slots.push({variable:"Standard_Solution_2",inj,area:null});
  }
  standard2Slots.sort((a,b)=>a.inj-b.inj);
  const averageArea = averageStandardArea(standardReadings);

  const reports = sampleOrder.map((group, index) => {
    const batch = batches.get(group);
    const {batchNo,condition,pack} = batch;
    const issues = [];
    const warnings = [];
    if (averageStandardArea(standard2Readings, 2) === null) warnings.push(
      "Standard Solution-2 needs exactly two valid readings, injections 1 and 2. Complete or review the Standard 2 section before saving."
    );
    if (!standardReadings.length) issues.push("Standard Solution-1 is missing. Supply its readings before saving.");
    if (new Set(standardReadings.map(row => row.inj)).size !== standardReadings.length) {
      issues.push("Standard Solution-1 has duplicate injection numbers.");
    }
    if (averageArea === null) warnings.push(
      "S.A./Average was left blank: five valid Standard Solution-1 readings, injections 1-5, are needed."
    );
    if (!bracketingStandards.length) issues.push("No B.Standard readings were found.");

    const timePoints = [...batch.points.values()]
      .sort((a, b) => a.timeHours - b.timeHours)
      .map(point => {
        const testAreas = Object.fromEntries([1, 2, 3, 4, 5, 6].map(unit => ["unit" + unit, null]));
        for (const unit of [1, 2, 3, 4, 5, 6]) {
          const matches = point.readings.filter(row => row.unit === unit);
          if (matches.length === 1) testAreas["unit" + unit] = matches[0].area;
          if (matches.length > 1) issues.push(
            point.timeValue + " " + point.timeUnit + "/unit" + unit + " has " + matches.length +
            " readings. Review the source names and assign the correct units."
          );
        }
        return { ...point, testAreas };
      });
    return {
      sourceVariablesId: String(saved._id),
      sampleNumber: index + 1, batchNo, sourceReportKey:group, condition, pack,
      standard: { readings: structuredClone(standardReadings), averageArea, rsdPercent: null },
      standard2: {readings:structuredClone(standard2Slots),averageArea:averageStandardArea(standard2Readings,2),weightsAndDilutions:{}},
      similarityFactor:null,
      bracketingStandards: structuredClone(bracketingStandards),
      timePoints, issues, warnings,
    };
  });

  return {
    extractedVariablesId: String(saved._id), filename: saved.filename,
    sampleCount: reports.length, sampleOrder:reports.map(report=>
      reports.filter(other=>other.batchNo===report.batchNo).length===1 ? report.batchNo : report.sourceReportKey),
    availableStandards: [{ sampleNumber: 1, readings: structuredClone(standardReadings) },
      {sampleNumber:2,readings:structuredClone(standard2Readings)}],
    reports, unmappedVariables,
  };
}
