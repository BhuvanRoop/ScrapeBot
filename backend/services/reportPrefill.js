import {parseVariableName, sourceReportKey} from "../../shared/reportNames.js";
const AREA_PATTERN = /^(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?(?:[Ee][+-]?\d+)?$/;

// Divide the sum by five using decimal integers, preserving AREA precision.
export function averageStandardArea(readings) {
  if (readings.length !== 5 ||
    new Set(readings.map(row => Number(row.inj))).size !== 5 ||
    readings.some(row => ![1, 2, 3, 4, 5].includes(Number(row.inj)))) return null;
  const values = [];
  for (const row of readings) {
    const text = String(row.area ?? "").trim().replaceAll(",", "");
    if (!AREA_PATTERN.test(text)) return null;
    const [coefficient, exponentText = "0"] = text.split(/[Ee]/);
    const exponent = Number(exponentText);
    if (!Number.isSafeInteger(exponent) || Math.abs(exponent) > 1000) return null;
    const [integer, fraction = ""] = coefficient.split(".");
    values.push({ integer: BigInt(integer + fraction), scale: fraction.length - exponent });
  }
  const scale = Math.max(0, ...values.map(value => value.scale));
  const sum = values.reduce((total, value) =>
    total + value.integer * 10n ** BigInt(scale - value.scale), 0n);
  // sum / 5 = sum * 2 / 10, which always has a finite decimal expansion.
  const digits = (sum * 2n).toString().padStart(scale + 2, "0");
  const split = digits.length - scale - 1;
  const fraction = digits.slice(split).replace(/0+$/, "");
  return digits.slice(0, split) + (fraction ? "." + fraction : "");
}

export function mapSavedVariables(saved, explicitOrder) {
  const batches = new Map();
  const standardReadings = [];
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
      else unmappedVariables.push({
        ...row, sourceIndex, reason: "Only Standard Solution-1 is used for calculation reports.",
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
  const averageArea = averageStandardArea(standardReadings);

  const reports = sampleOrder.map((group, index) => {
    const batch = batches.get(group);
    const {batchNo,condition,pack} = batch;
    const issues = [];
    const warnings = [];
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
      bracketingStandards: structuredClone(bracketingStandards),
      timePoints, issues, warnings,
    };
  });

  return {
    extractedVariablesId: String(saved._id), filename: saved.filename,
    sampleCount: reports.length, sampleOrder:reports.map(report=>
      reports.filter(other=>other.batchNo===report.batchNo).length===1 ? report.batchNo : report.sourceReportKey),
    availableStandards: [{ sampleNumber: 1, readings: structuredClone(standardReadings) }],
    reports, unmappedVariables,
  };
}
