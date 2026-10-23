import { buildTestAreas, createReportForm, UNITS } from "./reportForm.js";
import {reportKey} from "../../../shared/reportNames.js";

const pointKey = point => point.timeUnit + ":" + point.timeValue;

function selectedReport(reports, key) {
  const exact = reports.find(report => reportKey(report) === key);
  if (exact) return exact;
  // Backwards compatibility for callers which select a unique batch number.
  const matches = reports.filter(report => report.batchNo === key);
  if (matches.length > 1) throw new Error("Select the batch's specific stability condition and pack.");
  return matches[0];
}

export function getMappedReadings(reports, unassignedReadings = []) {
  const rows = reports.flatMap(report => report.timePoints.flatMap(point =>
    point.readings.map(reading => ({
      id: reading._mappingId,
      batchNo: report.batchNo,
      reportKey: reportKey(report),
      saved: Boolean(report.savedId),
      timeValue: point.timeValue,
      timeUnit: point.timeUnit,
      reading,
    }))
  ));
  rows.push(...unassignedReadings.map(row => ({
    ...row, id: row.reading._mappingId, batchNo: "", reportKey: "", saved: false,
  })));
  return rows.sort((a, b) => String(a.id).localeCompare(String(b.id)));
}

function locate(state, id) {
  for (const report of state.reports) {
    for (const point of report.timePoints) {
      const index = point.readings.findIndex(row => row._mappingId === id);
      if (index !== -1) return { report, point, index, reading: point.readings[index] };
    }
  }
  const index = state.unassignedReadings.findIndex(row => row.reading._mappingId === id);
  if (index !== -1) return {
    point: state.unassignedReadings[index], index,
    reading: state.unassignedReadings[index].reading,
  };
  throw new Error("This source reading is no longer available.");
}

function clearCalculations(report) {
  for (const point of report.timePoints) {
    const blankUnits = () => Object.fromEntries(UNITS.map(unit => ["unit" + unit, ""]));
    point.drugDissolvedPercent = blankUnits();
    point.correctionFactors = blankUnits();
    point.correctedResults = {
      units: blankUnits(), average: "", minimum: "", maximum: "", rsdPercent: "",
    };
    point.testAreas = buildTestAreas(point.readings);
  }
}

export function moveMappedReading(reports, unassignedReadings, id, targetBatchNo) {
  const state = structuredClone({ reports, unassignedReadings });
  const source = locate(state, id);
  if (source.report?.savedId) throw new Error("Delete the saved report before reassigning its readings.");
  const target = targetBatchNo ? selectedReport(state.reports, targetBatchNo) : null;
  if (targetBatchNo && !target) throw new Error("Choose an existing batch report.");
  if (source.report === target || (!source.report && !target)) return state;
  if (target?.savedId) throw new Error("Readings cannot be moved into a saved report.");

  const time = { timeValue: source.point.timeValue, timeUnit: source.point.timeUnit };
  if (source.report) {
    source.point.readings.splice(source.index, 1);
    source.report.timePoints = source.report.timePoints.filter(point => point.readings.length);
    clearCalculations(source.report);
  } else state.unassignedReadings.splice(source.index, 1);

  if (!target) {
    state.unassignedReadings.push({ ...time, reading: source.reading });
    return state;
  }
  let targetPoint = target.timePoints.find(point => pointKey(point) === pointKey(time));
  if (!targetPoint) {
    targetPoint = createReportForm({
      ...target,
      timePoints: [{
        ...time,
        timeHours: time.timeUnit === "minutes" ? time.timeValue / 60 : time.timeValue,
        readings: [],
      }],
    }).timePoints[0];
    target.timePoints.push(targetPoint);
  }
  // Preserve collisions for explicit review; never replace an existing AREA.
  targetPoint.readings.push(source.reading);
  target.timePoints.sort((a, b) => a.timeHours - b.timeHours);
  clearCalculations(target);
  return state;
}

export function editMappedReading(reports, unassignedReadings, id, field, value) {
  if (!["unit", "area"].includes(field)) throw new Error("Unsupported mapping field.");
  const state = structuredClone({ reports, unassignedReadings });
  const source = locate(state, id);
  if (source.report?.savedId) throw new Error("Saved report readings cannot be edited.");
  source.reading[field] = field === "unit" ? Number(value) : value;
  if (source.report) clearCalculations(source.report);
  return state;
}

export function moveBatchReadings(reports, unassignedReadings, sourceBatch, targetBatch) {
  if (!sourceBatch || !targetBatch || sourceBatch === targetBatch) {
    throw new Error("Select two different batch reports.");
  }
  const source = selectedReport(reports, sourceBatch);
  if (!source) throw new Error("Source batch report was not found.");
  const ids = source.timePoints.flatMap(point => point.readings.map(row => row._mappingId));
  if (!ids.length) throw new Error("This batch has no readings left to move.");
  let state = { reports, unassignedReadings };
  for (const id of ids) {
    state = moveMappedReading(state.reports, state.unassignedReadings, id, targetBatch);
  }
  return state;
}

export function removeBatchReport(reports, unassignedReadings, batchNo) {
  const state = structuredClone({ reports, unassignedReadings });
  const source = selectedReport(state.reports, batchNo);
  if (!source) throw new Error("Batch report was not found.");
  for (const point of source.timePoints) {
    state.unassignedReadings.push(...point.readings.map(reading => ({
      timeValue: point.timeValue, timeUnit: point.timeUnit, reading,
    })));
  }
  state.reports = state.reports.filter(report => report !== source);
  return state;
}
