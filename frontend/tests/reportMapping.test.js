import assert from "node:assert/strict";
import { test } from "node:test";
import { createReportForm, getReportProblems, toReportPayload } from "../src/utils/reportForm.js";
import {
  editMappedReading, getMappedReadings, moveBatchReadings,
  moveMappedReading, removeBatchReport,
} from "../src/utils/reportMapping.js";

function reports() {
  return [
    ["030-A-011", 2, "hours", "100"],
    ["030-A-012", 15, "minutes", "200"],
    ["03-A-012", 16, "hours", "300"],
    ["03-A-011", 24, "hours", "400"],
  ].map(([batchNo, timeValue, timeUnit, area], index) => createReportForm({
    sourceVariablesId: "1234567890abcdef12345678",
    sampleNumber: index + 1, batchNo, condition: "",
    product: "Product for " + batchNo,
    weightsAndDilutions:{P:"96.6",Ws:"56.9",V1:"100",V2:"3",V3:"100",V4:"1",V5:"1",Tv:"900",L:"15"},
    analysedBy:"Analyst",checkedBy:"Reviewer",
    standard: {
      readings: [{variable:"Standard Solution-1",inj:1,area:"439162"}],
      averageArea: "439618.2",
    },
    bracketingStandards: [{variable:"B.Standard-1",number:1,inj:1,area:"440665"}],
    timePoints: [{
      timeValue, timeUnit, timeHours: timeUnit === "minutes" ? timeValue / 60 : timeValue,
      readings: [{variable:batchNo + "_" + timeValue + (timeUnit === "minutes" ? "mins" : "hrs") + "_1",inj:1,unit:1,area}],
    }],
  }));
}

test("bulk reassignment merges the four printed batch labels into two complete draft sheets", () => {
  const original = reports();
  let state = moveBatchReadings(original, [], "03-A-011", "030-A-011");
  state = moveBatchReadings(state.reports, state.unassignedReadings, "03-A-012", "030-A-012");
  state = removeBatchReport(state.reports, state.unassignedReadings, "03-A-011");
  state = removeBatchReport(state.reports, state.unassignedReadings, "03-A-012");
  assert.equal(state.reports.length, 2);
  assert.equal(state.unassignedReadings.length, 0);
  assert.equal(getMappedReadings(state.reports).length, 4);
  assert.deepEqual(state.reports[0].timePoints.map(point => point.timeValue), [2,24]);
  assert.deepEqual(state.reports[1].timePoints.map(point => [point.timeValue,point.timeUnit]), [
    [15,"minutes"],[16,"hours"],
  ]);
  assert.equal(state.reports[0].timePoints[1].readings[0].variable, "03-A-011_24hrs_1");
  assert.equal(state.reports[0].product, original[0].product);
  assert.equal(state.reports[0].standard.averageArea, "439618.2");
  for (const report of state.reports) {
    assert.deepEqual(getReportProblems(report), []);
    const payload = toReportPayload(report);
    assert.ok(payload.timePoints.every(point => point.readings.every(row => !("_mappingId" in row))));
  }
  assert.equal(original.length, 4);
  assert.equal(original[3].timePoints.length, 1);
});

test("deleting a draft keeps its readings unassigned and they can be mapped afterward", () => {
  const original = reports();
  let state = removeBatchReport(original, [], "03-A-011");
  assert.equal(state.reports.length, 3);
  const row = getMappedReadings(state.reports, state.unassignedReadings).find(row => !row.batchNo);
  assert.equal(row.reading.area, "400");
  state = editMappedReading(state.reports, state.unassignedReadings, row.id, "area", "123.4500");
  state = moveMappedReading(state.reports, state.unassignedReadings, row.id, "030-A-011");
  assert.equal(state.unassignedReadings.length, 0);
  assert.equal(state.reports[0].timePoints[1].readings[0].area, "123.4500");
  assert.equal(state.reports[0].timePoints[1].readings[0]._mappingId, row.id);
});

test("a conflicting destination keeps both readings and requires explicit unit review", () => {
  const original = reports();
  original[3].timePoints[0].timeValue = 2;
  original[3].timePoints[0].timeHours = 2;
  let state = moveBatchReadings(original, [], "03-A-011", "030-A-011");
  const target = state.reports[0];
  assert.equal(target.timePoints[0].readings.length, 2);
  assert.equal(target.timePoints[0].testAreas.unit1, null);
  assert.ok(getReportProblems(target).some(problem => problem.includes("duplicate units")));
  const moved = target.timePoints[0].readings[1];
  state = editMappedReading(state.reports, [], moved._mappingId, "unit", 2);
  assert.deepEqual(getReportProblems(state.reports[0]), []);
  assert.equal(toReportPayload(state.reports[0]).timePoints[0].testAreas.unit2, "400");
});

test("moving a reading clears affected calculation fields and preserves unrelated sheets", () => {
  const original = reports();
  original[0].timePoints[0].drugDissolvedPercent.unit1 = "50";
  original[1].timePoints[0].drugDissolvedPercent.unit1 = "75";
  original[3].timePoints[0].correctedResults.average = "40";
  const state = moveBatchReadings(original, [], "03-A-011", "030-A-011");
  assert.equal(state.reports[0].timePoints[0].drugDissolvedPercent.unit1, "");
  assert.equal(state.reports[1].timePoints[0].drugDissolvedPercent.unit1, "75");
  assert.equal(state.reports[0].timePoints[1].correctedResults.average, "");
});

test("saved reports cannot be changed by mapping or used as mapping destinations", () => {
  const original = reports();
  original[0].savedId = "abcdefabcdefabcdefabcdef";
  const sourceId = original[0].timePoints[0].readings[0]._mappingId;
  const aliasId = original[3].timePoints[0].readings[0]._mappingId;
  assert.throws(() => moveMappedReading(original, [], sourceId, "030-A-012"), /saved report/);
  assert.throws(() => moveMappedReading(original, [], aliasId, "030-A-011"), /saved report/);
  assert.throws(() => editMappedReading(original, [], sourceId, "area", "9"), /Saved report/);
});
