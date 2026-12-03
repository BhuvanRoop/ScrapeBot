import assert from "node:assert/strict";
import { test } from "node:test";
import { dateText, toIsoDate } from "../../shared/dates.js";
import {
  createReportForm, formatTime, getReportProblems, toReportPayload, buildTestAreas, WEIGHT_FIELDS,
} from "../src/utils/reportForm.js";

function prefill() {
  return {
    sourceVariablesId: "1234567890abcdef12345678",
    sampleNumber: 1, batchNo: "1340298", condition: "Initial",
    standard: {
      readings: [{ variable: "Standard solution-1", inj: 1, area: "439162" }],
      averageArea: null, rsdPercent: null,
    },
    bracketingStandards: [
      { variable: "B.Standard-1", number: 1, inj: 1, area: "440665", rsdPercent: null },
    ],
    timePoints: [{
      timeHours: 2,
      readings: [{ variable: "1340298_Initial_2hr_1 (15mg)", inj: 1, unit: 1, area: "165875" }],
      testAreas: { unit1: "165875" },
    }],
    issues: [],
  };
}

function completeForm() {
  const source=prefill();
  source.weightsAndDilutions={P:"96.6",Ws:"56.9",V1:"100",V2:"3",V3:"100",V4:"1",V5:"1",Tv:"900",L:"15"};
  source.standard.averageArea="439618.2";
  source.analysedBy="Analyst";source.checkedBy="Reviewer";
  return createReportForm(source);
}

test("report dates display day first and retain the same calendar dates when saved", () => {
  const source = prefill();
  for (const key of ["analysisDate", "useBefore", "analysedDate", "checkedDate"]) {
    source[key] = "2026-10-24T00:00:00.000Z";
  }
  const form = createReportForm(source);
  for (const key of ["analysisDate", "useBefore", "analysedDate", "checkedDate"]) {
    assert.equal(form[key], "24/10/2026");
    form[key] = "29/02/2028";
    assert.equal(toReportPayload(form)[key], "2028-02-29");
  }
  assert.equal(dateText(new Date("2026-10-24T00:00:00.000Z")), "24/10/2026");
  assert.equal(toIsoDate("29/02/2027"), "");
  form.analysisDate = "31/02/2026";
  assert.ok(getReportProblems(form).some(problem => problem.startsWith("Analysis date:")));
  assert.throws(() => toReportPayload(form), /DD\/MM\/YYYY/);
  form.analysisDate = "24-10-";
  assert.equal(dateText(form.analysisDate), "24-10-");
});

test("creates controlled inputs, requires calculation/sign-off fields and leaves other metadata optional", () => {
  const form = createReportForm(prefill());
  assert.equal(form.product, "");
  assert.equal(form.weightsAndDilutions.Ws, "");
  assert.equal(form.timePoints[0].drugDissolvedPercent.unit1, "");
  assert.ok(getReportProblems(form).some(problem=>problem.startsWith("Ws is required")));
  assert.ok(getReportProblems(form).some(problem=>problem==="Analysed by is required."));
  assert.deepEqual(getReportProblems(completeForm()), []);
  const payload = toReportPayload(form);
  assert.ok(!("analysisDate" in payload));
  assert.ok(!("issues" in payload));
  assert.equal(payload.weightsAndDilutions.Ws, null);
  assert.equal(payload.timePoints[0].testAreas.unit6, null);
});

test("area edits update the exact submitted cell, preserve decimals and keep other batches independent", () => {
  const one = createReportForm(prefill());
  const two = createReportForm(prefill());
  one.timePoints[0].readings[0].area = "123456789012345.4500";
  one.bracketingStandards[0].area = "555";
  one.timePoints[0].drugDissolvedPercent.unit1 = "0";
  const payload = toReportPayload(one);
  assert.equal(payload.timePoints[0].testAreas.unit1, "123456789012345.4500");
  assert.equal(payload.timePoints[0].readings[0].area, "123456789012345.4500");
  assert.equal(payload.timePoints[0].drugDissolvedPercent.unit1, null);
  assert.equal(two.timePoints[0].readings[0].area, "165875");
  assert.equal(two.bracketingStandards[0].area, "440665");
});

test("duplicate units remain ambiguous until explicitly reassigned", () => {
  const form = completeForm();
  form.timePoints[0].readings.push({
    variable: "1340298_Initial_2hr_1 (15mg)", inj: 1, unit: 1, area: "999",
  });
  assert.ok(getReportProblems(form).some(problem => problem.includes("duplicate units")));
  assert.equal(buildTestAreas(form.timePoints[0].readings).unit1, null);
  form.timePoints[0].readings[1].unit = 2;
  assert.deepEqual(getReportProblems(form), []);
  assert.equal(toReportPayload(form).timePoints[0].testAreas.unit2, "999");
});

test("missing standards and blank or invalid mapped areas prevent submission", () => {
  const form = createReportForm(prefill());
  form.standard.readings = [];
  assert.ok(getReportProblems(form).some(problem => problem.includes("no readings")));
  form.timePoints[0].readings[0].area = "";
  assert.ok(getReportProblems(form).some(problem => problem.includes("valid AREA")));
});

test("payload keeps B.Standard numerical order without creating a time association", () => {
  const form = createReportForm(prefill());
  form.bracketingStandards.unshift({
    variable: "B.Standard-10", number: 10, inj: 1, area: "999", rsdPercent: "",
  });
  const payload = toReportPayload(form);
  assert.deepEqual(payload.bracketingStandards.map(row => row.number), [1, 10]);
  assert.ok(!("bracketingStandardArea" in payload.timePoints[0]));
});

test("unmapped-variable warnings do not block submission once required values are supplied", () => {
  const form = completeForm();
  form.warnings=["No matching rule."];
  form.unmappedVariables=[{variable:"Standard solution Day-1 Benchtop"}];
  assert.deepEqual(getReportProblems(form), []);
  assert.ok(!("warnings" in toReportPayload(form)));
});

test("minute intervals display and serialize with their original duration and unit", () => {
  const source = prefill();
  Object.assign(source.timePoints[0], {timeValue:15,timeUnit:"minutes",timeHours:0.25});
  const form = createReportForm(source);
  assert.equal(formatTime(form.timePoints[0]), "15 Minutes");
  const payload = toReportPayload(form);
  assert.equal(payload.timePoints[0].timeValue, 15);
  assert.equal(payload.timePoints[0].timeUnit, "minutes");
  assert.equal(payload.timePoints[0].timeHours, 0.25);
});

test("S.A. and Average share the prefilled standard mean", () => {
  const source = prefill();
  source.standard.averageArea = "439618.2";
  const form = createReportForm(source);
  assert.equal(form.standard.averageArea, "439618.2");
  assert.equal(toReportPayload(form).standard.averageArea, "439618.2");
});

test("all weights and S.A. need positive decimals and sign-off names cannot be whitespace",()=>{
  for(const key of WEIGHT_FIELDS){
    for(const value of ["","0","-1","abc"]){
      const form=completeForm();form.weightsAndDilutions[key]=value;
      assert.ok(getReportProblems(form).some(problem=>problem.startsWith(key+" is required")));
    }
  }
  const form=completeForm();form.standard.averageArea="";form.analysedBy="   ";form.checkedBy="";
  const problems=getReportProblems(form);
  assert.ok(problems.some(problem=>problem.startsWith("S.A.")));
  assert.ok(problems.includes("Analysed by is required."));
  assert.ok(problems.includes("Checked by is required."));
});

test("batch edits survive form recalculation and payload creation without replacing the original source label",()=>{
  const form=completeForm();
  form.batchNo="  CORRECTED-030-A-012  ";
  const payload=toReportPayload(form);
  assert.equal(payload.batchNo,"CORRECTED-030-A-012");
  assert.equal(payload.sourceBatchNo,"1340298");
  assert.equal(createReportForm(payload).batchNo,"CORRECTED-030-A-012");
  assert.equal(createReportForm(payload).sourceBatchNo,"1340298");
  assert.ok(payload.timePoints[0].readings[0].variable.startsWith("1340298_"));
});
