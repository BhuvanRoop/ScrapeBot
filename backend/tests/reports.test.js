import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import Report from "../models/report.js";
import Variables from "../models/variables.js";
import { averageStandardArea, mapSavedVariables } from "../services/reportPrefill.js";
import { getPrefillData, createReport, deleteReport, saveExtractedVariables } from "../controllers/reportControllers.js";
import { createReportForm, toReportPayload } from "../../frontend/src/utils/reportForm.js";
import { moveBatchReadings, removeBatchReport } from "../../frontend/src/utils/reportMapping.js";
import {getAllReports} from "../controllers/reportCollectionControllers.js";

const sourceId = "1234567890abcdef12345678";
const fixture = () => ({
  _id: sourceId, filename: "summary.pdf",
  variables: [
    { variable: "B.Standard-10", inj: "1", area: "440045" },
    { variable: "B.Standard-2", inj: "1", area: "439703" },
    { variable: "B.Standard-1", inj: "1", area: "440665" },
    { variable: "Standard solution-1", inj: "2", area: "439351" },
    { variable: "Standard solution-1", inj: "1", area: "439162" },
    { variable: "Standard solution-2", inj: "1", area: "479284" },
    { variable: "Standard solution-2", inj: "2", area: "479250" },
    { variable: "Standard solution Day-1 Benchtop", inj: "1", area: "443689" },
    { variable: "1340298_Initial_2hr_1 (15mg)", inj: "1", area: "165875.1234567890123456789012" },
    { variable: "1340298_Initial_2hr_2 (15mg)", inj: "1", area: "162347" },
    { variable: "030-A-003_Initial_2hr_1 (15mg)", inj: "1", area: "175936" },
    { variable: "030-C-003_Initial_6hr_3 (15mg)", inj: "1", area: "313716" },
    { variable: "030-C-003_Initial_6hr_3 (15mg)", inj: "1", area: "293224" },
    { variable: "030-C-003_Initial_6hr_3 (15mg)", inj: "1", area: "286276" },
  ],
});
const originals = {
  findById: Variables.findById,
  create: Variables.create,
  save: Report.prototype.save,
  findOneAndDelete: Report.findOneAndDelete,
  find: Report.find,
};
afterEach(() => {
  Variables.findById = originals.findById;
  Variables.create = originals.create;
  Report.prototype.save = originals.save;
  Report.findOneAndDelete = originals.findOneAndDelete;
  Report.find = originals.find;
});
const response = () => ({
  code: 200,
  status(code) { this.code = code; return this; },
  json(body) { this.body = body; return this; },
});
function completeReport(report) {
  return {
    ...report,
    weightsAndDilutions:{P:"96.6",Ws:"56.9",V1:"100",V2:"3",V3:"100",V4:"1",V5:"1",Tv:"900",L:"15"},
    standard:{...report.standard,averageArea:report.standard.averageArea??"439256.5"},
    standard2:{...report.standard2,averageArea:report.standard2.averageArea??"479267",
      weightsAndDilutions:{P:"96.6",Ws:"56",V1:"100",V2:"5",V3:"50"}},
    analysedBy:"Analyst",checkedBy:"Reviewer",
  };
}
const mappedReport = index => completeReport(mapSavedVariables(fixture()).reports[index]);

test("groups batches, sorts standard injections and shares B.Standard numerically without time mapping", () => {
  const result = mapSavedVariables(fixture());
  assert.equal(result.sampleCount, 3);
  assert.deepEqual(result.sampleOrder, ["1340298", "030-A-003", "030-C-003"]);
  assert.deepEqual(result.reports[0].standard.readings.map(row => row.inj), [1, 2]);
  assert.deepEqual(result.reports[0].bracketingStandards.map(row => row.number), [1, 2, 10]);
  assert.deepEqual(result.reports[0].bracketingStandards, result.reports[1].bracketingStandards);
  assert.equal(result.reports[0].timePoints[0].testAreas.unit1, "165875.1234567890123456789012");
  assert.equal(result.reports[0].timePoints[0].testAreas.unit6, null);
  assert.ok(!("bracketingStandardArea" in result.reports[0].timePoints[0]));
  assert.ok(result.unmappedVariables.some(row => row.variable === "Standard solution Day-1 Benchtop"));
  assert.deepEqual(result.reports[0].standard.readings, result.reports[1].standard.readings);
  result.reports[0].bracketingStandards[0].area = "1";
  assert.equal(result.reports[1].bracketingStandards[0].area, "440665");
});

test("preserves every duplicate candidate and leaves ambiguous cells blank", () => {
  const report = mappedReport(2);
  assert.equal(report.timePoints[0].readings.length, 3);
  assert.equal(report.timePoints[0].testAreas.unit3, null);
  assert.ok(report.issues.some(issue => issue.includes("3 readings")));
  assert.ok(!report.issues.some(issue => issue.includes("Standard solution-3")));
  assert.equal(report.standard.readings[0].variable, "Standard solution-1");
});

test("changing batch order does not change the shared Standard Solution-1 assignment", () => {
  const result = mapSavedVariables(fixture(), "030-A-003,1340298,030-C-003");
  assert.equal(result.reports[0].batchNo, "030-A-003");
  assert.equal(result.reports[0].standard.readings[0].area, "439162");
  assert.throws(() => mapSavedVariables(fixture(), "1340298,1340298,030-C-003"), /exactly once/);
});

test("schema accepts mandatory calculation inputs and sign-off names without requiring other metadata", async () => {
  const document = new Report(mappedReport(0));
  await document.validate();
  assert.equal(document.product, undefined);
  assert.equal(document.weightsAndDilutions.Ws.toString(), "56.9");
  assert.equal(document.standard.averageArea.toString(), "439256.5");
  assert.equal(document.timePoints[0].drugDissolvedPercent, undefined);
  assert.equal(document.timePoints[0].testAreas.unit6, null);
  assert.equal(document.timePoints[0].testAreas.unit1.toString(), "165875.1234567890123456789012");
});

test("mapped reading AREA is required even when another unit has a value", async () => {
  const report = mappedReport(0);
  report.timePoints[0].readings[1].area = null;
  report.timePoints[0].testAreas.unit2 = null;
  await assert.rejects(new Report(report).validate(), /area.*required/i);
});

test("schema rejects missing standards, duplicate unit assignments and unsorted brackets", async () => {
  const missing = mappedReport(0);
  missing.standard.readings = [];
  await assert.rejects(new Report(missing).validate());
  const duplicate = mappedReport(0);
  duplicate.timePoints[0].readings[1].unit = 1;
  await assert.rejects(new Report(duplicate).validate(), /duplicate units/i);
  const unsorted = mappedReport(0);
  unsorted.bracketingStandards.reverse();
  await assert.rejects(new Report(unsorted).validate(), /numerical name order/i);
});

test("schema rejects a test AREA cell that does not match its mapped reading", async () => {
  const report = mappedReport(0);
  report.timePoints[0].testAreas.unit1 = "999";
  await assert.rejects(new Report(report).validate(), /match the mapped readings/);
});

test("optional calculations validate when supplied and explicit zero is retained", async () => {
  const report = mappedReport(0);
  report.timePoints[0].drugDissolvedPercent = { unit1: "0" };
  report.timePoints[0].correctedResults = { average: "0" };
  const document = new Report(report);
  await document.validate();
  assert.equal(document.timePoints[0].correctedResults.average.toString(), "0");
  report.weightsAndDilutions = { Ws: "-1" };
  await assert.rejects(new Report(report).validate(), /greater than zero/);
});

test("prefill fetches by route ID and returns 400/404 for invalid or missing IDs", async () => {
  let requestedId;
  Variables.findById = id => {
    requestedId = id;
    return { lean: async () => fixture() };
  };
  const ok = response();
  await getPrefillData({ params: { id: sourceId }, query: {} }, ok);
  assert.equal(requestedId, sourceId);
  assert.equal(ok.code, 200);
  assert.equal(ok.body.sampleCount, 3);
  const bad = response();
  await getPrefillData({ params: { id: "invalid" }, query: {} }, bad);
  assert.equal(bad.code, 400);
  Variables.findById = () => ({ lean: async () => null });
  const missing = response();
  await getPrefillData({ params: { id: sourceId }, query: {} }, missing);
  assert.equal(missing.code, 404);
});

test("each submission saves one calculation Report and never another Variables document", async () => {
  const inserted = [];
  Variables.findById = () => ({ lean: async () => fixture() });
  Variables.create = () => { throw new Error("Must not save extraction during report submit"); };
  Report.prototype.save = async function () {
    await this.validate();
    inserted.push(this.toObject());
    return this;
  };
  for (const index of [0, 1]) {
    const res = response();
    await createReport({ body: { report: mappedReport(index) } }, res);
    assert.equal(res.code, 201);
    assert.ok(res.body.id);
  }
  assert.equal(inserted.length, 2);
  assert.notEqual(inserted[0].batchNo, inserted[1].batchNo);
});

test("report save returns field errors and rejects a batch from another extraction", async () => {
  Variables.findById = () => ({ lean: async () => fixture() });
  Report.prototype.save = async function () { await this.validate(); return this; };
  const invalid = response();
  await createReport({ body: { report: mappedReport(2) } }, invalid);
  assert.equal(invalid.code, 422);
  assert.ok(invalid.body.errors.length);
  const unrelated = response();
  await createReport({ body: { report: { ...mappedReport(0), batchNo: "OTHER" } } }, unrelated);
  assert.equal(unrelated.code, 422);
});

test("existing extraction-save response still supplies the navigation ID", async () => {
  Variables.create = async data => {
    assert.equal(data.filename, "summary.pdf");
    assert.equal(data.variables.length, fixture().variables.length);
    return { _id: sourceId };
  };
  const res = response();
  await saveExtractedVariables({ body: { reports: [fixture()] } }, res);
  assert.equal(res.code, 201);
  assert.equal(res.body.id, sourceId);
});

test("prefills every batch with the exact mean of five Standard Solution-1 readings", async () => {
  const source = fixture();
  source.variables = source.variables.filter(row => row.variable !== "Standard solution-1");
  const areas = ["439162", "439351", "439446", "439416", "440716"];
  source.variables.push(...areas.map((area, index) => ({
    variable: "Standard Solution-1", inj: String(index + 1), area,
  })));
  const result = mapSavedVariables(source);
  assert.ok(result.reports.every(report => report.standard.averageArea === "439618.2"));
  assert.ok(result.reports.every(report => report.standard.readings.length === 5));
  await new Report(completeReport(result.reports[0])).validate();
  assert.equal(averageStandardArea([1, 2, 3, 4, 5].map(inj => ({
    inj, area: "123456789012345.4500",
  }))), "123456789012345.45");
  assert.equal(averageStandardArea(["1e3", "1000.2", "1000.4", "1000.6", "1000.8"]
    .map((area, index) => ({ inj: index + 1, area }))), "1000.4");
});

test("maps minutes, hours, optional conditions and spaced B.Standard names", async () => {
  const source = fixture();
  source.variables.push(
    { variable: "B.Standard 4", inj: "1", area: "444444" },
    { variable: "030-A-011_15mins_1", inj: "1", area: "100" },
    { variable: "030-A-011_15mins_2", inj: "1", area: "200" },
    { variable: "030-A-011_1hrs_1", inj: "1", area: "300" },
    { variable: "030-A-011_15hrs_1", inj: "1", area: "400" },
  );
  const report = mapSavedVariables(source).reports.find(report => report.batchNo === "030-A-011");
  assert.equal(report.condition, "");
  assert.deepEqual(report.timePoints.map(point => [point.timeValue, point.timeUnit]), [
    [15, "minutes"], [1, "hours"], [15, "hours"],
  ]);
  assert.equal(report.timePoints[0].timeHours, 0.25);
  assert.equal(report.timePoints[0].testAreas.unit2, "200");
  const document = new Report(completeReport(report));
  await document.validate();
  assert.equal(document.timePoints[0].timeValue, 15);
  assert.equal(document.timePoints[0].timeUnit, "minutes");
});

test("unmatched variables do not prevent saving a valid mapped report", async () => {
  Variables.findById = () => ({ lean: async () => fixture() });
  const prefill = response();
  await getPrefillData({params:{id:sourceId},query:{}}, prefill);
  assert.ok(prefill.body.unmappedVariables.some(row => row.variable === "Standard solution Day-1 Benchtop"));
  let saved = false;
  Report.prototype.save = async function () {
    await this.validate(); saved = true; return this;
  };
  const res = response();
  await createReport({body:{report:completeReport(prefill.body.reports[0])}}, res);
  assert.equal(res.code, 201);
  assert.ok(saved);
});

test("a reassigned batch saves both original and moved source variables in its chosen report", async () => {
  const source = fixture();
  let state = {
    reports: mapSavedVariables(source).reports.slice(0,2).map(report => createReportForm(completeReport(report))),
    unassignedReadings: [],
  };
  state = moveBatchReadings(state.reports, [], "030-A-003", "1340298");
  state = removeBatchReport(state.reports, [], "030-A-003");
  const conflict = state.reports[0].timePoints[0].readings.find(row => row.variable.startsWith("030-A-003"));
  conflict.unit = 3;
  const payload = toReportPayload(state.reports[0]);
  Variables.findById = () => ({ lean: async () => source });
  let inserted;
  Report.prototype.save = async function () {
    await this.validate(); inserted = this.toObject(); return this;
  };
  const res = response();
  await createReport({body:{report:payload}},res);
  assert.equal(res.code,201);
  assert.equal(inserted.batchNo,"1340298");
  assert.equal(inserted.timePoints[0].testAreas.unit3.toString(),"175936");
  assert.ok(inserted.timePoints[0].readings.some(row=>row.variable.startsWith("030-A-003")));
});

test("saved report deletion is limited to the requested report and extraction", async () => {
  const reportId = "abcdefabcdefabcdefabcdef";
  let filter;
  Report.findOneAndDelete = async query => { filter = query; return {_id:reportId}; };
  const res = response();
  await deleteReport({params:{id:reportId},query:{sourceVariablesId:sourceId}},res);
  assert.equal(res.code,200);
  assert.deepEqual(filter,{_id:reportId,sourceVariablesId:sourceId});
  const bad = response();
  await deleteReport({params:{id:"bad"},query:{sourceVariablesId:sourceId}},bad);
  assert.equal(bad.code,400);
  Report.findOneAndDelete = async () => null;
  const absent = response();
  await deleteReport({params:{id:reportId},query:{sourceVariablesId:sourceId}},absent);
  assert.equal(absent.code,404);
});

test("report save recalculates Dn on the server and ignores a stale client percent",async()=>{
  const payload=mappedReport(0);
  payload.timePoints[0].readings[0].area="175936";
  payload.timePoints[0].testAreas.unit1="175936";
  payload.standard.averageArea="439618.2";
  payload.weightsAndDilutions={P:"96.6",Ws:"56.9",V1:"100",V2:"3",V3:"100",V4:"1",V5:"1",Tv:"900",L:"15"};
  payload.timePoints[0].drugDissolvedPercent={unit1:"999"};
  payload.timePoints[0].correctionFactors={unit1:"999"};
  payload.timePoints[0].correctedResults={units:{unit1:"999"},average:"999"};
  payload.bracketingStandards[0].rsdPercent="999";
  Variables.findById=()=>({lean:async()=>fixture()});
  let inserted;
  Report.prototype.save=async function(){await this.validate();inserted=this.toObject();return this;};
  const res=response();
  await createReport({body:{report:payload}},res);
  assert.equal(res.code,201);
  assert.equal(inserted.timePoints[0].drugDissolvedPercent.unit1.toString(),"39.6");
  assert.equal(inserted.timePoints[0].drugDissolvedPercent.unit6,null);
  assert.equal(inserted.timePoints[0].correctionFactors.unit1.toString(),"0.440");
  assert.equal(inserted.timePoints[0].correctedResults.units.unit1.toString(),"39.6");
  assert.equal(inserted.timePoints[0].correctedResults.units.unit2.toString(),"36.5");
  assert.ok(Math.abs(Number(inserted.timePoints[0].correctedResults.average.toString())-76.1/6)<1e-12);
  assert.equal(inserted.timePoints[0].correctedResults.units.unit6.toString(),"0");
  assert.notEqual(inserted.bracketingStandards[0].rsdPercent?.toString(),"999");
});

test("submission rejects every missing weight, average AREA, and blank sign-off name before persistence",async()=>{
  Variables.findById=()=>({lean:async()=>fixture()});
  let writes=0;
  Report.prototype.save=async function(){await this.validate();writes++;return this;};
  const paths=[...Object.keys(mappedReport(0).weightsAndDilutions).map(key=>["weightsAndDilutions",key]),
    ["standard","averageArea"],["analysedBy"],["checkedBy"]];
  for(const path of paths){
    const payload=mappedReport(0);
    let object=payload;
    for(const key of path.slice(0,-1))object=object[key];
    object[path.at(-1)]=path.length===1?"   ":null;
    const res=response();await createReport({body:{report:payload}},res);
    assert.equal(res.code,422,path.join("."));
    assert.ok(res.body.errors.some(error=>error.path===path.join(".")),path.join("."));
  }
  const missingGroup=mappedReport(0);delete missingGroup.weightsAndDilutions;
  await assert.rejects(new Report(missingGroup).validate(),/weightsAndDilutions.*required/i);
  for(const key of Object.keys(mappedReport(0).weightsAndDilutions)){
    const zero=mappedReport(0);zero.weightsAndDilutions[key]="0";
    await assert.rejects(new Report(zero).validate(),/greater than zero/);
  }
  assert.equal(writes,0);
});

test("edited batch number persists and is returned by the report list with the original label retained",async()=>{
  const form=createReportForm(mappedReport(0));
  form.batchNo="  REVIEWED-030-A-012  ";
  const payload=toReportPayload(form);
  assert.equal(payload.sourceBatchNo,"1340298");
  Variables.findById=()=>({lean:async()=>fixture()});
  let saved;
  Report.prototype.save=async function(){await this.validate();saved=this.toObject();return this;};
  const res=response();await createReport({body:{report:payload}},res);
  assert.equal(res.code,201);
  assert.equal(saved.batchNo,"REVIEWED-030-A-012");
  assert.equal(saved.sourceBatchNo,"1340298");
  assert.equal(res.body.batchNo,"REVIEWED-030-A-012");
  assert.ok(saved.timePoints[0].readings[0].variable.startsWith("1340298_"));
  Report.find=()=>({sort:()=>({lean:async()=>[saved]})});
  const list=response();await getAllReports({query:{}},list);
  assert.equal(list.body.reports[0].batchNo,"REVIEWED-030-A-012");
  const forged=response();await createReport({body:{report:{...payload,sourceBatchNo:"UNRELATED"}}},forged);
  assert.equal(forged.code,422);
});

test("reviewed condition including an explicitly cleared entry persists instead of the extracted condition",async()=>{
  Variables.findById=()=>({lean:async()=>fixture()});
  let saved;
  Report.prototype.save=async function(){await this.validate();saved=this.toObject();return this;};
  for(const condition of ["3M-30C/65%RH","Reviewed condition, RT",""]) {
    const form=createReportForm(mappedReport(0));
    const originalKey=form.sourceReportKey;
    assert.equal(form.condition,"Initial");
    form.condition=condition;
    const payload=toReportPayload(form);
    assert.equal(payload.condition,condition);
    const res=response();await createReport({body:{report:payload}},res);
    assert.equal(res.code,201,JSON.stringify(res.body));
    assert.equal(saved.condition,condition);
    assert.equal(saved.sourceReportKey,originalKey);
    Report.find=()=>({sort:()=>({lean:async()=>[saved]})});
    const list=response();await getAllReports({query:{}},list);
    assert.equal(list.body.reports[0].condition,condition);
  }
});
