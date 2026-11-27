import assert from "node:assert/strict";
import {test} from "node:test";
import {mapAssayVariables} from "../../backend/services/assayPrefill.js";
import {addAssayDraft,assayMappingRows,moveAssayReading,removeAssayDraft} from "../src/utils/assayMapping.js";
import {assayProblems} from "../../shared/assay.js";
import {extractionFullySubmitted} from "../../shared/dissolution.js";
import {reportKey} from "../../shared/reportNames.js";

function drafts() {
 const component="Ascorbic acid";
 return mapAssayVariables({_id:"1234567890abcdef12345678",variables:[
  ...Array.from({length:5},(_,i)=>({component,variable:"Standard_Solution_1",inj:i+1,area:"100"})),
  ...[1,2].map(inj=>({component,variable:"Standard_Solution_2",inj,area:"110"})),
  {component,variable:"B.Standard-1",inj:1,area:"100"},
  ...["A_RT","B_RT"].map(variable=>({component,variable,inj:1,area:"50"})),
 ]}).reports;
}

test("a new assay draft shares reference copies but starts empty and prevents completion",()=>{
 const original=drafts();const next=addAssayDraft(original,"Reviewed batch","00000000-0000-4000-8000-000000000000");
 assert.equal(next.length,3);assert.equal(next[2].tests.length,0);
 assert.equal(next[2].sourceReportKey,"assay-new|00000000-0000-4000-8000-000000000000");
 assert.deepEqual(next[2].components,next[0].components);
 next[2].components[0].standard[0].area="200";assert.equal(original[0].components[0].standard[0].area,"100");
 assert.equal(extractionFullySubmitted(next.map(r=>({...r,savedId:"saved"}))),false);
 assert.throws(()=>addAssayDraft(original,"A"),/already/);assert.throws(()=>addAssayDraft(original," "),/Enter/);
});

test("assay reassignment keeps source identity and reviewed AREA, weights and test name",()=>{
 let reports=drafts();reports[0].tests[0].weights={sampleWeight:"10"};
 reports=addAssayDraft(reports,"Reviewed batch");
 const row=assayMappingRows(reports)[0];
 const state=moveAssayReading(reports,[],row.id,reportKey(reports[2]),"Reviewed RT","Ascorbic acid","55.123");
 assert.equal(state.reports[0].tests.length,0);
 const moved=state.reports[2].tests[0];
 assert.equal(moved.name,"Reviewed RT");assert.equal(moved.weights.sampleWeight,"10");
 assert.equal(moved.readings[0].sourceKey,row.id);assert.equal(moved.readings[0].variable,"A_RT");
 assert.equal(moved.readings[0].area,"55.123");assert.equal(reports[0].tests[0].readings[0].area,"50");
 assert.deepEqual(state.reports[2].components,reports[0].components);
});

test("deleting all assay drafts retains a source template and readings for a replacement report",()=>{
 const template=drafts()[0];let state={reports:[template],unassignedAssayReadings:[]};
 state=removeAssayDraft(state.reports,[],reportKey(template));
 assert.equal(state.reports.length,0);assert.equal(state.unassignedAssayReadings.length,1);
 state.reports=addAssayDraft([],"Corrected batch",undefined,template);
 const row=assayMappingRows(state.reports,state.unassignedAssayReadings)[0];
 state=moveAssayReading(state.reports,state.unassignedAssayReadings,row.id,reportKey(state.reports[0]),row.test.name,row.reading.component);
 assert.equal(state.unassignedAssayReadings.length,0);assert.equal(state.reports[0].tests.length,1);
});

test("common standards cannot be moved and duplicate component assignments remain visible for review",()=>{
 const reports=drafts();assert.equal(assayMappingRows(reports).length,2);
 assert.throws(()=>moveAssayReading(reports,[],reports[0].components[0].standard[0].sourceKey,reportKey(reports[1]),"B_RT","Ascorbic acid"),/no longer/);
 const row=assayMappingRows(reports)[0];
 const next=moveAssayReading(reports,[],row.id,reportKey(reports[1]),"B_RT","Ascorbic acid");
 assert.equal(next.reports[1].tests[0].readings.length,2);
 assert.equal(next.reports[1].tests[0].results["Ascorbic acid"],null);
 assert.ok(assayProblems(next.reports[1]).some(p=>p.includes("review Ascorbic acid AREA")));
});

test("saved assay reports cannot give or receive mapped readings",()=>{
 const reports=drafts();reports[0].savedId="saved";
 const rows=assayMappingRows(reports);
 assert.throws(()=>moveAssayReading(reports,[],rows[0].id,reportKey(reports[1]),"B_RT","Ascorbic acid"),/saved report/);
 assert.throws(()=>moveAssayReading(reports,[],rows[1].id,reportKey(reports[0]),"A_RT","Ascorbic acid"),/saved report/);
});
