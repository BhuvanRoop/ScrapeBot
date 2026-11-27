import assert from "node:assert/strict";
import {test,afterEach} from "node:test";
import ExcelJS from "exceljs";
import {ASSAY_COMPONENTS,calculateAssayReport,assayProblems} from "../../shared/assay.js";
import {mapSavedVariables} from "../services/reportPrefill.js";
import AssayReport from "../models/assayReport.js";
import {createReportsPdf,createReportsExcel} from "../services/reportExport.js";
import {createReportForm,recalculateForm,toReportPayload} from "../../frontend/src/utils/reportForm.js";
import {createReport} from "../controllers/reportControllers.js";
import Variables from "../models/variables.js";
import Report from "../models/report.js";
import {getAllReports} from "../controllers/reportCollectionControllers.js";
import {addAssayDraft,assayMappingRows,moveAssayReading} from "../../frontend/src/utils/assayMapping.js";
import {reportKey} from "../../shared/reportNames.js";
const standards=[[3037809,3042227,3043700,3041207,3043255],[1279266,1280089,1280946,1282224,1281660],[1417264,1419233,1419763,1421007,1421280],[311189,311881,312362,312213,312821]];
const second=[[3347803,3350290],[1416350,1418883],[1572332,1573792],[347275,347695]];
const brackets=[[3028694,3027600],[1287947,1283252],[1431708,1426495],[315014,313318]];
const cases=[
 ["024-A-033_40°C/75% RH-6M",5427,[401105,1102649,1450869,314442],[13.1,85.9,101.8,101.3]],
 ["024-A-033_25°C/60% RH-6M",5445,[1327549,1158924,1464806,317607],[43.2,90,102.4,102]],
 ["024-A-033_30°C/65% RH-6M",5409,[1083352,1138036,1457357,314971],[35.4,89,102.5,101.8]],
 ["024-A-005_25°C/60% RH-6M",5400,[1162137,1068750,1454843,322175]],
 ["2008172/EXP/002_RT",5460.8,[1768713,1169317,1409727,304743],[57.3,90.5,98.3,97.6]],
 ["2008172/EXP/003_RT",5488,[2761133,1276380,1456892,314237],[89,98.3,101,100.1]],
 ["024-A-056_RT",5539.9,[1532497,1189684,1467561,327102],[49,90.8,100.8,103.2]],
];
function source(){return {_id:"1234567890abcdef12345678",filename:"assay.pdf",variables:ASSAY_COMPONENTS.flatMap((component,i)=>[
 ...standards[i].map((area,j)=>({component,variable:"Standard Solution-1",inj:j+1,area:String(area)})),
 ...second[i].map((area,j)=>({component,variable:"Standard Solution-2",inj:j+1,area:String(area)})),
 ...brackets[i].map(area=>({component,variable:"B.Standard",inj:1,area:String(area)})),
 ...cases.map(([variable,,areas])=>({component,variable,inj:1,area:String(areas[i])})),
])};}
function complete(report){
 const r=createReportForm(report);r.analysedBy="Analyst";r.checkedBy="Reviewer";
 r.components.forEach((c,i)=>{c.weights={Ws:[120.23,50.75,120.2,30.4][i],V1:i===0?100:250,V2:i===0?10:5,V3:100,V4:1,V5:1,AW:1080,LC:[6,.5,1.2,.3][i],P:[99.5,98.8,99.9,99.7][i],Ws2:[132.56,55.65,132.12,33.55][i]};});
 r.tests.forEach(t=>{t.weights={sampleWeight:cases.find(v=>v[0]===t.sourceName)[1],V6:250,V7:1,V8:1,V9:1,V10:1,V11:1,V12:1};});
 return recalculateForm(r);
}
const original={findById:Variables.findById,save:AssayReport.prototype.save,find:Report.find,assayFind:AssayReport.find};
afterEach(()=>{Variables.findById=original.findById;AssayReport.prototype.save=original.save;Report.find=original.find;AssayReport.find=original.assayFind;});
test("assay groups five unique batches while retaining three conditions in one report and component-specific standards",()=>{
 const result=mapSavedVariables(source());assert.equal(result.reportType,"assay");assert.equal(result.reports.length,5);
 assert.equal(result.reports[0].tests.length,3);assert.equal(result.reports[0].components.length,4);
 result.reports[0].components[0].standard[0].area="1";
 assert.equal(result.reports[1].components[0].standard[0].area,"3037809");
});
test("assay grouping handles variable batch counts, documented names, repeated test injections and dynamic components",()=>{
 const component="Additional component";
 const variables=source().variables.filter(v=>v.component===ASSAY_COMPONENTS[0]&&/Standard/.test(v.variable)).map(v=>({...v,component}));
 for(let batch=1;batch<=23;batch++)for(const condition of ["Initial","1M-40C/75%RH"])for(const inj of [1,2])
  variables.push({component,variable:`031-A-${String(batch).padStart(3,"0")}-${condition}--1`,inj,area:"100"});
 const mapped=mapSavedVariables({...source(),variables});
 assert.equal(mapped.reports.length,23);assert.ok(mapped.reports.every(r=>r.components.length===1&&r.tests.length===4));
 assert.deepEqual(mapped.reports[0].tests.map(t=>t.inj),[1,2,1,2]);
 assert.equal(new Set(mapped.reports.flatMap(r=>r.tests.flatMap(t=>t.readings.map(v=>v.sourceKey)))).size,92);
 assert.equal(mapped.reports[0].batchNo,"031-A-001");
});
test("missing standard injections have editable empty slots while their averages remain incomplete",()=>{
 const saved=source();saved.variables=saved.variables.filter(v=>!(v.component===ASSAY_COMPONENTS[0]&&v.variable==="Standard Solution-2"&&v.inj===2));
 const report=mapSavedVariables(saved).reports[0];assert.equal(report.components[0].standard2.length,2);
 assert.equal(report.components[0].standard2[1].area,"");assert.equal(report.components[0].averageArea2,null);
});
test("unrecognized reference names stay warnings and cannot be reassigned as batch tests",()=>{
 const saved=source();saved.variables.push({component:ASSAY_COMPONENTS[0],variable:"Standard solution Day-1 Benchtop",inj:1,area:"100"});
 const mapped=mapSavedVariables(saved);assert.equal(mapped.reports.length,5);assert.equal(mapped.unmappedVariables.length,1);
 assert.equal(assayMappingRows(mapped.reports).some(r=>r.reading.variable.includes("Benchtop")),false);
 assert.deepEqual(assayProblems(complete(mapped.reports[0])),[]);
});
test("all supplied assay and similarity examples match their workbook cached results",async()=>{
 for(const draft of mapSavedVariables(source()).reports){
  const r=complete(draft);assert.deepEqual(assayProblems(r),[]);
  assert.deepEqual(r.components.map(c=>c.averageArea),["3041640","1280837","1419709","312093"]);
  assert.deepEqual(r.components.map(c=>c.similarityFactor),["1.00","1.01","1.01","1.01"]);
  for(const t of r.tests){const expected=cases.find(v=>v[0]===t.sourceName)[3];if(expected)assert.deepEqual(ASSAY_COMPONENTS.map(c=>Number(t.results[c])),expected);}
  await new AssayReport(toReportPayload(r)).validate();
 }
 const r=complete(mapSavedVariables(source()).reports[0]);
 assert.equal(r.statistics["Ascorbic acid"].average,"30.6");assert.equal(r.statistics["Ascorbic acid"].standardDeviation,"15.6");assert.equal(r.statistics["Ascorbic acid"].rsdPercent,"51.0");
 r.tests[0].weights.sampleWeight="";assert.equal(calculateAssayReport(r).tests[0].results["Ascorbic acid"],null);
 assert.ok(assayProblems(r).length);
});
test("assay result means round exact decimal halves up",()=>{
 const r=complete(mapSavedVariables(source()).reports[0]);
 const c=r.components[0];c.standard.forEach(row=>row.area="100");
 for(const key of Object.keys(c.weights))c.weights[key]="1";
 r.components=[c];r.tests=r.tests.slice(0,2);
 r.tests.forEach((t,i)=>{t.readings=[{component:c.name,area:i?"460":"450"}];for(const key of Object.keys(t.weights))t.weights[key]="1";});
 const result=calculateAssayReport(r);
 assert.deepEqual(result.tests.map(t=>t.results[c.name]),["4.5","4.6"]);
 assert.equal(result.statistics[c.name].average,"4.6");
});
test("measured zero assay AREAs calculate as zero while unreferenced components require mapping",()=>{
 const report=complete(mapSavedVariables(source()).reports[0]);report.tests[0].readings[0].area="0";
 assert.equal(calculateAssayReport(report).tests[0].results[ASSAY_COMPONENTS[0]],"0.0");
 assert.deepEqual(assayProblems(report),[]);
 report.tests[0].readings.push({component:"No reference",area:"100"});
 assert.ok(assayProblems(report).some(p=>p.includes("component with reference standards")));
});
test("assay report saves via the existing endpoint and recalculates stale client results",async()=>{
 AssayReport.find=()=>({lean:async()=>[]});
 Variables.findById=()=>({lean:async()=>source()});let saved;
 AssayReport.prototype.save=async function(){await this.validate();saved=this.toObject();return this;};
 const payload=toReportPayload(complete(mapSavedVariables(source()).reports[0]));payload.tests[0].results["Ascorbic acid"]="999";
 const res={status(code){this.code=code;return this;},json(body){this.body=body;return this;}};
 await createReport({body:{report:payload}},res);assert.equal(res.code,201,JSON.stringify(res.body));assert.equal(saved.tests[0].results["Ascorbic acid"],"13.1");
 Report.find=()=>({sort:()=>({lean:async()=>[saved]})});
 await getAllReports({query:{}},res);assert.equal(res.body.reports[0].reportType,"assay");
 assert.equal(res.body.reports[0].tests[0].results["Ascorbic acid"],"13.1");
});
test("reviewed assay tests can move to a newly created batch report and save with source keys",async()=>{
 Variables.findById=()=>({lean:async()=>source()});AssayReport.find=()=>({lean:async()=>[]});let saved;
 AssayReport.prototype.save=async function(){await this.validate();saved=this.toObject();return this;};
 let reports=mapSavedVariables(source()).reports.map(complete);
 reports=addAssayDraft(reports,"Reviewed batch");const destination=reports.at(-1);
 for(const row of assayMappingRows(reports).filter(r=>r.test.name===reports[0].tests[0].name)){
  reports=moveAssayReading(reports,[],row.id,reportKey(destination),"Reviewed condition",row.reading.component).reports;
 }
 const payload=toReportPayload(reports.at(-1));payload.condition="Reviewed condition";payload.pack="Reviewed pack";
 const res={status(code){this.code=code;return this;},json(body){this.body=body;return this;}};
 await createReport({body:{report:payload}},res);
 assert.equal(res.code,201,JSON.stringify(res.body));assert.equal(saved.batchNo,"Reviewed batch");
 assert.equal(saved.condition,"Reviewed condition");assert.equal(saved.pack,"Reviewed pack");
 assert.equal(saved.readingKeys.length,4);assert.equal(saved.tests[0].name,"Reviewed condition");
 assert.equal(saved.tests[0].results["Ascorbic acid"],"13.1");
 AssayReport.find=()=>({lean:async()=>[saved]});
 await createReport({body:{report:payload}},res);assert.equal(res.code,409);
});
test("assay save rejects reference readings and foreign or repeated source keys",async()=>{
 Variables.findById=()=>({lean:async()=>source()});AssayReport.find=()=>({lean:async()=>[]});
 AssayReport.prototype.save=async()=>{throw new Error("Invalid mappings must not save");};
 const base=toReportPayload(complete(mapSavedVariables(source()).reports[0]));
 for(const change of [
  p=>p.tests[0].readings.push({...p.tests[0].readings[0]}),
  p=>p.tests[0].readings[0].sourceKey="foreign",
  p=>Object.assign(p.tests[0].readings[0],p.components[0].standard[0]),
 ]){
  const payload=structuredClone(base);change(payload);
  const res={status(code){this.code=code;return this;},json(body){this.body=body;return this;}};
  await createReport({body:{report:payload}},res);assert.equal(res.code,422,JSON.stringify(res.body));
 }
});
test("assay PDF and Excel include four-component calculations and all conditions",async()=>{
 const r=complete(mapSavedVariables(source()).reports[0]);
 r.condition="Reviewed stability";r.pack="Reviewed packaging";
 const pdf=await createReportsPdf([r]);assert.equal((pdf.toString('latin1').match(/\/Type\s*\/Page\b/g)??[]).length,2);
 assert.ok(pdf.includes(Buffer.from("13.1")));
 const book=new ExcelJS.Workbook();await book.xlsx.load(await createReportsExcel([r]));
 const values=[];book.worksheets[0].eachRow(row=>row.eachCell(c=>values.push(c.value)));
 assert.ok(values.includes(13.1));assert.ok(values.includes("024-A-033_30°C/65% RH-6M"));
 assert.ok(values.includes("Reviewed stability"));assert.ok(values.includes("Reviewed packaging"));
 assert.ok(JSON.stringify(book.worksheets[0].getCell("B41").note).includes("Similarity ="));
});
test("large assay reports export every test without a fixed two-page limit",async()=>{
 const r=complete(mapSavedVariables(source()).reports[0]);
 r.tests=Array.from({length:35},(_,i)=>({...structuredClone(r.tests[0]),name:"Repeated test "+(i+1)}));
 const report=calculateAssayReport(r),pdf=await createReportsPdf([report]);
 assert.ok((pdf.toString("latin1").match(/\/Type\s*\/Page\b/g)??[]).length>2);
 assert.ok(pdf.includes(Buffer.from("Repeated test 35")));
 const book=new ExcelJS.Workbook();await book.xlsx.load(await createReportsExcel([report]));
 const values=[];book.worksheets[0].eachRow(row=>row.eachCell(c=>values.push(c.value)));
 assert.equal(values.filter(v=>v==="Repeated test 35").length,2); // Observations combine weights and AREAs.
});
