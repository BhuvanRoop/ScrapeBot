import assert from "node:assert/strict";
import {afterEach,test} from "node:test";
import ExcelJS from "exceljs";
import Variables from "../models/variables.js";
import Report from "../models/report.js";
import {mapSavedVariables} from "../services/reportPrefill.js";
import {saveExtractedVariables,createReport} from "../controllers/reportControllers.js";
import {getAllReports} from "../controllers/reportCollectionControllers.js";
import {createReportsPdf,createReportsExcel} from "../services/reportExport.js";
import {averageStandardArea,calculateSimilarityFactor,calculateReportResults,STANDARD2_FIELDS} from "../../shared/dissolution.js";
import {SIMILARITY_FORMULA} from "../../shared/reportLayout.js";
import {createReportForm,recalculateForm,getReportProblems,toReportPayload} from "../../frontend/src/utils/reportForm.js";
import {dateText} from "../../shared/dates.js";

const id="1234567890abcdef12345678";
function extraction() {
  return {_id:id,filename:"similarity.pdf",variables:[
    ...[1275852,1282665,1291781,1291025,1289286].map((area,index)=>({variable:"Standard_Solution_1",inj:index+1,area:String(area)})),
    {variable:"Standard_Solution_2",inj:2,area:"1385211"},
    {variable:"Standard_Solution_2",inj:1,area:"1386808"},
    {variable:"B.Standard-1",inj:1,area:"1286000"},
    {variable:"031-A-001_Initial_1hr_1",inj:1,area:"180000"},
    {variable:"031-A-002_Initial_1hr_1",inj:1,area:"190000"},
  ]};
}
function form(source=extraction()) {
  const result=createReportForm(mapSavedVariables(source).reports[0]);
  result.weightsAndDilutions={P:"96.6",Ws:"51.65",V1:"100",V2:"5",V3:"50",Tv:"900",L:"45",V5:"1",V4:"1"};
  result.standard2.weightsAndDilutions={P:"96.6",Ws:"56",V1:"100",V2:"5",V3:"50"};
  result.analysedBy="Analyst";result.checkedBy="Reviewer";
  return recalculateForm(result);
}
const originals={create:Variables.create,findById:Variables.findById,save:Report.prototype.save,find:Report.find};
afterEach(()=>{Variables.create=originals.create;Variables.findById=originals.findById;Report.prototype.save=originals.save;Report.find=originals.find;});
const response=()=>({code:200,status(code){this.code=code;return this;},json(body){this.body=body;return this;}});

test("both standard names survive Variables persistence and prefill shares two sorted STD-2 injections across batches",async()=>{
  let saved;
  Variables.create=async data=>{
    const document=new Variables(data);await document.validate();saved=document.toObject();return document;
  };
  const res=response();await saveExtractedVariables({body:{reports:[extraction()]}},res);
  assert.equal(res.code,201);
  assert.equal(saved.variables.filter(row=>row.variable==="Standard_Solution_1").length,5);
  assert.equal(saved.variables.filter(row=>row.variable==="Standard_Solution_2").length,2);
  const mapped=mapSavedVariables(saved);
  assert.equal(mapped.reports.length,2);
  assert.ok(!mapped.unmappedVariables.some(row=>row.variable==="Standard_Solution_2"));
  for(const report of mapped.reports){
    assert.deepEqual(report.standard2.readings.map(row=>row.inj),[1,2]);
    assert.equal(report.standard2.averageArea,"1386009.5");
  }
  mapped.reports[0].standard2.readings[0].area="123";
  assert.equal(mapped.reports[1].standard2.readings[0].area,"1386808");
});

test("screenshot values give an exact two-injection mean and similarity 0.99 without premature rounding",()=>{
  const result=form();
  assert.equal(result.standard.averageArea,"1286121.8");
  assert.equal(result.standard2.averageArea,"1386009.5");
  assert.equal(result.similarityFactor,"0.99");
  assert.deepEqual(getReportProblems(result),[]);
  assert.equal(calculateSimilarityFactor("100","100.5","1","1"),"1.01");
  assert.equal(calculateSimilarityFactor("100","100.499","1","1"),"1.00");
  assert.equal(averageStandardArea([{inj:1,area:"1,386,808"},{inj:2,area:"1385211"}],2),"1386009.5");
  const changed=structuredClone(result);changed.standard2.weightsAndDilutions.Ws="112";
  assert.equal(recalculateForm(changed).similarityFactor,"0.50");
  changed.standard2.weightsAndDilutions.Ws="";
  assert.equal(recalculateForm(changed).similarityFactor,"");
  changed.standard2.readings[0].area="";
  const cleared=recalculateForm(changed);
  assert.equal(cleared.standard2.averageArea,"");
  assert.equal(cleared.similarityFactor,"");
  assert.equal(cleared.timePoints[0].drugDissolvedPercent.unit1,result.timePoints[0].drugDissolvedPercent.unit1);
});

test("missing and duplicate STD-2 readings remain reviewable instead of selecting an arbitrary AREA",()=>{
  const source=extraction();source.variables=source.variables.filter(row=>row.variable!=="Standard_Solution_2" || row.inj===1);
  let mapped=mapSavedVariables(source);
  assert.deepEqual(mapped.reports[0].standard2.readings.map(row=>[row.inj,row.area]),[[1,"1386808"],[2,null]]);
  assert.equal(mapped.reports[0].standard2.averageArea,null);
  source.variables.push({variable:"STD-2",inj:1,area:"999"});
  mapped=mapSavedVariables(source);
  assert.equal(mapped.reports[0].standard2.readings.length,3);
  assert.equal(mapped.reports[0].standard2.averageArea,null);
  assert.ok(mapped.reports[0].warnings.some(value=>value.includes("Standard Solution-2")));
  assert.equal(averageStandardArea([{inj:1,area:"100"},{inj:1,area:"200"}],2),null);
  assert.equal(calculateSimilarityFactor("100","200","1","0"),null);
});

test("each required STD-2 parameter and exactly two valid injection AREAs are enforced in form and schema",async()=>{
  for(const key of STANDARD2_FIELDS){
    const result=form();result.standard2.weightsAndDilutions[key]="";
    assert.ok(getReportProblems(result).some(value=>value.startsWith("Standard 2 "+key)));
    await assert.rejects(new Report(toReportPayload(result)).validate(),/required/);
    result.standard2.weightsAndDilutions[key]="0";
    await assert.rejects(new Report(toReportPayload(result)).validate(),/greater than zero/);
  }
  for(const readings of [[{variable:"STD-2",inj:1,area:"100"}],
    [{variable:"STD-2",inj:1,area:"100"},{variable:"STD-2",inj:1,area:"200"}]]){
    const result=form();result.standard2.readings=readings;
    assert.ok(getReportProblems(result).some(value=>value.includes("exactly two")));
    await assert.rejects(new Report(toReportPayload(result)).validate(),/exactly two|averageArea/);
  }
});

test("backend recalculates and persists STD-2 and similarity then returns them in saved reports",async()=>{
  Variables.findById=()=>({lean:async()=>extraction()});
  let saved;
  Report.prototype.save=async function(){await this.validate();saved=this.toObject();return this;};
  const payload=toReportPayload(form());payload.similarityFactor="999";payload.standard2.averageArea="999";
  const res=response();await createReport({body:{report:payload}},res);
  assert.equal(res.code,201,JSON.stringify(res.body));
  assert.equal(saved.standard2.averageArea.toString(),"1386009.5");
  assert.equal(saved.similarityFactor.toString(),"0.99");
  assert.equal(saved.standard2.weightsAndDilutions.Ws.toString(),"56");
  Report.find=()=>({sort:()=>({lean:async()=>[saved]})});
  const list=response();await getAllReports({query:{}},list);
  assert.equal(list.body.reports[0].similarityFactor,"0.99");
  assert.equal(list.body.reports[0].standard2.readings[1].area,"1385211");
  delete payload.standard2;
  const missing=response();await createReport({body:{report:payload}},missing);
  assert.equal(missing.code,422);
});

test("PDF and Excel include both standard sections, STD-2 average and two-decimal similarity; legacy reports stay readable",async()=>{
  const report=toReportPayload(form());
  const pdf=await createReportsPdf([report]);
  assert.ok(pdf.includes(Buffer.from("STANDARD 2 AREA")));
  assert.ok(pdf.includes(Buffer.from("Similarity factor =")));
  assert.ok(pdf.includes(Buffer.from("0.99")));
  const workbook=new ExcelJS.Workbook();await workbook.xlsx.load(await createReportsExcel([report]));
  const cells=[];workbook.worksheets[0].eachRow(row=>row.eachCell(cell=>cells.push(cell)));
  for(const value of ["STANDARD 2 - Weights and dilution details",SIMILARITY_FORMULA,"SIMILARITY FACTOR",1386009.5,1386808,1385211]){
    assert.ok(cells.some(cell=>cell.value===value),String(value));
  }
  assert.ok(cells.some(cell=>cell.value===0.99 && cell.numFmt==="0.00"));
  delete report.standard2;delete report.similarityFactor;
  const legacy=calculateReportResults(report);
  assert.equal(legacy.similarityFactor,null);
  assert.equal(legacy.timePoints[0].drugDissolvedPercent.unit1,report.timePoints[0].drugDissolvedPercent.unit1);
  assert.ok((await createReportsPdf([legacy])).subarray(0,4).equals(Buffer.from("%PDF")));
});

test("reviewed Pack and day-first dates survive saving, reloading and both exports without falling back to source metadata",async()=>{
  const source=extraction();
  source.variables.find(row=>row.variable.startsWith("031-A-001_")).variable="031-A-001-Initial-PVC/Aclar-1HOURS-1";
  Variables.findById=()=>({lean:async()=>source});
  let saved;
  Report.prototype.save=async function(){await this.validate();saved=this.toObject();return this;};
  const dates={analysisDate:"03-11-2026",useBefore:"04-12-2027",analysedDate:"05-11-2026",checkedDate:"06-11-2026"};
  for(const pack of ["Reviewed HDPE pack",""]){
    const draft=form(source);
    assert.equal(draft.pack,"PVC/ACLAR");
    const originalKey=draft.sourceReportKey;
    Object.assign(draft,dates,{pack});
    const payload=toReportPayload(draft);
    assert.equal(payload.pack,pack);
    // The API also accepts DD-MM-YYYY directly, even if the client did not normalize it.
    Object.assign(payload,dates);
    const res=response();await createReport({body:{report:payload}},res);
    assert.equal(res.code,201,JSON.stringify(res.body));
    assert.equal(saved.pack,pack);
    assert.equal(saved.sourceReportKey,originalKey);
    for(const [key,value] of Object.entries(dates)) assert.equal(dateText(saved[key]),value);
    Report.find=()=>({sort:()=>({lean:async()=>[saved]})});
    const list=response();await getAllReports({query:{}},list);
    const loaded=list.body.reports[0];
    assert.equal(loaded.pack,pack);
    const reloaded=createReportForm(loaded);
    for(const [key,value] of Object.entries(dates)) assert.equal(reloaded[key],value);
    const pdf=await createReportsPdf([loaded]);
    for(const value of Object.values(dates)) assert.ok(pdf.includes(Buffer.from(value)),value);
    assert.ok(!pdf.includes(Buffer.from("PVC/ACLAR")));
    if(pack) assert.ok(pdf.includes(Buffer.from(pack)));
    const workbook=new ExcelJS.Workbook();await workbook.xlsx.load(await createReportsExcel([loaded]));
    const values=[];workbook.worksheets[0].eachRow(row=>row.eachCell(cell=>values.push(String(cell.value??""))));
    for(const value of Object.values(dates)) assert.ok(values.includes(value),value);
    assert.ok(!values.some(value=>value.includes("PVC/ACLAR")));
    if(pack) assert.ok(values.some(value=>value.includes(pack)));
    const invalid=response();await createReport({body:{report:{...payload,analysisDate:"31-02-2026"}}},invalid);
    assert.equal(invalid.code,422);
    assert.equal(invalid.body.errors[0].path,"analysisDate");
  }
});
