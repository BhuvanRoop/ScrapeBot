import assert from "node:assert/strict";
import {test} from "node:test";
import {parseVariableName,reportKey} from "../../shared/reportNames.js";
import {mapSavedVariables} from "../services/reportPrefill.js";
import {createReportForm,toReportPayload} from "../../frontend/src/utils/reportForm.js";
import {getMappedReadings,moveMappedReading,removeBatchReport} from "../../frontend/src/utils/reportMapping.js";
import Report from "../models/report.js";
import Variables from "../models/variables.js";
import {createReport} from "../controllers/reportControllers.js";
import {createReportsExcel,createReportsPdf} from "../services/reportExport.js";
import ExcelJS from "exceljs";

test("standard and bracket aliases include the procedure and every previous spelling",()=>{
  for(const name of ["STD-1","STANDARD-1","Standard solution-1","Standard_Solution_1"]){
    assert.deepEqual(parseVariableName(name),{kind:"standard",number:1},name);
  }
  for(const name of ["BKT STD-2","BKT_STD_2","B.STD-2","B.Standard-2","B.Standard -2","B.Standard 2"]){
    assert.deepEqual(parseVariableName(name),{kind:"bracket",number:2},name);
  }
  assert.equal(parseVariableName("Standard solution Day-1 Benchtop"),null);
});

test("procedure dissolution names parse batch, stability, pack, decimal hours and minutes from the right",()=>{
  const conditions=["Initial","1M-40C/75%RH","3M-60C","6M-30C/65%RH","1M-25C/60%RH"];
  const packs=["Glass bottle","HDPE bottle","PVC/ACLAR","ALU/ALU"];
  for(const condition of conditions)for(const pack of packs)for(const [time,number,unit]of [["5MIN",5,"minutes"],["120MIN",120,"minutes"],["0.25HOURS",0.25,"hours"],["24HOURS",24,"hours"]]){
    const name="031-A-001-"+condition+"-"+pack+"-"+time+"-6";
    assert.deepEqual(parseVariableName(name),{kind:"dissolution",batchNo:"031-A-001",condition,pack,timeValue:number,timeUnit:unit,unit:6},name);
  }
  assert.equal(parseVariableName("031-A-001-1M-40C/75%-PVC/Aclar-0.5HOURS-1").condition,"1M-40C/75%RH");
});

test("legacy underscore names retain complete batch labels and RT/Initial conditions",()=>{
  for(const [name,batch,condition]of [["030_A_016_RT_1hr_1","030_A_016","RT"],
    ["1350518_RT_12hr_3","1350518","RT"],["1340298_Initial_2hr_1 (15mg)","1340298","Initial"],
    ["030-A-011_15mins_2","030-A-011",""]]){
    const parsed=parseVariableName(name);assert.equal(parsed.kind,"dissolution");
    assert.equal(parsed.batchNo,batch);assert.equal(parsed.condition,condition);
  }
});

test("assay names are recognized without manufacturing a dissolution time point",()=>{
  for(const name of ["031-A-001","031-A-001-Initial--1","031-A-001-1M-40C/75%RH--1",
    "031-A-001-1M-40C/75%RH-PVC/Aclar--1"]){
    const parsed=parseVariableName(name);assert.equal(parsed.kind,"assay");
    assert.equal(parsed.batchNo,"031-A-001");assert.ok(!("timeValue" in parsed));
  }
});

function savedVariables(){
  return {_id:"1234567890abcdef12345678",filename:"naming.pdf",variables:[
    ...[100,110,120,130,140].map((area,index)=>({variable:"STD-1",inj:index+1,area:String(area)})),
    ...[150,160].map((area,index)=>({variable:"STD-2",inj:index+1,area:String(area)})),
    {variable:"B.Standard -2",inj:1,area:"120"},{variable:"BKT STD-1",inj:1,area:"121"},
    {variable:"031-A-001-Initial-5MIN-1",inj:1,area:"10"},
    {variable:"031-A-001-1M-40C/75%RH-PVC/Aclar-5MIN-1",inj:1,area:"20"},
    {variable:"031-A-001-1M-40C/75%RH-ALU/ALU-0.25HOURS-1",inj:1,area:"30"},
    {variable:"031-A-001-1M-40C/75%RH-PVC/Aclar--1",inj:1,area:"40"},
  ]};
}

test("same batch has independent dissolution drafts for different stability conditions and packs",()=>{
  const mapped=mapSavedVariables(savedVariables());
  assert.equal(mapped.reports.length,3);
  assert.equal(new Set(mapped.reports.map(reportKey)).size,3);
  assert.deepEqual(mapped.reports.map(report=>report.batchNo),["031-A-001","031-A-001","031-A-001"]);
  assert.deepEqual(mapped.reports.map(report=>report.timePoints[0].testAreas.unit1),["10","20","30"]);
  assert.ok(mapped.reports.every(report=>report.standard.averageArea==="120"));
  assert.ok(mapped.reports.every(report=>report.bracketingStandards[0].number===1));
  assert.equal(mapped.unmappedVariables.length,1);
  assert.match(mapped.unmappedVariables[0].reason,/Assay reading/);
  assert.ok(mapped.reports.every(report=>report.issues.length===0));
  assert.throws(()=>mapSavedVariables(savedVariables(),"031-A-001,031-A-001,031-A-001"),/exactly once/);
  const reordered=mapSavedVariables(savedVariables(),[...mapped.sampleOrder].reverse().join(","));
  assert.equal(reordered.reports[0].pack,"ALU/ALU");
});

test("common mapping selects a stability/pack draft explicitly and deleting it preserves the other drafts",()=>{
  const reports=mapSavedVariables(savedVariables()).reports.map(createReportForm);
  const rows=getMappedReadings(reports);
  assert.equal(new Set(rows.map(row=>row.id)).size,3);
  assert.throws(()=>removeBatchReport(reports,[],"031-A-001"),/specific stability/);
  const source=rows.find(row=>row.reading.area==="30");
  const target=reports.find(report=>report.pack==="PVC/ACLAR");
  const moved=moveMappedReading(reports,[],source.id,reportKey(target));
  const destination=moved.reports.find(report=>reportKey(report)===reportKey(target));
  assert.equal(destination.timePoints.length,2);
  assert.equal(destination.pack,"PVC/ACLAR");
  const removed=removeBatchReport(moved.reports,[],reportKey(target));
  assert.equal(removed.reports.length,2);
  assert.equal(removed.unassignedReadings.length,2);
  const payload=toReportPayload(destination);
  assert.equal(payload.condition,"1M-40C/75%RH");assert.equal(payload.pack,"PVC/ACLAR");
  assert.equal(payload.sourceReportKey,reportKey(target));
});

test("stability and pack survive validation/save and appear in separate Excel/PDF sheets",async()=>{
  const originalFind=Variables.findById,originalSave=Report.prototype.save;
  const inserted=[];
  try{
    Variables.findById=()=>({lean:async()=>savedVariables()});
    Report.prototype.save=async function(){await this.validate();inserted.push(this.toObject());return this;};
    const drafts=mapSavedVariables(savedVariables()).reports.map(createReportForm);
    const response=()=>({status(code){this.code=code;return this;},json(body){this.body=body;return this;}});
    for(const draft of drafts){
      draft.weightsAndDilutions={P:"96.6",Ws:"56.9",V1:"100",V2:"3",V3:"100",V4:"1",V5:"1",Tv:"900",L:"15"};
      draft.standard2.weightsAndDilutions={P:"96.6",Ws:"56",V1:"100",V2:"5",V3:"50"};
      draft.analysedBy="Analyst";draft.checkedBy="Reviewer";
      const res=response();await createReport({body:{report:toReportPayload(draft)}},res);
      assert.equal(res.code,201,JSON.stringify(res.body));
    }
    assert.equal(inserted.length,3);
    assert.deepEqual(inserted.map(report=>report.pack),["","PVC/ACLAR","ALU/ALU"]);
    assert.equal(new Set(inserted.map(reportKey)).size,3);
    const invalid=response();await createReport({body:{report:{...toReportPayload(drafts[0]),sourceReportKey:"wrong-group"}}},invalid);
    assert.equal(invalid.code,422);
    const excel=await createReportsExcel(drafts);
    const book=new ExcelJS.Workbook();await book.xlsx.load(excel);
    assert.equal(book.worksheets.length,3);
    const cells=[];book.worksheets[1].eachRow(row=>row.eachCell(cell=>cells.push(String(cell.value??""))));
    assert.ok(cells.includes("1M-40C/75%RH | PVC/ACLAR"));
    const pdf=await createReportsPdf(drafts);
    assert.ok(pdf.includes(Buffer.from("PVC/ACLAR")));
    assert.ok(pdf.includes(Buffer.from("ALU/ALU")));
  }finally{Variables.findById=originalFind;Report.prototype.save=originalSave;}
});
