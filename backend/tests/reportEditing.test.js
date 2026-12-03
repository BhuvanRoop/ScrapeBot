import assert from "node:assert/strict";
import {test,before,after,afterEach} from "node:test";
import express from "express";
import jwt from "jsonwebtoken";
import ExcelJS from "exceljs";
import Report from "../models/report.js";
import AssayReport from "../models/assayReport.js";
import {verifyJWT} from "../middleware/verifyJWT.js";
import {getSavedReport,updateSavedReport} from "../controllers/reportEditControllers.js";
import {getAllReports,exportReportsPdf,exportReportsExcel} from "../controllers/reportCollectionControllers.js";
import {serializeReport} from "../services/reportQuery.js";
import {createReportForm,toReportPayload} from "../../frontend/src/utils/reportForm.js";
import {calculateReportResults} from "../../shared/dissolution.js";
import {calculateAssayReport} from "../../shared/assay.js";

const id="1234567890abcdef12345680",sourceId="1234567890abcdef12345678";
const originals={findById:Report.findById,update:Report.findOneAndUpdate,assayUpdate:AssayReport.findOneAndUpdate,
  assayFind:AssayReport.find,find:Report.find,secret:process.env.ACCESS_TOKEN_SECRET};
let current,updates,assayFilters,simulateRace=false,server,url;
function dissolution(){return serializeReport(new Report(calculateReportResults({
  _id:id,sourceVariablesId:sourceId,sampleNumber:1,batchNo:"030-A-001",sourceBatchNo:"030-A-001",sourceReportKey:"030-A-001|Initial|",
  condition:"Initial",pack:"Pack",analysisDate:"2026-11-03",useBefore:"2027-02-19",
  standard:{readings:[1,2,3,4,5].map(inj=>({variable:"STD-1",inj,area:"1000"})),averageArea:"1000"},
  standard2:{readings:[1,2].map(inj=>({variable:"STD-2",inj,area:"1100"})),averageArea:"1100",
    weightsAndDilutions:{P:"99",Ws:"11",V1:"100",V2:"5",V3:"50"}},
  bracketingStandards:[{variable:"B.Standard-1",number:1,inj:1,area:"1001"}],
  weightsAndDilutions:{P:"99",Ws:"10",V1:"100",V2:"5",V3:"50",V4:"1",V5:"1",Tv:"900",L:"15"},
  timePoints:[{timeValue:1,timeUnit:"hours",readings:[{variable:"030-A-001_1hr_1",inj:1,unit:1,area:"200"}]}],
  analysedBy:"Analyst",checkedBy:"Reviewer",analysedDate:"2026-11-04",checkedDate:"2026-11-05",
})).toObject());}
function assay(){return serializeReport(new AssayReport(calculateAssayReport({
  _id:id,reportType:"assay",sourceVariablesId:sourceId,sourceReportKey:"assay|030-A-001",sourceBatchNo:"030-A-001",batchNo:"030-A-001",sampleNumber:1,
  components:[{name:"API",standard:[1,2,3,4,5].map(inj=>({variable:"STD-1",inj,area:"1000"})),
    standard2:[1,2].map(inj=>({variable:"STD-2",inj,area:"1100"})),brackets:[{variable:"B.Standard-1",inj:1,area:"1001"}],
    weights:{Ws:"10",Ws2:"11",V1:"100",V2:"5",V3:"50",V4:"1",V5:"1",AW:"100",LC:"1",P:"99"},useBefore:"19-02-2027"}],
  tests:[{name:"030-A-001_RT",weights:{sampleWeight:"5000",V6:"250",V7:"1",V8:"1",V9:"1",V10:"1",V11:"1",V12:"1"},
    readings:[{variable:"030-A-001_RT",inj:1,area:"200",component:"API",sourceKey:"test-reading"}]}],
  analysedBy:"Analyst",checkedBy:"Reviewer",analysisDate:"2026-11-03",readingKeys:["test-reading"],resultPlaces:1,
})).toObject());}
function mocks(record=dissolution()){
  current=record;updates=[];assayFilters=[];simulateRace=false;
  Report.findById=()=>({lean:async()=>current?structuredClone(current):null});
  AssayReport.find=filter=>{assayFilters.push(filter);return {lean:async()=>[]};};
  const update=(filter,change)=>({lean:async()=>{
    updates.push({filter,change});if(simulateRace)return null;
    const oldHistory=current.editHistory??[];
    current=serializeReport({...current,...change.$set,revision:(current.revision??0)+1,editHistory:[...oldHistory,change.$push.editHistory]});
    for(const key of Object.keys(change.$unset??{}))delete current[key];
    return structuredClone(current);
  }});
  Report.findOneAndUpdate=update;AssayReport.findOneAndUpdate=update;
}
const res=()=>({status(code){this.code=code;return this;},json(body){this.body=body;return this;},
  setHeader(){},send(body){this.body=body;return this;}});
const payload=()=>({report:toReportPayload(createReportForm(current)),remarks:"Corrected test AREA",revision:current.revision??0});
before(async()=>{
  process.env.ACCESS_TOKEN_SECRET="report-edit-test-secret";
  const app=express();app.use(express.json());app.use(verifyJWT);app.get("/reports/:id",getSavedReport);app.put("/reports/:id",updateSavedReport);
  server=await new Promise(resolve=>{const s=app.listen(0,"127.0.0.1",()=>resolve(s));});url="http://127.0.0.1:"+server.address().port;
});
after(async()=>{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));
  if(originals.secret===undefined)delete process.env.ACCESS_TOKEN_SECRET;else process.env.ACCESS_TOKEN_SECRET=originals.secret;});
afterEach(()=>{Report.findById=originals.findById;Report.findOneAndUpdate=originals.update;AssayReport.findOneAndUpdate=originals.assayUpdate;AssayReport.find=originals.assayFind;Report.find=originals.find;});
test("JWT user and server time are audited; forged audit entries and timestamps are ignored",async()=>{
  mocks();delete current.revision;const data=payload();data.userName="Forged";data.editedAt="2000-01-01";
  data.report.editHistory=[{userCode:"Forged",remarks:"Injected"}];data.report.timePoints[0].readings[0].area="300";
  data.report.timePoints[0].drugDissolvedPercent.unit1="999";
  const token=jwt.sign({code:"USER-7",name:"Bhuvan"},process.env.ACCESS_TOKEN_SECRET,{expiresIn:"5m"});
  const start=Date.now();const response=await fetch(url+"/reports/"+id,{method:"PUT",headers:{"Content-Type":"application/json",Authorization:"Bearer "+token},body:JSON.stringify(data)});
  const body=await response.json();assert.equal(response.status,200,JSON.stringify(body));
  const entry=body.report.editHistory[0];assert.equal(entry.userCode,"USER-7");assert.equal(entry.userName,"Bhuvan");
  assert.equal(entry.remarks,"Corrected test AREA");assert.ok(new Date(entry.editedAt).getTime()>=start);
  assert.equal(body.report.editHistory.length,1);assert.equal(body.report.revision,1);
  assert.notEqual(body.report.timePoints[0].drugDissolvedPercent.unit1,"999");
  assert.equal(updates[0].filter.$or[1].revision.$exists,false);
  const read=await fetch(url+"/reports/"+id,{headers:{Authorization:"Bearer "+token}});
  assert.equal((await read.json()).report.editHistory.length,1);
});
test("both report types append edits, recalculate values and preserve previous history",async()=>{
  for(const make of [dissolution,assay]){
    mocks(make());
    for(const [index,user] of ["USER-A","USER-B"].entries()){
      const data=payload();data.remarks="Review "+index;data.report.batchNo="Reviewed batch "+index;
      if(current.reportType==="assay"){data.report.tests[0].readings[0].area=String(300+index);data.report.tests[0].results.API="999";}
      else data.report.weightsAndDilutions.Ws=String(11+index);
      const response=res();await updateSavedReport({params:{id},body:data,user,userName:"Reviewer"},response);
      assert.equal(response.code,200,JSON.stringify(response.body));
      assert.equal(response.body.report.editHistory.length,index+1);assert.equal(response.body.report.batchNo,"Reviewed batch "+index);
    }
    assert.deepEqual(current.editHistory.map(e=>e.userCode),["USER-A","USER-B"]);
    if(current.reportType==="assay"){
      assert.equal(String(assayFilters[0]._id.$ne),id);assert.notEqual(current.tests[0].results.API,"999");
    }
  }
});
test("mandatory remarks, validation, fixed mappings and stale revisions prevent any database write",async()=>{
  for(const change of [p=>p.remarks=" ",p=>p.remarks="a".repeat(2001),p=>p.revision=4,
    p=>p.report.weightsAndDilutions.Ws="",p=>p.report.timePoints[0].readings[0].variable="Foreign variable"]){
    mocks();const data=payload();change(data);const response=res();
    await updateSavedReport({params:{id},body:data,user:"USER-A"},response);
    assert.ok([409,422].includes(response.code),JSON.stringify(response.body));assert.equal(updates.length,0);
  }
  mocks();simulateRace=true;const response=res();await updateSavedReport({params:{id},body:payload(),user:"USER-A"},response);
  assert.equal(response.code,409);assert.equal(current.editHistory.length,0);
});
test("date clearing persists and GET/edit endpoints require a verified login",async()=>{
  mocks();const data=payload();data.report.analysisDate="";const response=res();
  await updateSavedReport({params:{id},body:data,user:"USER-A"},response);
  assert.equal(response.code,200);assert.equal(current.analysisDate,undefined);assert.equal(updates[0].change.$unset.analysisDate,1);
  assert.equal((await fetch(url+"/reports/"+id)).status,401);
  assert.equal((await fetch(url+"/reports/"+id,{method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)})).status,401);
});
test("edit history is listed but never included in PDF or Excel downloads",async()=>{
  const marker="PRIVATE EDIT REMARK 88420";
  for(const record of [dissolution(),assay()]){
    record.editHistory=[{userCode:"PRIVATE USER",userName:"PRIVATE NAME",editedAt:"2026-12-04T10:00:00Z",remarks:marker}];
    Report.find=()=>({sort:()=>({lean:async()=>[record]})});
    const listing=res();await getAllReports({query:{}},listing);assert.equal(listing.body.reports[0].editHistory[0].remarks,marker);
    const pdf=res();await exportReportsPdf({query:{}},pdf);assert.equal(pdf.body.includes(Buffer.from(marker)),false);
    assert.ok(pdf.body.includes(Buffer.from("03/11/2026")));
    const excel=res();await exportReportsExcel({query:{}},excel);const b=new ExcelJS.Workbook();await b.xlsx.load(excel.body);
    const values=[];b.worksheets[0].eachRow(row=>row.eachCell(c=>{
      values.push(String(c.value??""));if(c.note)values.push(JSON.stringify(c.note));
    }));
    assert.ok(values.includes("03/11/2026"));assert.equal(values.some(v=>v.includes(marker)||v.includes("PRIVATE USER")),false);
  }
});
