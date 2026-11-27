import assert from "node:assert/strict";
import {test,before,after,afterEach} from "node:test";
import fs from "node:fs/promises";
import express from "express";
import multer from "multer";
import {uploadFiles} from "../controllers/uploadControllers.js";
import {saveExtractedVariables} from "../controllers/reportControllers.js";
import Variables from "../models/variables.js";
import Report from "../models/report.js";
import {normalizeExtractionOptions} from "../../shared/extractionOptions.js";
import {buildReportFilter} from "../services/reportQuery.js";
import {mapSavedVariables} from "../services/reportPrefill.js";
import {getAllReports,getReportSuggestions,exportReportsPdf,exportReportsExcel} from "../controllers/reportCollectionControllers.js";

let server,base;
const originals={create:Variables.create,find:Report.find,distinct:Report.distinct};
const response=()=>({status(code){this.code=code;return this;},json(body){this.body=body;return this;}});
before(async()=>{
 const app=express();app.post("/uploads",multer({storage:multer.memoryStorage()}).array("variables",1),uploadFiles);
 server=await new Promise(resolve=>{const listener=app.listen(0,"127.0.0.1",()=>resolve(listener));});
 base="http://127.0.0.1:"+server.address().port;
});
after(async()=>{server.closeAllConnections();await new Promise(resolve=>server.close(resolve));});
afterEach(()=>{Variables.create=originals.create;Report.find=originals.find;Report.distinct=originals.distinct;});
async function upload(options,bytes=Buffer.from("%PDF-test")){
 const form=new FormData();form.append("variables",new Blob([bytes],{type:"application/pdf"}),"summary.pdf");
 for(const [key,value] of Object.entries(options))form.append(key,typeof value==="string"?value:JSON.stringify(value));
 const res=await fetch(base+"/uploads",{method:"POST",body:form});return {status:res.status,body:await res.json()};
}
test("selection validates type and required lists, trims duplicates, and ignores stale dissolution components",()=>{
 assert.deepEqual(normalizeExtractionOptions({}),{});
 assert.deepEqual(normalizeExtractionOptions({reportType:"dissolution",batchNumbers:[" A ","a","B",""],components:["Old assay"]}),{reportType:"dissolution",batchNumbers:["A","B"],components:[]});
 for(const value of [{reportType:"other",batchNumbers:["A"]},{reportType:"assay",batchNumbers:["A"],components:[]},{reportType:"dissolution",batchNumbers:[]},{reportType:"dissolution",batchNumbers:{$ne:[]}}])
  assert.throws(()=>normalizeExtractionOptions(value),error=>error.status===400);
});
test("multipart rejects invalid selections before launching Python",async()=>{
 const bad=await upload({reportType:"assay",batchNumbers:["A"],components:[]});
 assert.equal(bad.status,400);assert.match(bad.body.detail,/component/);
 const malformed=await upload({reportType:"dissolution",batchNumbers:"not JSON"});
 assert.equal(malformed.status,400);assert.match(malformed.body.detail,/JSON array/);
});
test("report type metadata is persisted and controls prefill independently of heuristics",async()=>{
 let captured;Variables.create=async value=>{captured=value;return {_id:"1234567890abcdef12345678"};};
 const report={filename:"selected.pdf",reportType:"dissolution",batchNumbers:["030-A-001"],components:[],variables:[{variable:"030-A-001_RT_1hr_1",component:"API",inj:1,area:"100"}]};
 const res=response();await saveExtractedVariables({body:{reports:[report]}},res);
 assert.equal(res.code,201);assert.equal(captured.reportType,"dissolution");assert.deepEqual(captured.batchNumbers,["030-A-001"]);
 const mapped=mapSavedVariables({...captured,_id:"1234567890abcdef12345678"});
 assert.notEqual(mapped.reportType,"assay");assert.equal(mapped.reports.length,1);
 const assay=new Variables({...report,filename:"assay.pdf",reportType:"assay",components:["API"]});
 await assay.validate();assert.deepEqual(assay.toObject().components,["API"]);
});
test("report type filters include old dissolution records and reject unsupported query values",()=>{
 assert.deepEqual(buildReportFilter({reportType:"assay"}),{reportType:"assay"});
 assert.deepEqual(buildReportFilter({reportType:"dissolution"}),{reportType:{$in:["dissolution",null]}});
 assert.deepEqual(buildReportFilter({}),{});
 assert.throws(()=>buildReportFilter({reportType:{$ne:""}}),/must be a string/);
 assert.throws(()=>buildReportFilter({reportType:"other"}),/Report type/);
});
test("list, suggestions and both downloads consistently apply the selected report type",async()=>{
 for(const reportType of ["assay","dissolution"]){
  const filters=[];Report.find=filter=>{filters.push(filter);return {sort:()=>({lean:async()=>[]})};};
  Report.distinct=async(key,filter)=>{filters.push(filter);return [];};
  const req={query:{reportType,product:"API"}};
  await getAllReports(req,response());await getReportSuggestions(req,response());
  await exportReportsPdf(req,response());await exportReportsExcel(req,response());
  assert.equal(filters.length,6);for(const filter of filters)assert.deepEqual(filter,buildReportFilter(req.query));
 }
});
test("real assay multipart passes requested batches and dynamic components through Python",{skip:!process.env.ASSAY_REPORT_PATH},async()=>{
 const options={reportType:"assay",batchNumbers:["024-A-033","024-A-056"],components:["Ascorbic acid","Sorbic acid"]};
 const result=await upload(options,await fs.readFile(process.env.ASSAY_REPORT_PATH));
 assert.equal(result.status,200,JSON.stringify(result.body));
 assert.deepEqual(result.body.batchNumbers,options.batchNumbers);assert.deepEqual(result.body.components,options.components);
 assert.deepEqual([...new Set(result.body.variables.map(v=>v.component))].sort(),["Ascorbic acid","Sorbic acid"]);
 const tests=result.body.variables.filter(v=>/^\d/.test(v.variable));
 assert.equal(tests.length,8);assert.ok(tests.every(v=>options.batchNumbers.some(b=>v.variable.startsWith(b+"_"))));
 for(const component of options.components)assert.equal(result.body.variables.filter(v=>v.component===component&&v.variable==="Standard Solution-1").length,5);
 const saved={...result.body,_id:"1234567890abcdef12345678",filename:"summary.pdf"};
 assert.equal(mapSavedVariables(saved).reports.length,2);
});
test("real dissolution selection accepts underscore batch names and retains standards",{skip:!process.env.COMPONENT_REPORT_PATH},async()=>{
 const result=await upload({reportType:"dissolution",batchNumbers:["030-A-016"],components:[]},await fs.readFile(process.env.COMPONENT_REPORT_PATH));
 assert.equal(result.status,200,JSON.stringify(result.body));
 assert.ok(result.body.variables.every(v=>!v.component));
 const tests=result.body.variables.filter(v=>/^030_A_016/.test(v.variable));
 assert.equal(tests.length,27);assert.equal(result.body.variables.length,43);
 assert.equal(mapSavedVariables({...result.body,_id:"1234567890abcdef12345678"}).reports.length,1);
});
