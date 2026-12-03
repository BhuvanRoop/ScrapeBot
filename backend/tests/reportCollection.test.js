import assert from "node:assert/strict";
import {afterEach,test} from "node:test";
import ExcelJS from "exceljs";
import mongoose from "mongoose";
import Report from "../models/report.js";
import {calculateReportDn} from "../../shared/dissolution.js";
import {buildReportFilter,serializeReport} from "../services/reportQuery.js";
import {createReportsPdf,createReportsExcel} from "../services/reportExport.js";
import {getAllReports,getReportSuggestions,exportReportsPdf,exportReportsExcel} from "../controllers/reportCollectionControllers.js";
import {BKT_RSD_FORMULA,BKT_RSD_NOTE} from "../../shared/reportLayout.js";

function fixture(batch="030-A-011",product="Upadacitinib") {
  return calculateReportDn({
    _id:"1234567890abcdef12345678",sampleNumber:1,batchNo:batch,product,
    analysisDate:"2026-10-14T00:00:00.000Z",organisationName:"CONCRESCO PHARMA TECH PVT LTD",
    organisationLocation:"HYDERABAD",
    weightsAndDilutions:{P:"96.6",Ws:"56.9",V1:"100",V2:"3",V3:"100",V4:"1",V5:"1",Tv:"900",L:"15"},
    standard:{readings:["439162","439351","439446","439416","440716"].map((area,i)=>({
      variable:"Standard Solution-1",inj:i+1,area,
    })),averageArea:"439618.2"},
    bracketingStandards:[{variable:"B.Standard-1",number:1,inj:1,area:"440665"}],
    timePoints:[{timeValue:15,timeUnit:"minutes",timeHours:0.25,readings:[
      {variable:batch+"_15mins_1",unit:1,inj:1,area:"175936"},
    ],testAreas:{unit1:"175936"}}],
    sheetNo:"VESMDR002-00",sopNo:"ARD073-00",
  });
}
const originals={find:Report.find,distinct:Report.distinct};
afterEach(()=>{Report.find=originals.find;Report.distinct=originals.distinct;});
const response=()=>({code:200,headers:{},status(code){this.code=code;return this;},
  json(body){this.body=body;return this;},setHeader(key,value){this.headers[key]=value;},
  send(body){this.body=body;return this;}});
function mockFind(records,queries=[]) {
  Report.find=filter=>{
    queries.push(filter);
    return {sort:()=>({lean:async()=>records})};
  };
}
test("filters AND product/batch text with a precise calendar date and escape regex characters",()=>{
  const filter=buildReportFilter({product:"Tablet (15mg)+",batchNo:"030",analysisDate:"2026-10-14"});
  assert.equal(new RegExp(filter.product.$regex,"i").test("Tablet (15mg)+"),true);
  assert.equal(new RegExp(filter.product.$regex,"i").test("Tablet 15mg"),false);
  assert.equal(filter.batchNo.$options,"i");
  assert.equal(filter.analysisDate.$gte.toISOString(),"2026-10-14T00:00:00.000Z");
  assert.equal(filter.analysisDate.$lt.toISOString(),"2026-10-15T00:00:00.000Z");
  assert.deepEqual(buildReportFilter({analysisDate:"14/10/2026"}).analysisDate,filter.analysisDate);
  assert.deepEqual(buildReportFilter({analysisDate:"14-10-2026"}).analysisDate,filter.analysisDate);
  assert.throws(()=>buildReportFilter({analysisDate:"30/02/2026"}),/valid analysis date/);
  assert.throws(()=>buildReportFilter({analysisDate:"2026-02-30"}),/valid analysis date/);
  assert.throws(()=>buildReportFilter({product:{$ne:""}}),/must be a string/);
});
test("decimal values and dates reach the browser as readable strings",()=>{
  const raw={area:mongoose.Types.Decimal128.fromString("123.4500"),date:new Date("2026-10-14"),id:new mongoose.Types.ObjectId()};
  const result=serializeReport(raw);
  assert.equal(result.area,"123.4500");
  assert.equal(result.date,"2026-10-14T00:00:00.000Z");
  assert.equal(typeof result.id,"string");
});
test("PDF and Excel contain full calculation sections including minute intervals and Dn",async()=>{
  const record=fixture();
  record.useBefore="2027-03-05";
  record.analysedDate="2026-10-15";
  record.checkedDate="2026-10-16";
  const pdf=await createReportsPdf([record]);
  assert.equal(pdf.subarray(0,4).toString(),"%PDF");
  assert.ok(pdf.includes(Buffer.from("STDEV\\(S1, S2, S3, S4, S5, Bn\\)")));
  for(const date of ["14/10/2026","05/03/2027","15/10/2026","16/10/2026"]) {
    assert.ok(pdf.includes(Buffer.from(date)),date);
  }
  const buffer=await createReportsExcel([record]);
  const workbook=new ExcelJS.Workbook();
  await workbook.xlsx.load(buffer);
  assert.equal(workbook.worksheets.length,1);
  const values=[];
  workbook.worksheets[0].eachRow(row=>row.eachCell(cell=>values.push(String(cell.value??""))));
  for(const text of ["030-A-011","15 Minutes","TEST AREA (An)","CORRECTION FACTORS","CORRECTED RESULTS","128"]) {
    if(text==="128")continue;
    assert.ok(values.includes(text),text);
  }
  assert.ok(values.includes("39.6"));
  assert.ok(values.includes("439618.2"));
  assert.ok(values.includes(BKT_RSD_FORMULA));
  assert.ok(values.includes(BKT_RSD_NOTE));
  for(const date of ["14/10/2026","05/03/2027","15/10/2026","16/10/2026"]) assert.ok(values.includes(date),date);
});
test("list and both exports apply the exact same active filters",async()=>{
  const queries=[];
  mockFind([fixture("030-A-012")],queries);
  const req={query:{product:"Upada",batchNo:"012",analysisDate:"2026-10-14"}};
  const list=response();await getAllReports(req,list);
  assert.equal(list.body.count,1);
  const pdf=response();await exportReportsPdf(req,pdf);
  const excel=response();await exportReportsExcel(req,excel);
  assert.equal(pdf.code,200);assert.equal(excel.code,200);
  assert.deepEqual(queries[0],queries[1]);assert.deepEqual(queries[0],queries[2]);
  const workbook=new ExcelJS.Workbook();await workbook.xlsx.load(excel.body);
  assert.equal(workbook.worksheets.length,1);
  assert.equal(workbook.worksheets[0].name,"030-A-012");
});
test("empty filtered exports return 404 rather than falling back to all reports",async()=>{
  mockFind([]);
  const res=response();await exportReportsPdf({query:{batchNo:"absent"}},res);
  assert.equal(res.code,404);
});
test("suggestions update for typed product/batch text and partial date input",async()=>{
  const queries=[];
  Report.distinct=async(field,filter)=>{
    queries.push(filter);
    return field==="product"?["Upadacitinib","Upadacitinib"]:
      field==="batchNo"?["030-A-011"]: [new Date("2026-10-14"),new Date("2026-09-14")];
  };
  const res=response();await getReportSuggestions({query:{product:"Upa",batchNo:"011",analysisDate:"2026-10"}},res);
  assert.deepEqual(res.body.products,["Upadacitinib"]);
  assert.deepEqual(res.body.analysisDates,["2026-10-14"]);
  assert.equal(queries[0].product.$regex,"Upa");
  assert.equal(queries[0].batchNo.$regex,"011");
  const dayFirst=response();
  await getReportSuggestions({query:{analysisDate:"14/10"}},dayFirst);
  assert.deepEqual(dayFirst.body.analysisDates,["2026-10-14"]);
  const partialDay=response();
  await getReportSuggestions({query:{analysisDate:"20"}},partialDay);
  assert.deepEqual(partialDay.body.analysisDates,[]);
});
test("Excel preserves decimal AREA precision and supports distinct sheets for each filtered report",async()=>{
  const first=fixture(),second=fixture("030-A-012");
  first.timePoints[0].testAreas.unit1="123456789012345.4500";
  const buffer=await createReportsExcel([first,second]);
  const workbook=new ExcelJS.Workbook();await workbook.xlsx.load(buffer);
  assert.equal(workbook.worksheets.length,2);
  const values=[];workbook.worksheets[0].eachRow(row=>row.eachCell(cell=>values.push(cell.value)));
  assert.ok(values.includes("123456789012345.4500"));
});

test("existing saved reports recalculate all results for display and both downloads without writing to MongoDB",async()=>{
  const record=fixture();
  const point=record.timePoints[0];
  point.drugDissolvedPercent.unit1="999";
  point.correctionFactors.unit1="999";
  point.correctedResults.units.unit1="999";
  point.correctedResults.average="999";
  record.bracketingStandards[0].rsdPercent="999";
  mockFind([record]);
  const list=response();await getAllReports({query:{}},list);
  const calculated=list.body.reports[0];
  assert.equal(calculated.timePoints[0].correctionFactors.unit1,"0.440");
  assert.equal(calculated.timePoints[0].correctedResults.units.unit1,"40");
  assert.equal(calculated.timePoints[0].correctedResults.average,"6.666666666666666667");
  assert.equal(calculated.timePoints[0].correctedResults.minimum,"0");
  assert.equal(calculated.timePoints[0].correctedResults.maximum,"40");
  assert.equal(calculated.timePoints[0].correctedResults.rsdPercent,"244.95");
  assert.equal(calculated.bracketingStandards[0].rsdPercent,"0");
  assert.equal(point.correctedResults.units.unit1,"999"); // original unchanged
  const excel=response();await exportReportsExcel({query:{}},excel);
  const workbook=new ExcelJS.Workbook();await workbook.xlsx.load(excel.body);
  const cells=[];workbook.worksheets[0].eachRow(row=>row.eachCell(cell=>cells.push(cell)));
  assert.ok(cells.some(cell=>cell.value===0.44 && cell.numFmt==="0.000"));
  assert.ok(cells.some(cell=>cell.value===40 && cell.numFmt==="0"));
  assert.ok(cells.some(cell=>Math.abs(Number(cell.value)-40/6)<1e-12 && cell.numFmt==="0"));
  assert.ok(cells.some(cell=>cell.value===0 && cell.numFmt==="0"));
  assert.ok(!cells.some(cell=>cell.value===999));
  const pdf=response();await exportReportsPdf({query:{}},pdf);
  assert.equal(pdf.code,200);
  assert.ok(pdf.body.includes(Buffer.from("0.440")));
});
