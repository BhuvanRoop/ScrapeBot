import assert from "node:assert/strict";
import {test} from "node:test";
import ExcelJS from "exceljs";
import Report from "../models/report.js";
import {calculateReportResults,formatCorrectedValue} from "../../shared/dissolution.js";
import {unitTable} from "../../shared/reportLayout.js";
import {createReportsExcel,createReportsPdf} from "../services/reportExport.js";

// Source: 030-A-012_F0594-26_25mM PB+2.75%NaCl_ pH6.8_06-10-2026.xlsx,
// Sheet1: inputs C17:E22, full-precision Dn C36:E41, factors C55:E60,
// explicit ROUND(...,0) corrected units C72:H77 and statistics I72:L77.
const rows=[
  {time:1,areas:[244614,246674,248255],dn:[19,19.2,19.3],factors:["0.211","0.213","0.215"],raw:[19,19,19],avg:9.5,max:19,rsd:109.54451150103323,display:[19,19,19,0,0,0,10,0,19,"109.54"]},
  {time:2,areas:[364698,378959,386265],dn:[28.4,29.5,30],factors:["0.315","0.327","0.334"],raw:[29,30,30],avg:14.833333333333334,max:30,rsd:109.57216727312267,display:[29,30,30,0,0,0,15,0,30,"109.57"]},
  {time:4,areas:[535694,588385,600890],dn:[41.7,45.8,46.7],factors:["0.463","0.508","0.519"],raw:[42,46,47],avg:22.5,max:47,rsd:109.79666953954161,display:[42,46,47,0,0,0,23,0,47,"109.80"]},
  {time:12,areas:[933449,992748,1030639],dn:[72.6,77.2,80.2],factors:["0.807","0.858","0.891"],raw:[74,78,81],avg:38.833333333333336,max:81,rsd:109.6937273020993,display:[74,78,81,0,0,0,39,0,81,"109.69"]},
  {time:16,areas:[889324,1027774,1076403],dn:[69.2,79.9,83.7],factors:["0.769","0.888","0.930"],raw:[71,82,86],avg:39.833333333333336,max:86,rsd:110.23655554104052,display:[71,82,86,0,0,0,40,0,86,"110.24"]},
  {time:24,areas:[998578,1072371,1120094],dn:[77.7,83.4,87.1],factors:["0.863","0.927","0.968"],raw:[80,86,90],avg:42.666666666666664,max:90,rsd:109.79828806725543,display:[80,86,90,0,0,0,43,0,90,"109.80"]},
];
function fixture() {
  return {
    sampleNumber:1,batchNo:"030-A-012",product:"Upadacitinib Extended Release Tablet 45mg",analysedBy:"Analyst",checkedBy:"Reviewer",
    weightsAndDilutions:{P:"96.6",Ws:"51.84",V1:"100",V2:"5",V3:"50",V4:"1",V5:"1",Tv:"900",L:"45"},
    standard:{readings:[1288007,1287502,1287961,1287193,1288167].map((area,index)=>({
      variable:"Standard solution-1",inj:index+1,area:String(area),
    }))},
    bracketingStandards:[1287294,1287463,1287700,1288174,1287720,1289059].map((area,index)=>({
      variable:"B.Standard-"+(index+1),number:index+1,inj:1,area:String(area),
    })),
    timePoints:rows.map(row=>({timeValue:row.time,timeUnit:"hours",readings:row.areas.map((area,index)=>({
      variable:"030-A-012_"+row.time+"hr_"+(index+1),unit:index+1,inj:1,area:String(area),
    })),testAreas:Object.fromEntries(Array.from({length:6},(_,index)=>["unit"+(index+1),row.areas[index]==null?null:String(row.areas[index])]))})),
  };
}
function close(actual,expected) {assert.ok(Math.abs(Number(actual)-expected)<1e-11,actual+" vs "+expected);}

test("all corrected units and statistics reproduce sheet 030-A-012 underlying values and number formats",()=>{
  const report=calculateReportResults(fixture());
  const display=unitTable(report,"correctedResults","CORRECTED RESULTS",true);
  for (const [index,row] of rows.entries()) {
    const point=report.timePoints[index];
    for (let unit=1;unit<=3;unit++) {
      close(point.drugDissolvedPercent["unit"+unit],row.dn[unit-1]);
      assert.equal(point.correctionFactors["unit"+unit],row.factors[unit-1]);
      close(point.correctedResults.units["unit"+unit],row.raw[unit-1]);
    }
    for (let unit=4;unit<=6;unit++) {
      assert.equal(point.testAreas["unit"+unit],null);
      assert.equal(point.drugDissolvedPercent["unit"+unit],null);
      assert.equal(point.correctedResults.units["unit"+unit],"0");
    }
    close(point.correctedResults.average,row.avg);
    close(point.correctedResults.maximum,row.max);
    assert.equal(point.correctedResults.minimum,"0");
    assert.equal(point.correctedResults.rsdPercent,row.rsd.toFixed(2));
    assert.deepEqual(display.body[index].slice(1),row.display.map(String));
  }
});

test("Excel exports store the rounded corrected units used by source statistics",async()=>{
  const report=calculateReportResults(fixture());
  const buffer=await createReportsExcel([report]);
  const workbook=new ExcelJS.Workbook();await workbook.xlsx.load(buffer);
  const sheet=workbook.worksheets[0];
  let first;
  sheet.eachRow(row=>{if(row.getCell(1).value==="CORRECTED RESULTS")first=row.number+2;});
  assert.ok(first);
  for (const [index,row] of rows.entries()) {
    const r=first+index;
    for (let column=2;column<=10;column++) {
      const cell=sheet.getCell(r,column);
      assert.equal(typeof cell.value,"number");
      assert.equal(cell.numFmt,"0");
      assert.equal(formatCorrectedValue(cell.value),String(row.display[column-2]));
    }
    close(sheet.getCell(r,2).value,row.raw[0]);
    close(sheet.getCell(r,8).value,row.avg);
    assert.equal(sheet.getCell(r,11).numFmt,"0.00");
    assert.equal(sheet.getCell(r,11).value.toFixed(2),row.rsd.toFixed(2));
  }
  const pdf=await createReportsPdf([report]);
  assert.ok(pdf.includes(Buffer.from("109.54")));
  assert.ok(pdf.includes(Buffer.from("110.24")));
});

test("minute labels and reversed source order include each earlier withdrawal once",()=>{
  const source=fixture();
  for(const point of source.timePoints){point.timeValue*=60;point.timeUnit="minutes";}
  source.timePoints.reverse();
  const report=calculateReportResults(source);
  for(const point of report.timePoints){
    const expected=rows.find(row=>row.time*60===point.timeValue);
    close(point.correctedResults.units.unit2,expected.raw[1]);
    assert.equal(point.correctedResults.rsdPercent,expected.rsd.toFixed(2));
  }
});

test("missing measured readings stay incomplete and saved Decimal128 values retain calculation precision",async()=>{
  const source=fixture();
  source.timePoints[0].readings[0].area="";
  const missing=calculateReportResults(source);
  assert.equal(missing.timePoints[0].correctedResults.units.unit1,null);
  assert.equal(missing.timePoints[1].correctedResults.units.unit1,null);
  assert.equal(missing.timePoints[1].correctedResults.average,null);
  const complete=calculateReportResults(fixture());
  const doc=new Report(complete);await doc.validate();
  const raw=doc.timePoints[5].correctedResults.units.unit3.toString();
  close(raw,rows[5].raw[2]);
  assert.equal(formatCorrectedValue(raw),"90");
});

test("actual source workbook cached factors, corrected results and statistics match the app",{
  skip:!process.env.SOURCE_CALCULATION_WORKBOOK,
},async()=>{
  const book=new ExcelJS.Workbook();await book.xlsx.readFile(process.env.SOURCE_CALCULATION_WORKBOOK);
  const sheet=book.getWorksheet("Sheet1");
  const value=address=>{const cell=sheet.getCell(address);return typeof cell.value==="object"?cell.result:cell.value;};
  const source=fixture();
  for(const [i,point] of source.timePoints.entries()) for(const [j,reading] of point.readings.entries()){
    reading.area=String(value(String.fromCharCode(67+j)+(17+i)));
  }
  const report=calculateReportResults(source);
  for(const [i,point] of report.timePoints.entries()){
    for(let j=0;j<3;j++){
      const col=String.fromCharCode(67+j);
      assert.equal(point.correctionFactors['unit'+(j+1)],Number(value(col+(55+i))).toFixed(3));
      assert.equal(Number(point.correctedResults.units['unit'+(j+1)]),value(col+(72+i)));
    }
    close(point.correctedResults.average,value('I'+(72+i)));
    assert.equal(point.correctedResults.rsdPercent,Number(value('L'+(72+i))).toFixed(2));
  }
});

test("030-A-020 PDF inputs use unrounded Dn for factors and round corrected units only at the end",()=>{
  const readings=[
    [1,[264083,282007,289335],["0.228","0.243","0.249"],[20,22,22]],
    [2,[426472,444508,451758],["0.368","0.383","0.389"],[33,35,35]],
    [4,[673895,673121,689966],["0.581","0.580","0.595"],[53,53,54]],
    [6,[841944,832106,868975],["0.726","0.717","0.749"],[67,66,69]],
    [8,[942488,937386,982685],["0.813","0.808","0.847"],[75,75,78]],
    [12,[1086856,1096946,1097129],["0.937","0.946","0.946"],[87,88,88]],
    [16,[1078159,1042229,1089187],["0.929","0.898","0.939"],[87,85,88]],
    [24,[1172340,1134712,1186337],["1.011","0.978","1.023"],[96,93,97]],
  ];
  const source=fixture();source.batchNo="030-A-020";source.weightsAndDilutions.Ws="51.65";
  source.standard.readings=[1275852,1282665,1291781,1291025,1289286].map((area,i)=>({inj:i+1,area:String(area)}));
  source.timePoints=readings.map(([timeValue,areas])=>({timeValue,timeUnit:"hours",readings:areas.map((area,i)=>({unit:i+1,area:String(area)}))}));
  const report=calculateReportResults(source);
  for(const [i,point] of report.timePoints.entries())for(let unit=1;unit<=3;unit++){
    assert.equal(point.correctionFactors['unit'+unit],readings[i][2][unit-1]);
    assert.equal(point.correctedResults.units['unit'+unit],String(readings[i][3][unit-1]));
  }
  assert.equal(report.timePoints[0].drugDissolvedPercent.unit1,"20.5");
  assert.equal(report.timePoints[0].correctedResults.units.unit1,"20");
});

test("matching 030-A-020 workbook confirms all 24 factors, 24 corrected readings and eight rows of statistics",{
  skip:!process.env.MATCHING_CALCULATION_WORKBOOK,
},async()=>{
  const book=new ExcelJS.Workbook();await book.xlsx.readFile(process.env.MATCHING_CALCULATION_WORKBOOK);
  const sheet=book.getWorksheet("Sheet1");
  const value=address=>{const cell=sheet.getCell(address);return typeof cell.value==="object"?cell.result:cell.value;};
  const source=fixture();source.batchNo=String(value("C6"));
  source.weightsAndDilutions=Object.fromEntries(Object.entries({P:"C9",Ws:"E9",V1:"E10",V2:"G9",V3:"G10",Tv:"I9",L:"I10",V5:"K9",V4:"K10"})
    .map(([key,address])=>[key,String(value(address))]));
  source.standard.readings=["D","E","F","G","H"].map((col,i)=>({inj:i+1,area:String(value(col+"12"))}));
  source.timePoints=Array.from({length:8},(_,i)=>({timeValue:Number(String(value("B"+(17+i))).match(/^\d+/)[0]),timeUnit:"hours",
    readings:["C","D","E"].map((col,j)=>({unit:j+1,area:String(value(col+(17+i)))}))}));
  const report=calculateReportResults(source);
  assert.equal(report.standard.averageArea,String(value("C10")));
  for(const [i,point] of report.timePoints.entries()){
    for(const [j,col] of ["C","D","E"].entries()){
      assert.equal(point.drugDissolvedPercent['unit'+(j+1)],Number(value(col+(36+i))).toFixed(1));
      assert.equal(point.correctionFactors['unit'+(j+1)],Number(value(col+(55+i))).toFixed(3));
      assert.equal(Number(point.correctedResults.units['unit'+(j+1)]),value(col+(72+i)));
    }
    close(point.correctedResults.average,value('I'+(72+i)));
    assert.equal(point.correctedResults.minimum,"0");
    close(point.correctedResults.maximum,value('K'+(72+i)));
    assert.equal(point.correctedResults.rsdPercent,Number(value('L'+(72+i))).toFixed(2));
  }
});

test("near-half corrected values retain exact AREA precision before final whole-number rounding",()=>{
  const source=fixture();
  source.standard.readings=Array.from({length:5},(_,i)=>({inj:i+1,area:"900"}));
  source.weightsAndDilutions={P:"1",Ws:"1",V1:"1",V2:"1",V3:"1",V4:"1",V5:"1",L:"1",Tv:"900"};
  source.timePoints=[{timeValue:1,timeUnit:"hours",readings:[{unit:1,area:"19.499999999999999999999999"}]}];
  let result=calculateReportResults(source);
  assert.equal(result.timePoints[0].drugDissolvedPercent.unit1,"19.5");
  assert.equal(result.timePoints[0].correctedResults.units.unit1,"19");
  source.timePoints[0].readings[0].area="19.5";
  assert.equal(calculateReportResults(source).timePoints[0].correctedResults.units.unit1,"20");
});
