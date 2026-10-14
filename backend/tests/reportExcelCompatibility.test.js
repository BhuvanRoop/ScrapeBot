import assert from "node:assert/strict";
import {test} from "node:test";
import ExcelJS from "exceljs";
import Report from "../models/report.js";
import {calculateReportResults,formatCorrectedValue} from "../../shared/dissolution.js";
import {unitTable} from "../../shared/reportLayout.js";
import {createReportsExcel,createReportsPdf} from "../services/reportExport.js";

// Read from dissolution-reports (1).xlsx, sheet 030-A-012, rows 16:21,
// 26:31 and 48:53. The test is portable and does not need the Downloads file.
const rows=[
  {time:1,areas:[244614,246674,248255],dn:[19,19.2,19.3],raw:[19,19.2,19.3],avg:9.583333333333334,max:19.3,rsd:109.54914996059463,display:[19,19,19,0,0,0,10,0,19,"109.55"]},
  {time:2,areas:[364698,378959,386265],dn:[28.4,29.5,30],raw:[28.61111111111111,29.713333333333335,30.214444444444446],avg:14.756481481481481,max:30.214444444444446,rsd:109.60090583362215,display:[29,30,30,0,0,0,15,0,30,"109.60"]},
  {time:4,areas:[535694,588385,600890],dn:[41.7,45.8,46.7],raw:[42.22666666666667,46.34111111111111,47.24777777777778],avg:22.63592592592593,max:47.24777777777778,rsd:109.79935512919408,display:[42,46,47,0,0,0,23,0,47,"109.80"]},
  {time:12,areas:[933449,992748,1030639],dn:[72.6,77.2,80.2],raw:[73.58999999999999,78.25,81.26666666666667],avg:38.8511111111111,max:81.26666666666667,rsd:109.72528859595785,display:[74,78,81,0,0,0,39,0,81,"109.73"]},
  {time:16,areas:[1234567,1027774,1076403],dn:[96,79.9,83.7],raw:[97.79666666666667,81.80777777777779,85.65777777777778],avg:44.21037037037038,max:97.79666666666667,rsd:110.19306381093007,display:[98,82,86,0,0,0,44,0,98,"110.19"]},
  {time:24,areas:[998578,1072374,1120094],dn:[77.7,83.4,87.1],raw:[81.02666666666667,86.70444444444445,90.50666666666666],avg:43.03962962962962,max:90.50666666666666,rsd:109.76861298975865,display:[81,87,91,0,0,0,43,0,91,"109.77"]},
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

test("Excel exports preserve fractional numeric corrected cells while displaying the workbook's rounded values",async()=>{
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
  assert.ok(pdf.includes(Buffer.from("109.55")));
  assert.ok(pdf.includes(Buffer.from("109.77")));
});

test("minute labels and reversed source order retain identical 4-hour and 24-hour Excel references",()=>{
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
  assert.equal(formatCorrectedValue(raw),"91");
});
