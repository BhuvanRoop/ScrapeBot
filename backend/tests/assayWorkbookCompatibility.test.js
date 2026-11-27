import assert from "node:assert/strict";
import {test} from "node:test";
import ExcelJS from "exceljs";
import {ASSAY_COMPONENTS,ASSAY_TEST_FIELDS,calculateAssayReport} from "../../shared/assay.js";
import {createReportForm,recalculateForm,toReportPayload} from "../../frontend/src/utils/reportForm.js";
import {createReportsExcel} from "../services/reportExport.js";

// Run against the original workbook, without modifying it:
// ASSAY_WORKBOOK_PATH=<024-A-033 workbook> node --test tests/assayWorkbookCompatibility.test.js
const sourcePath=process.env.ASSAY_WORKBOOK_PATH;

async function workbookFixture() {
  const book=new ExcelJS.Workbook();await book.xlsx.readFile(sourcePath);
  const sheet=book.worksheets.find(s=>s.getCell("D34").value===5427);
  assert.ok(sheet,"Expected the 024-A-033 assay calculation worksheet.");
  const value=address=>{
    const v=sheet.getCell(address).value;
    return v&&typeof v==="object"&&"result" in v?v.result:v;
  };
  const text=address=>String(value(address));
  const components=[18,19,20,21].map((row,index)=>({
    name:ASSAY_COMPONENTS[index],
    standard:["D","E","F","G","H"].map((col,i)=>({variable:"Standard Solution-1",inj:i+1,area:text(col+row)})),
    standard2:["M","N"].map((col,i)=>({variable:"Standard Solution-2",inj:i+1,area:text(col+row)})),
    brackets:[{variable:"B.Standard",inj:1,area:text(["J","K","L","M"][index]+44)}],
    weights:{...Object.fromEntries(Object.entries({Ws:"D",V1:"E",V2:"F",V3:"G",V4:"H",V5:"I",AW:"J",LC:"K",P:"L"})
      .map(([field,col])=>[field,text(col+(row+7))])),Ws2:text("L"+row)},
  }));
  const tests=[34,35,36].map(row=>({name:text("C"+row),
    weights:Object.fromEntries(ASSAY_TEST_FIELDS.map((field,i)=>[field,text("DEFGHIJK"[i]+row)])),
    readings:components.map((c,i)=>({component:c.name,variable:text("C"+row),inj:1,area:text("LMNO"[i]+row)})),
  }));
  return {value,report:{reportType:"assay",batchNo:"024-A-033",sourceVariablesId:"1234567890abcdef12345678",
    analysedBy:"Analyst",checkedBy:"Reviewer",components,tests,resultPlaces:value("E42")}};
}

test("024-A-033 results, averages, sample SD and RSD match every original Excel result cell",{skip:!sourcePath},async()=>{
  const {value,report}=await workbookFixture();
  for(const selected of [ASSAY_COMPONENTS,["Ascorbic acid","Methyl paraben"]]){
    const input=structuredClone(report);input.components=input.components.filter(c=>selected.includes(c.name));
    for(const t of input.tests)t.readings=t.readings.filter(r=>selected.includes(r.component));
    const calculated=recalculateForm(createReportForm(input));
    for(const c of calculated.components){
      const col="DEFG"[ASSAY_COMPONENTS.indexOf(c.name)];
      calculated.tests.forEach((t,i)=>assert.equal(Number(t.results[c.name]),value(col+(46+i)),col+(46+i)));
      for(const [key,row] of [["average",52],["standardDeviation",53],["rsdPercent",54]])
        assert.equal(Number(calculated.statistics[c.name][key]),value(col+row),col+row);
    }
    const payload=toReportPayload(calculated);
    assert.deepEqual(calculateAssayReport(payload).statistics,calculated.statistics);
    const exported=new ExcelJS.Workbook();await exported.xlsx.load(await createReportsExcel([calculated]));
    const sheet=exported.worksheets[0];
    for(const [row,key] of [[52,"average"],[53,"standardDeviation"],[54,"rsdPercent"]]){
      assert.deepEqual(calculated.components.map((c,j)=>sheet.getCell(row,4+j).value),calculated.components.map(c=>Number(calculated.statistics[c.name][key])));
    }
  }
});

test("the screenshot difference is reproduced by 5247; restoring workbook weight 5427 recalculates correctly",{skip:!sourcePath},async()=>{
  const {report}=await workbookFixture();
  report.tests[0].weights.sampleWeight="5247";
  const screenshot=calculateAssayReport(report);
  assert.deepEqual([screenshot.tests[0].results["Ascorbic acid"],screenshot.tests[0].results["Methyl paraben"]],["13.5","105.2"]);
  assert.deepEqual(screenshot.statistics["Ascorbic acid"],{average:"30.7",standardDeviation:"15.4",rsdPercent:"50.2"});
  assert.deepEqual(screenshot.statistics["Methyl paraben"],{average:"103.4",standardDeviation:"1.6",rsdPercent:"1.5"});
  assert.equal(screenshot.tests[0].weights.sampleWeight,"5247");
  screenshot.tests[0].weights.sampleWeight="5427";
  const corrected=recalculateForm(screenshot);
  assert.deepEqual([corrected.tests[0].results["Ascorbic acid"],corrected.tests[0].results["Methyl paraben"]],["13.1","101.8"]);
  assert.deepEqual(corrected.statistics["Ascorbic acid"],{average:"30.6",standardDeviation:"15.6",rsdPercent:"51.0"});
  assert.deepEqual(corrected.statistics["Methyl paraben"],{average:"102.2",standardDeviation:"0.4",rsdPercent:"0.4"});
});
