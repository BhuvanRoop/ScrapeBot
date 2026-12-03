import assert from "node:assert/strict";
import {test} from "node:test";
import ExcelJS from "exceljs";
import {createReportsExcel} from "../services/reportExport.js";
import {calculateAssayReport,ASSAY_COMPONENTS} from "../../shared/assay.js";

function report(componentCount=4,testCount=3) {
  const components=Array.from({length:componentCount},(_,i)=>({name:ASSAY_COMPONENTS[i]??"Additional component "+i,
    wrsNo:"WRS-"+i,useBefore:"2027-02-19",
    standard:[1,2,3,4,5].map(inj=>({variable:"STD-1",inj,area:String(1000+inj)})),
    standard2:[1,2].map(inj=>({variable:"STD-2",inj,area:String(1100+inj)})),
    brackets:[1,2].map(inj=>({variable:"B.Standard-"+inj,inj:1,area:String(1004+inj)})),
    weights:{Ws:"10",Ws2:"11",V1:"100",V2:"5",V3:"100",V4:"1",V5:"1",AW:"100",LC:"1",P:"99"},
  }));
  return calculateAssayReport({reportType:"assay",batchNo:"024-A-033",product:"Product",protocolNo:"Protocol",
    experimentNo:"Experiment",condition:"Reviewed condition",pack:"Reviewed pack",analysisDate:"2026-11-02",
    organisationName:"Organisation",organisationLocation:"Location",analysedBy:"Analyst",checkedBy:"Reviewer",
    analysedDate:"2026-11-03",checkedDate:"2026-11-04",sheetNo:"VESMDR016-01",sopNo:"ARD073-00",components,
    tests:Array.from({length:testCount},(_,i)=>({name:"024-A-033_test_"+(i+1),
      weights:{sampleWeight:"5427",V6:"250",V7:"1",V8:"1",V9:"1",V10:"1",V11:"1",V12:"1"},
      readings:components.map(c=>({component:c.name,variable:"024-A-033_test_"+(i+1),inj:1,area:String(200+i)})),
    })),resultPlaces:1});
}
async function exported(records){const b=new ExcelJS.Workbook();await b.xlsx.load(await createReportsExcel(records));return b;}

test("assay Excel follows the reference cell layout, merged headings, styles and landscape setup",async()=>{
  const r=report(),b=await exported([r]),s=b.worksheets[0];
  for(const range of ["B2:D6","F4:J4","B8:D8","E8:I8","B16:K16","L16:P16","B17:C17","B24:C24","C32:C33","L32:O32","C44:C45","D44:G44","I42:M42"])
    assert.ok(s.model.merges.includes(range),range);
  for(const [cell,value] of Object.entries({B2:"Organisation\nLocation",F4:"Calculation Excel Sheet-Assay (Multiple Components)",
    E8:"Product",E10:"024-A-033",K10:"02/11/2026",K11:"Reviewed condition",K12:"Reviewed pack",
    E11:"Ascorbic acid",G11:"WRS-0",I11:"19/02/2027",D18:1001,J18:1003,M18:1101,
    D25:10,D34:5427,L34:200,C46:"024-A-033_test_1",C52:"% Average",C53:"Standard Deviation",C54:"%RSD",
    I44:"Area 1",J44:1005,J46:1006,D58:"Analyst",N58:"Reviewer",D59:"03/11/2026",N59:"04/11/2026"}))
    assert.equal(s.getCell(cell).value,value,cell);
  assert.equal(s.getCell("D46").value,Number(r.tests[0].results["Ascorbic acid"]));
  assert.equal(s.getCell("D52").value,Number(r.statistics["Ascorbic acid"].average));
  assert.equal(s.getCell("D34").fill.fgColor.argb,"FFD9D9D9");
  assert.equal(s.getCell("D25").fill.fgColor.argb,"FFD9D9D9");
  assert.equal(s.getCell("P18").numFmt,"0.00");assert.equal(s.getCell("D46").numFmt,"0.0");
  assert.equal(s.getCell("D18").numFmt,"0");
  assert.equal(s.getCell("B16").font.name,"Arial");assert.equal(s.getCell("B16").font.bold,true);
  assert.equal(s.pageSetup.orientation,"landscape");assert.equal(s.pageSetup.printArea,"A1:R63");
  assert.equal(s.getColumn("C").width,25);assert.equal(s.getImages().length,1);
});
test("varying component/test counts extend observations, results and brackets without truncation",async()=>{
  for(const [n,t] of [[2,1],[7,15]]){
    const r=report(n,t),s=(await exported([r])).worksheets[0];
    const cells=[];s.eachRow(row=>row.eachCell(c=>{if(!c.isMerged||c.master.address===c.address)cells.push(c);}));
    for(const c of r.components)assert.ok(cells.some(cell=>cell.value===c.name),c.name);
    assert.equal(cells.filter(c=>c.value===r.tests.at(-1).name).length,2);
    const areaCells=cells.filter(c=>c.value===1006&&c.note);
    assert.equal(areaCells.length,n);assert.equal(s.pageSetup.fitToHeight,n===2?1:0);
    assert.equal(s.getCell("N"+(s.rowCount-5)).value,"Reviewer");
    if(n>4){assert.ok(s.getColumn("Q").width>=17);assert.ok(s.getColumn("R").width>=17);}
  }
});
test("AREA formatting preserves decimal places without adding a dot to integer readings",async()=>{
  const r=report();r.tests[0].readings[0].area="1234.4500";
  const s=(await exported([r])).worksheets[0];
  assert.equal(s.getCell("L34").value,1234.45);assert.equal(s.getCell("L34").numFmt,"0.0000");
  assert.equal(s.getCell("M34").numFmt,"0");
});
test("reviewed numeric batch and pack labels retain their leading zeros",async()=>{
  const r=report();r.batchNo="001234";r.pack="0007";
  const s=(await exported([r])).worksheets[0];
  assert.equal(s.getCell("E10").value,"001234");assert.equal(s.getCell("K12").value,"0007");
});
test("mixed downloads retain separate batch sheets and the existing dissolution layout",async()=>{
  const b=await exported([report(),{batchNo:"Dissolution",standard:{readings:[]},bracketingStandards:[],timePoints:[]}]);
  assert.deepEqual(b.worksheets.map(s=>s.name),["024-A-033","Dissolution"]);
  assert.equal(b.worksheets[0].pageSetup.orientation,"landscape");
  assert.equal(b.worksheets[1].getCell("E1").value,"DISSOLUTION PROFILE");
  assert.equal(b.worksheets[1].pageSetup.orientation,"portrait");
});
