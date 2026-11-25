import assert from "node:assert/strict";
import {test} from "node:test";
import {createReportsPdf} from "../services/reportExport.js";
import {calculateReportResults} from "../../shared/dissolution.js";

function report(times=[1,2,4,6,8,12,16,24]) {
  return calculateReportResults({
    batchNo:"030-A-020_25mM PB+2.75%NaCl_pH 6.8",product:"Upadcitinib Extended Release Tablet 45mg",
    organisationName:"CONCRESCO PHARMA TECH PVT LTD",organisationLocation:"HYDERABAD",
    condition:"RT",pack:"Self sealing polybag",experimentNo:"F0642/26",analysisDate:"2026-10-30",
    wrsNo:"ARDWS26/008",useBefore:"2028-10-28",
    weightsAndDilutions:{P:"96.6",Ws:"51.65",V1:"100",V2:"5",V3:"50",V4:"1",V5:"1",Tv:"900",L:"45"},
    standard:{readings:[1275852,1282665,1291781,1291025,1289286].map((area,i)=>({inj:i+1,area:String(area)}))},
    standard2:{readings:[1386808,1385211].map((area,i)=>({inj:i+1,area:String(area)})),
      weightsAndDilutions:{P:"96.6",Ws:"57",V1:"100",V2:"5",V3:"50"}},
    bracketingStandards:times.map((_,i)=>({number:i+1,inj:1,area:String(1289462+i)})),
    timePoints:times.map((timeValue,i)=>({timeValue,timeUnit:"hours",
      readings:[1,2,3].map(unit=>({unit,inj:1,area:String(264083+i*10000+unit)})),
      testAreas:Object.fromEntries([1,2,3,4,5,6].map(unit=>["unit"+unit,unit<=3?String(264083+i*10000+unit):null]))})),
    analysedBy:"Prasad Giram",checkedBy:"K. Srikanth",analysedDate:"2026-11-02",checkedDate:"2026-11-02",
    sheetNo:"VESMDR002-00",sopNo:"ARD073-00",
  });
}

// jsPDF emits uncompressed page streams by default. Follow each page's Contents
// reference so assertions prove which page contains a reading, not just its presence.
function pageStreams(buffer) {
  const text=buffer.toString("latin1");
  const objects=new Map([...text.matchAll(/(?:^|\n)(\d+) 0 obj\s*([\s\S]*?)\nendobj/g)]
    .map(match=>[match[1],match[2]]));
  return [...objects.values()].filter(body=>/\/Type\s*\/Page\b/.test(body)).map(body=>{
    const content=body.match(/\/Contents\s+(\d+) 0 R/);
    assert.ok(content,"Page must have a content stream");
    return objects.get(content[1]);
  });
}

test("all eight test AREA and Dn time points stay on page one; correction tables and sign-off stay on page two",async()=>{
  const source=report();
  const pages=pageStreams(await createReportsPdf([source]));
  assert.equal(pages.length,2);
  assert.ok(pages[0].includes("TEST AREA"));
  assert.ok(pages[0].includes("DRUG DISSOLVED"));
  assert.ok(!pages[0].includes("CORRECTION FACTORS"));
  assert.ok(pages[1].includes("CORRECTION FACTORS"));
  assert.ok(pages[1].includes("CORRECTED RESULTS"));
  assert.ok(pages[1].includes("Prasad Giram"));
  for(const point of source.timePoints){
    const label="("+point.timeValue+" Hours) Tj";
    assert.equal(pages[0].split(label).length-1,2,"AREA and Dn on page one: "+label);
    assert.equal(pages[1].split(label).length-1,2,"Correction and corrected rows on page two: "+label);
  }
});

test("longer tables use tighter spacing and retain every row on two pages",async()=>{
  const source=report(Array.from({length:16},(_,i)=>i+1));
  const pages=pageStreams(await createReportsPdf([source]));
  assert.equal(pages.length,2);
  for(const point of source.timePoints) {
    const label="("+point.timeValue+" Hours) Tj";
    assert.equal(pages[0].split(label).length-1,2,label);
    assert.equal(pages[1].split(label).length-1,2,label);
  }
});

test("multiple exported reports have two consecutive pages each",async()=>{
  const first=report(),second=report([15,30,45,60]);
  second.batchNo="030-A-021";
  for(const point of second.timePoints)point.timeUnit="minutes";
  const pages=pageStreams(await createReportsPdf([first,second]));
  assert.equal(pages.length,4);
  assert.ok(pages[0].includes("030-A-020"));
  assert.ok(pages[1].includes("030-A-020"));
  assert.ok(pages[2].includes("030-A-021"));
  assert.ok(pages[3].includes("030-A-021"));
  assert.equal(pages[2].split("(60 Minutes) Tj").length-1,2);
});

test("tables that cannot fit legibly are rejected rather than truncating data or silently adding pages",async()=>{
  await assert.rejects(createReportsPdf([report(Array.from({length:50},(_,i)=>i+1))]),error=>
    error.status===422 && error.message.includes("two A4 pages"));
});
