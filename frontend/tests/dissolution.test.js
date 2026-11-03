import assert from "node:assert/strict";
import {test} from "node:test";
import {
  calculateDn, calculateReportDn, extractionFullySubmitted,
  calculateCorrectionFactor, calculateCorrectedResult, calculateRsd,
} from "../../shared/dissolution.js";
import {formatCorrectedValue} from "../../shared/reportLayout.js";
import {createReportForm,recalculateForm,toReportPayload} from "../src/utils/reportForm.js";

const weights={P:"96.6",Ws:"56.9",V1:"100",V2:"3",V3:"100",V4:"1",V5:"1",Tv:"900",L:"15"};
function report() {
  return {
    batchNo:"030-A-011",sampleNumber:1,sourceVariablesId:"1234567890abcdef12345678",
    standard:{readings:["439162","439351","439446","439416","440716"].map((area,i)=>({
      variable:"Standard Solution-1",inj:i+1,area,
    })),averageArea:"439618.2"},
    bracketingStandards:[{variable:"B.Standard-1",number:1,inj:1,area:"440665"}],
    weightsAndDilutions:{...weights},
    timePoints:[{timeValue:15,timeUnit:"minutes",timeHours:0.25,
      readings:[{variable:"030-A-011_15mins_1",unit:1,inj:1,area:"175936"}]}],
  };
}
test("Dn reproduces the sheet formula and rounds only the final percent",()=>{
  assert.equal(calculateDn("175936","439618.2",weights),"39.6");
  assert.equal(calculateDn("154966","439618.2",weights),"34.9");
  assert.equal(calculateDn("0","439618.2",weights),"0.0");
  assert.equal(calculateDn("2","1",{P:"100",Ws:"1",V1:"1",V2:"1",V3:"1",V4:"1",V5:"1",Tv:"1",L:"1"}),"200.0");
});
test("missing or zero denominator inputs leave Dn empty",()=>{
  for(const key of Object.keys(weights)){
    assert.equal(calculateDn("175936","439618.2",{...weights,[key]:""}),null);
    assert.equal(calculateDn("175936","439618.2",{...weights,[key]:"0"}),null);
  }
  assert.equal(calculateDn(null,"439618.2",weights),null);
  assert.equal(calculateDn("175936","0",weights),null);
});
test("live changes recompute the exact time/unit without filling unused units",()=>{
  let form=createReportForm(report());
  assert.equal(form.timePoints[0].drugDissolvedPercent.unit1,"39.6");
  assert.equal(form.timePoints[0].drugDissolvedPercent.unit2,"");
  form.weightsAndDilutions.Ws="";
  form=recalculateForm(form);
  assert.equal(form.timePoints[0].drugDissolvedPercent.unit1,"");
  form.weightsAndDilutions.Ws="56.9";
  form.timePoints[0].readings[0].area="154966";
  const payload=toReportPayload(form);
  assert.equal(payload.timePoints[0].drugDissolvedPercent.unit1,"34.9");
  assert.equal(payload.timePoints[0].timeUnit,"minutes");
});
test("standard AREA edits recompute As and ambiguous observation units stay empty",()=>{
  const source=report();
  source.standard.readings[0].area="440000";
  const calculated=calculateReportDn(source);
  assert.equal(calculated.standard.averageArea,"439785.8");
  source.timePoints[0].readings.push({...source.timePoints[0].readings[0],area:"9"});
  assert.equal(calculateReportDn(source).timePoints[0].drugDissolvedPercent.unit1,null);
});
test("redirect requires every remaining report to be nonempty and successfully saved",()=>{
  const one={...report(),savedId:"one"};
  const two={...report(),savedId:"two"};
  assert.equal(extractionFullySubmitted([one,two]),true);
  assert.equal(extractionFullySubmitted([]),false);
  assert.equal(extractionFullySubmitted([one,report()]),false);
  assert.equal(extractionFullySubmitted([one,{...two,timePoints:[]}]),false);
});

test("correction factors match the workbook's 10 mL withdrawal and depend on Tv",()=>{
  assert.equal(calculateCorrectionFactor("19", "900"), "0.211");
  assert.equal(calculateCorrectionFactor("28.4", "900"), "0.316");
  assert.equal(calculateCorrectionFactor("96", "900"), "1.067");
  assert.equal(calculateCorrectionFactor("0", "900"), "0.000");
  assert.equal(calculateCorrectionFactor("19", ""), null);
  assert.equal(calculateCorrectionFactor("19", "0"), null);
});

test("corrected results include each earlier factor once and round half up without premature rounding",()=>{
  assert.equal(calculateCorrectedResult("19", [], "900"), "19");
  assert.equal(calculateCorrectedResult("28.4", ["19"], "900"), "29");
  assert.equal(calculateCorrectedResult("41.7", ["19", "28.4"], "900"), "42");
  assert.equal(calculateCorrectedResult("72.6", ["19", "28.4", "41.7"], "900"), "74");
  assert.equal(calculateCorrectedResult("0", ["4.999"], "100"), "0");
  assert.equal(calculateCorrectedResult("0", ["5"], "100"), "1");
  assert.equal(calculateCorrectedResult("19.5", [], "900"), "20");
  assert.equal(calculateCorrectedResult("19.499", [], "900"), "19");
  assert.equal(calculateCorrectedResult("20", [null], "900"), null);
});

test("BKT sample RSD matches the exact Excel formulas for every individual bracket",()=>{
  const source=report();
  const standards=["1288007","1287502","1287961","1287193","1288167"];
  const brackets=["1287294","1287463","1287700","1288174","1287720","1289059"];
  const excelRsd=[0.03184164368678683,0.029701903279080434,0.028182537065964762,
    0.030936428082806517,0.028142494760482757,0.04969184701052289];
  source.standard.readings=standards.map((area,index)=>({inj:index+1,area}));
  source.bracketingStandards=brackets.map((area,index)=>({number:index+1,inj:1,area}));
  const result=calculateReportDn(source);
  for (const [index,area] of brackets.entries()) {
    assert.ok(Math.abs(Number(calculateRsd([...standards,area],12))-excelRsd[index])<1e-12);
    assert.equal(result.bracketingStandards[index].rsdPercent,excelRsd[index].toFixed(0));
  }
  assert.equal(result.standard.rsdPercent,calculateRsd(standards));
  assert.equal(calculateRsd(["100","200"]),"47.14"); // sample, not population, SD
  assert.equal(calculateRsd(["0","0"]),null);
  assert.equal(calculateRsd(["100"]),null);
});

test("bracket RSD rounds once to whole numbers and updates the saved payload",()=>{
  const source=report();
  source.standard.readings=Array.from({length:5},(_,index)=>({variable:"STD-1",inj:index+1,area:"100"}));
  const areas=["101.226","101.227","101.228","103.7","106.2"];
  source.bracketingStandards=areas.map((area,index)=>({variable:"B.STD-"+(index+1),number:index+1,inj:1,area}));
  const form=createReportForm(source);
  // 101.227 produces 0.499898...; rounding to two places first would incorrectly yield 1.
  assert.deepEqual(form.bracketingStandards.map(row=>row.rsdPercent),["0","0","1","2","3"]);
  assert.deepEqual(toReportPayload(form).bracketingStandards.map(row=>row.rsdPercent),["0","0","1","2","3"]);
  for(const [value,expected] of [["2.49","2"],["2.5","3"],["2.99","3"]]) {
    assert.equal(formatCorrectedValue(value),expected);
  }
  form.bracketingStandards[0].area="101.228";
  assert.equal(recalculateForm(form).bracketingStandards[0].rsdPercent,"1");
  assert.equal(form.standard.rsdPercent,"0.00");
});

test("time/unit correction follows chronological minutes and hours and clears dependent results",()=>{
  const source=report();
  source.timePoints=[
    {...source.timePoints[0],timeValue:2,timeUnit:"hours",timeHours:2},
    {...structuredClone(source.timePoints[0]),timeValue:15,timeUnit:"minutes",timeHours:0.25},
  ];
  let result=calculateReportDn(source);
  assert.equal(result.timePoints[0].correctedResults.units.unit1,"40.04");
  assert.equal(result.timePoints[1].correctedResults.units.unit1,"39.6");
  assert.equal(formatCorrectedValue(result.timePoints[1].correctedResults.units.unit1),"40");
  assert.equal(result.timePoints[0].correctedResults.units.unit2,"0");
  source.timePoints[1].readings[0].area="";
  result=calculateReportDn(source);
  assert.equal(result.timePoints[0].drugDissolvedPercent.unit1,"39.6");
  assert.equal(result.timePoints[0].correctionFactors.unit1,"0.440");
  assert.equal(result.timePoints[0].correctedResults.units.unit1,null);
  assert.equal(result.timePoints[0].correctedResults.average,null);
});

test("corrected statistics retain fractional values and include all six cells as the workbook does",()=>{
  const source=report();
  source.standard.readings=Array.from({length:5},(_,i)=>({inj:i+1,area:"900"}));
  source.weightsAndDilutions={P:"1",Ws:"1",V1:"1",V2:"1",V3:"1",V4:"1",V5:"1",Tv:"900",L:"1"};
  source.timePoints=[{timeValue:1,timeUnit:"hours",readings:["19","19.2","19.3"].map((area,i)=>({unit:i+1,area}))},
    {timeValue:2,timeUnit:"hours",readings:["28.4","29.5","30"].map((area,i)=>({unit:i+1,area}))}];
  const result=calculateReportDn(source);
  assert.deepEqual(result.timePoints[0].correctedResults.units,
    {unit1:"19",unit2:"19.2",unit3:"19.3",unit4:"0",unit5:"0",unit6:"0"});
  assert.equal(formatCorrectedValue(result.timePoints[0].correctedResults.average),"10");
  assert.equal(result.timePoints[0].correctedResults.minimum,"0");
  assert.equal(result.timePoints[0].correctedResults.maximum,"19.3");
  assert.equal(result.timePoints[0].correctedResults.rsdPercent,"109.55");
  assert.equal(formatCorrectedValue(result.timePoints[1].correctedResults.units.unit1),"29");
  assert.equal(formatCorrectedValue(result.timePoints[1].correctedResults.average),"15");
  assert.equal(result.timePoints[1].correctedResults.minimum,"0");
  assert.equal(formatCorrectedValue(result.timePoints[1].correctedResults.maximum),"30");
  assert.equal(result.timePoints[1].correctedResults.rsdPercent,"109.60");
});

test("clearing standards or weights clears only calculations which need those values",()=>{
  const source=report();
  const form=createReportForm(source);
  assert.equal(form.timePoints[0].correctionFactors.unit1,"0.440");
  assert.equal(form.timePoints[0].correctedResults.units.unit1,"39.6");
  assert.equal(form.timePoints[0].correctedResults.average,"6.6");
  assert.equal(form.timePoints[0].correctedResults.rsdPercent,"244.95");
  form.weightsAndDilutions.Tv="";
  let result=recalculateForm(form);
  assert.equal(result.timePoints[0].correctionFactors.unit1,"");
  assert.equal(result.timePoints[0].correctedResults.units.unit1,"");
  assert.equal(result.bracketingStandards[0].rsdPercent,calculateRsd([
    ...source.standard.readings.map(row=>row.area),"440665",
  ],0));
  result.standard.readings[0].area="";
  result=recalculateForm(result);
  assert.equal(result.standard.rsdPercent,"");
  assert.equal(result.bracketingStandards[0].rsdPercent,"");
  assert.equal(toReportPayload(result).timePoints[0].correctedResults.average,null);
});
