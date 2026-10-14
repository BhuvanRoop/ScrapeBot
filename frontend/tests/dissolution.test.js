import assert from "node:assert/strict";
import {test} from "node:test";
import {calculateDn,calculateReportDn,extractionFullySubmitted} from "../../shared/dissolution.js";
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
