import {calculateRatio,calculateRsd,averageStandardArea} from "./dissolution.js";
import {toIsoDate} from "./dates.js";
export const ASSAY_COMPONENTS=["Ascorbic acid","Sorbic acid","Methyl paraben","Propyl paraben"];
export const ASSAY_STANDARD_FIELDS=["Ws","V1","V2","V3","V4","V5","AW","LC","P","Ws2"];
export const ASSAY_TEST_FIELDS=["sampleWeight","V6","V7","V8","V9","V10","V11","V12"];
export const ASSAY_FORMULA="Assay % = An/As x Ws/V1 x V2/V3 x V4/V5 x P x AW/LC x V6/sampleWeight x V8/V7 x V10/V9 x V12/V11";
export const ASSAY_NOTES=[ASSAY_FORMULA,
 "Similarity = (STD-2 average / STD-1 average) x (STD-1 weight / STD-2 weight).",
 "Standard %RSD = 100 x STDEV.S(STD-1 AREAs) / rounded STD-1 average.",
 "Bracket %RSD = 100 x STDEV.S(STD-1 AREAs, bracket) / AVERAGE(STD-1 AREAs, bracket). For Sorbic acid only, the denominator uses STD-1 injections 2-5 and the bracket, matching the supplied template.",
 "Result statistics use rounded assay results. Average and sample SD round to one decimal; result %RSD = 100 x rounded SD / rounded average, rounded to one decimal."];
const positive=value=>/^\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?$/.test(String(value??"")) && Number(value)>0 && Number.isFinite(Number(value));
const testArea=value=>positive(value)||/^0(?:\.0+)?$/.test(String(value??""));
const round=(value,places)=>Number.isFinite(value)?calculateRatio([String(value)],["1"],places):null;
export function calculateAssayReport(input){
 const report=structuredClone(input);
 for(const c of report.components??[]){
  const s=c.standard??[],s2=c.standard2??[];
  const raw=averageStandardArea(s),raw2=averageStandardArea(s2,2);
  c.averageArea=raw==null?null:calculateRatio([raw],["1"],0);
  c.averageArea2=raw2==null?null:calculateRatio([raw2],["1"],1);
  const rsd=calculateRsd(s.map(r=>r.area),12);
  c.rsdPercent=raw&&rsd?round(Number(rsd)*Number(raw)/Number(c.averageArea),1):null;
  const w=c.weights??{};
  c.similarityFactor=calculateRatio([c.averageArea2,w.Ws],[c.averageArea,w.Ws2],2);
  for(const b of c.brackets??[]){
   const values=[...s.map(r=>r.area),b.area];
   const r=calculateRsd(values,12);
   const mean=values.reduce((sum,v)=>sum+Number(v),0)/values.length;
   // Match K45 in supplied templates: Sorbic denominator excludes injection 1.
   const den=c.name.toLowerCase()==="sorbic acid"?[...s.slice(1).map(r=>r.area),b.area]:values;
   const avg=den.reduce((sum,v)=>sum+Number(v),0)/den.length;
   b.rsdPercent=raw&&r?round(Number(r)*mean/avg,1):null;
  }
 }
 for(const row of report.tests??[]){
  row.results={};
  for(const c of report.components??[]){
   const matches=(row.readings??[]).filter(r=>r.component.toLowerCase()===c.name.toLowerCase());
   const w=c.weights??{},t=row.weights??{};
   row.results[c.name]=matches.length===1?calculateRatio(
    [matches[0].area,w.Ws,w.V2,w.V4,w.P,w.AW,t.V6,t.V8,t.V10,t.V12],
    [c.averageArea,w.V1,w.V3,w.V5,w.LC,t.sampleWeight,t.V7,t.V9,t.V11],Number(report.resultPlaces??1)):null;
  }
 }
 report.statistics={};
 for(const c of report.components??[]){
  const values=(report.tests??[]).map(r=>r.results[c.name]).filter(v=>v!=null);
  // Results already have a fixed number of decimal places. Sum their decimal
  // integers so an exact x.x5 mean rounds half-up, without binary float drift.
  const resultPlaces=Number(report.resultPlaces??1);
  const sum=values.reduce((total,value)=>total+BigInt(value.replace(".","")),0n);
  const mean=values.length?calculateRatio([sum.toString()],[String(values.length),String(10**resultPlaces)],1):null;
  const sd=values.length>1?round(Math.sqrt(values.reduce((s,v)=>s+(Number(v)-Number(values.reduce((s,v)=>s+Number(v),0)/values.length))**2,0)/(values.length-1)),1):null;
  report.statistics[c.name]={average:mean,standardDeviation:sd,rsdPercent:sd&&mean?calculateRatio([sd,"100"],[mean],1):null};
 }
 return report;
}
export function assayProblems(report){
 const problems=[];
 if(![0,1,2,3].includes(Number(report.resultPlaces??1)))problems.push("Result decimals must be 0-3.");
 if(!report.components?.length || new Set(report.components.map(c=>c.name)).size!==report.components.length || report.components.some(c=>!c.name?.trim()))problems.push("Distinct assay components are required.");
 if(!report.batchNo?.trim())problems.push("Batch number is required.");
 for(const k of ["analysisDate","analysedDate","checkedDate"])if(report[k]&&!toIsoDate(report[k]))problems.push(k+": enter a valid DD-MM-YYYY date.");
 for(const key of ["analysedBy","checkedBy"])if(!report[key]?.trim())problems.push(key+" is required.");
 for(const c of report.components??[]){
  if(c.useBefore&&!toIsoDate(c.useBefore))problems.push(c.name+": invalid use-before date.");
  if(!c.brackets?.length||c.brackets.some(b=>!positive(b.area)))problems.push(c.name+": valid bracket AREAs are required.");
  if(averageStandardArea(c.standard??[])==null)problems.push(c.name+": five valid standard injections 1-5 are required.");
  if(averageStandardArea(c.standard2??[],2)==null)problems.push(c.name+": two valid second-standard injections are required.");
  for(const key of ASSAY_STANDARD_FIELDS)if(!positive(c.weights?.[key]))problems.push(c.name+": "+key+" must be positive.");
 }
 if(!report.tests?.length)problems.push("At least one test is required.");
 if(new Set((report.tests??[]).map(t=>t.name?.trim())).size!==(report.tests??[]).length)problems.push("Each test needs a distinct name.");
 for(const t of report.tests??[]){
  if(!t.name?.trim())problems.push("Test name is required.");
  if(t.readings.some(r=>!report.components.some(c=>c.name===r.component)))problems.push(t.name+": select a component with reference standards for every mapped reading.");
  for(const key of ASSAY_TEST_FIELDS)if(!positive(t.weights?.[key]))problems.push(t.name+": "+key+" must be positive.");
  for(const c of report.components??[]){const rows=t.readings.filter(r=>r.component===c.name);if(rows.length!==1||!testArea(rows[0]?.area))problems.push(t.name+": review "+c.name+" AREA.");}
 }
 return problems;
}
