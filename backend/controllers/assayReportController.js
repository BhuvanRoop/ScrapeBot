import AssayReport from "../models/assayReport.js";
import {calculateAssayReport,assayProblems} from "../../shared/assay.js";
import {toIsoDate} from "../../shared/dates.js";
export async function prepareAssayReport(data,mapped,{excludeReportId}={}){
 const fail=(status,message)=>{throw Object.assign(new Error(message),{status});};
 const original=mapped.reports.find(r=>r.sourceReportKey===data.sourceReportKey);
 const isNew=/^assay-new\|[a-f\d-]{36}$/i.test(data.sourceReportKey??"");
 const source=original??(isNew?mapped.reports[0]:null);
 if(!source)fail(422,"Invalid assay report reference.");
 if(!Array.isArray(data.tests)||!Array.isArray(data.components)||data.tests.some(t=>!t||typeof t.name!=="string"||!Array.isArray(t.readings)||t.readings.some(r=>!r||typeof r.component!=="string"))||data.components.some(c=>!c||typeof c.name!=="string"||!["standard","standard2","brackets"].every(k=>Array.isArray(c[k])&&c[k].every(r=>r&&typeof r==="object")))||["batchNo","analysedBy","checkedBy"].some(k=>data[k]!=null&&typeof data[k]!=="string"))
  fail(422,"Supply assay components and tests with their reading arrays.");
 const keys=["batchNo","product","condition","pack","experimentNo","protocolNo","organisationName","organisationLocation",
  "analysedBy","checkedBy","sheetNo","sopNo","components","tests","resultPlaces"];
 const input=Object.fromEntries(keys.filter(k=>Object.hasOwn(data,k)).map(k=>[k,data[k]]));
 Object.assign(input,{reportType:"assay",sourceVariablesId:source.sourceVariablesId,sourceReportKey:isNew?data.sourceReportKey:source.sourceReportKey,
  sourceBatchNo:original?.batchNo??data.batchNo,sampleNumber:original?.sampleNumber??mapped.reports.length+1,formulaVersion:"assay-template-v1",excludedReadings:original?.excludedReadings??[]});
 const sourceKey=r=>String(r.sourceKey??r.sourceVariableId??"");
 const pool=new Map(mapped.reports.flatMap(r=>[...r.tests.flatMap(t=>t.readings),...(r.excludedReadings??[])]).map(r=>[sourceKey(r),r]));
 const readings=(input.tests??[]).flatMap(t=>t.readings??[]);
 if(!readings.length || new Set(readings.map(sourceKey)).size!==readings.length || readings.some(r=>{
   const raw=pool.get(sourceKey(r));return !raw || raw.variable!==r.variable || Number(raw.inj)!==Number(r.inj);
 }))fail(422,"Each test reading must refer to a distinct test variable from this extraction. Standards cannot be reassigned as test readings.");
 if(input.components?.length!==source.components.length || input.components.some(c=>!source.components.some(s=>s.name===c.name)))
  fail(422,"Keep the shared reference components for this assay extraction.");
 const existing=await AssayReport.find({sourceVariablesId:source.sourceVariablesId,reportType:"assay",...(excludeReportId?{_id:{$ne:excludeReportId}}:{})}).lean();
 const used=new Set(existing.flatMap(r=>r.readingKeys??r.tests.flatMap(t=>t.readings.map(v=>String(v.sourceKey??v.sourceVariableId??"")))));
 if(readings.some(r=>used.has(sourceKey(r))))fail(409,"A selected reading is already assigned to a saved report. Delete that report before reassigning it.");
 input.readingKeys=readings.map(sourceKey);
 // Source metadata is trusted even when the scientist changes its component mapping.
 for(const reading of readings){const raw=pool.get(sourceKey(reading));reading.sourceKey=sourceKey(raw);reading.sourceComponent=raw.sourceComponent??raw.component;reading.sourceVariableId=raw.sourceVariableId;}
 const problems=assayProblems(input);
 for(const key of ["analysisDate","analysedDate","checkedDate"]){
  if(data[key]){const iso=toIsoDate(data[key]);if(!iso)problems.push(key+": enter DD/MM/YYYY.");else input[key]=iso;}
 }
 if(problems.length)fail(422,problems.join(" "));
 return new AssayReport(calculateAssayReport(input));
}
export async function saveAssay(data,mapped,res){
 const report=await prepareAssayReport(data,mapped);await report.save();
 return res.status(201).json({id:report._id,batchNo:report.batchNo,message:"Assay report saved."});
}
