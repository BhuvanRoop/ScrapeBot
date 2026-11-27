import AssayReport from "../models/assayReport.js";
import {calculateAssayReport,assayProblems} from "../../shared/assay.js";
import {toIsoDate} from "../../shared/dates.js";
export async function saveAssay(data,mapped,res){
 const original=mapped.reports.find(r=>r.sourceReportKey===data.sourceReportKey);
 const isNew=/^assay-new\|[a-f\d-]{36}$/i.test(data.sourceReportKey??"");
 const source=original??(isNew?mapped.reports[0]:null);
 if(!source)return res.status(422).json({message:"Invalid assay report reference."});
 if(!Array.isArray(data.tests)||!Array.isArray(data.components)||data.tests.some(t=>!t||typeof t.name!=="string"||!Array.isArray(t.readings)||t.readings.some(r=>!r||typeof r.component!=="string"))||data.components.some(c=>!c||typeof c.name!=="string"||!["standard","standard2","brackets"].every(k=>Array.isArray(c[k])&&c[k].every(r=>r&&typeof r==="object")))||["batchNo","analysedBy","checkedBy"].some(k=>data[k]!=null&&typeof data[k]!=="string"))
  return res.status(422).json({message:"Supply assay components and tests with their reading arrays."});
 const keys=["batchNo","product","condition","pack","experimentNo","protocolNo","organisationName","organisationLocation",
  "analysedBy","checkedBy","sheetNo","sopNo","components","tests","resultPlaces"];
 const input=Object.fromEntries(keys.filter(k=>Object.hasOwn(data,k)).map(k=>[k,data[k]]));
 Object.assign(input,{reportType:"assay",sourceVariablesId:source.sourceVariablesId,sourceReportKey:isNew?data.sourceReportKey:source.sourceReportKey,
  sourceBatchNo:original?.batchNo??data.batchNo,sampleNumber:original?.sampleNumber??mapped.reports.length+1,formulaVersion:"assay-template-v1",excludedReadings:original?.excludedReadings??[]});
 const pool=new Map(mapped.reports.flatMap(r=>[...r.tests.flatMap(t=>t.readings),...(r.excludedReadings??[])]).map(r=>[String(r.sourceKey),r]));
 const readings=(input.tests??[]).flatMap(t=>t.readings??[]);
 if(!readings.length || new Set(readings.map(r=>String(r.sourceKey))).size!==readings.length || readings.some(r=>{
   const raw=pool.get(String(r.sourceKey));return !raw || raw.variable!==r.variable || Number(raw.inj)!==Number(r.inj);
 }))return res.status(422).json({message:"Each test reading must refer to a distinct test variable from this extraction. Standards cannot be reassigned as test readings."});
 if(input.components?.length!==source.components.length || input.components.some(c=>!source.components.some(s=>s.name===c.name)))
  return res.status(422).json({message:"Keep the shared reference components for this assay extraction."});
 const existing=await AssayReport.find({sourceVariablesId:source.sourceVariablesId,reportType:"assay"}).lean();
 const used=new Set(existing.flatMap(r=>r.readingKeys??r.tests.flatMap(t=>t.readings.map(v=>String(v.sourceKey??v.sourceVariableId??"")))));
 if(readings.some(r=>used.has(String(r.sourceKey))))return res.status(409).json({message:"A selected reading is already assigned to a saved report. Delete that report before reassigning it."});
 input.readingKeys=readings.map(r=>String(r.sourceKey));
 // Source metadata is trusted even when the scientist changes its component mapping.
 for(const reading of readings){const raw=pool.get(String(reading.sourceKey));reading.sourceComponent=raw.sourceComponent??raw.component;reading.sourceVariableId=raw.sourceVariableId;}
 const problems=assayProblems(input);
 for(const key of ["analysisDate","analysedDate","checkedDate"]){
  if(data[key]){const iso=toIsoDate(data[key]);if(!iso)problems.push(key+": enter DD-MM-YYYY.");else input[key]=iso;}
 }
 if(problems.length)return res.status(422).json({message:problems.join(" ")});
 const report=new AssayReport(calculateAssayReport(input));await report.save();
 return res.status(201).json({id:report._id,batchNo:report.batchNo,message:"Assay report saved."});
}
