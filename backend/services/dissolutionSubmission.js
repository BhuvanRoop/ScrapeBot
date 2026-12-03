import Report from "../models/report.js";
import {calculateReportResults,UNIT_NUMBERS} from "../../shared/dissolution.js";
import {toIsoDate} from "../../shared/dates.js";

export function prepareDissolutionReport(data,mapped,{editing=false}={}) {
  const fail=(message,path)=>{throw Object.assign(new Error(message),{status:422,...(path?{errors:[{path,message}]}:{})});};
  const sourceBatchNo=typeof(data.sourceBatchNo??data.batchNo)==="string"?(data.sourceBatchNo??data.batchNo).trim():"";
  const candidates=mapped.reports.filter(r=>r.batchNo===sourceBatchNo);
  const original=data.sourceReportKey?candidates.find(r=>r.sourceReportKey===data.sourceReportKey):candidates.length===1?candidates[0]:null;
  if(!original)fail("Select a valid original batch, stability condition and pack from the source extraction.");
  if(!editing&&(!data.standard2||typeof data.standard2!=="object"||Array.isArray(data.standard2)))
    fail("Complete the Standard 2 readings, weights and dilution details.","standard2");
  const allowed=["sourceVariablesId","sampleNumber","batchNo","sourceBatchNo","sourceReportKey","condition","pack",
    "organisationName","organisationLocation","product","experimentNo","analysisDate","wrsNo","useBefore",
    "weightsAndDilutions","standard","standard2","similarityFactor","bracketingStandards","timePoints",
    "analysedBy","analysedDate","checkedBy","checkedDate","sheetNo","sopNo"];
  const payload=Object.fromEntries(allowed.filter(k=>Object.hasOwn(data,k)).map(k=>[k,data[k]]));
  payload.pack=data.pack??"";
  for(const key of ["analysisDate","useBefore","analysedDate","checkedDate"]){
    if(payload[key]==null||payload[key]===""){delete payload[key];continue;}
    const iso=toIsoDate(payload[key]);if(!iso)fail(key+": enter a valid date in DD/MM/YYYY format.",key);payload[key]=iso;
  }
  payload.sourceBatchNo=sourceBatchNo;payload.sourceReportKey=original.sourceReportKey;
  // AREA cells are derived from the mapped readings, including when a client
  // submits stale calculated/display fields after editing a reading.
  if(Array.isArray(payload.timePoints))payload.timePoints=payload.timePoints.map(point=>({...point,
    testAreas:Object.fromEntries(UNIT_NUMBERS.map(unit=>{
      const rows=(point.readings??[]).filter(r=>Number(r.unit)===unit);
      return ["unit"+unit,rows.length===1?rows[0].area:null];
    })),
  }));
  return new Report(calculateReportResults(payload));
}
