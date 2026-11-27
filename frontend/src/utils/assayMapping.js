import {calculateAssayReport} from "../../../shared/assay.js";
import {reportKey} from "../../../shared/reportNames.js";
export const assayId=r=>String(r.sourceKey??r.sourceVariableId??"");
export function assayMappingRows(reports,unassigned=[]){
 const rows=[];
 for(const report of reports.filter(r=>r.reportType==="assay")){
  for(const test of report.tests)for(const reading of test.readings)rows.push({id:assayId(reading),reading,test,reportKey:reportKey(report),saved:Boolean(report.savedId)});
  for(const reading of report.excludedReadings??[])rows.push({id:assayId(reading),reading,test:{name:reading.variable,weights:{}},reportKey:"",saved:Boolean(report.savedId)});
 }
 return [...rows,...unassigned.map(row=>({...row,id:assayId(row.reading),reportKey:"",saved:false}))];
}
export function addAssayDraft(reports,batchNo,id=crypto.randomUUID(),template){
 const batch=batchNo.trim();
 if(!batch)throw new Error("Enter a batch number for the new report.");
 if(reports.some(r=>r.batchNo.trim()===batch))throw new Error("That batch already has a report.");
 const source=reports.find(r=>r.reportType==="assay")??template;if(!source)throw new Error("No assay extraction is available.");
 const next=structuredClone(source);
 for(const key of ["savedId","_id","createdAt","updatedAt"])delete next[key];
 Object.assign(next,{batchNo:batch,sourceBatchNo:batch,sourceReportKey:"assay-new|"+id,sampleNumber:Math.max(0,...reports.map(r=>r.sampleNumber??0))+1,tests:[],excludedReadings:[],statistics:{}});
 return [...reports,calculateAssayReport(next)];
}
export function moveAssayReading(reports,unassigned,id,targetKey,testName,component,area){
 const state=structuredClone({reports,unassignedAssayReadings:unassigned});
 const row=assayMappingRows(state.reports,state.unassignedAssayReadings).find(r=>r.id===id);
 if(!row)throw new Error("Reading no longer exists.");if(row.saved)throw new Error("Delete the saved report before changing its mappings.");
 const target=targetKey?state.reports.find(r=>reportKey(r)===targetKey):null;
 if(targetKey&&!target)throw new Error("Choose an existing report.");
 if(target?.savedId)throw new Error("A saved report cannot receive readings.");
 if(target && (!testName.trim() || !target.components.some(c=>c.name===component)))throw new Error("Choose a test name and a component with reference standards.");
 for(const report of state.reports){
  for(const t of report.tests??[])t.readings=t.readings.filter(r=>assayId(r)!==id);
  report.tests=(report.tests??[]).filter(t=>t.readings.length);
  report.excludedReadings=(report.excludedReadings??[]).filter(r=>assayId(r)!==id);
 }
 state.unassignedAssayReadings=state.unassignedAssayReadings.filter(r=>assayId(r.reading)!==id);
 const reading={...row.reading,component:component||row.reading.component,area:area??row.reading.area};
 if(target){
  let test=target.tests.find(t=>t.name===testName.trim());
  if(!test){test={name:testName.trim(),sourceName:row.reading.variable,weights:structuredClone(row.test.weights??{}),readings:[]};target.tests.push(test);}
  test.readings.push(reading);
 }else state.unassignedAssayReadings.push({reading,test:{...row.test,readings:undefined}});
 state.reports=state.reports.map(r=>r.savedId?r:calculateAssayReport(r));
 return state;
}
export function removeAssayDraft(reports,unassigned,key){
 const source=reports.find(r=>reportKey(r)===key);if(!source)throw new Error("Report not found.");
 const next=structuredClone(unassigned);
 for(const t of source.tests)for(const reading of t.readings)next.push({reading:structuredClone(reading),test:{name:t.name,weights:structuredClone(t.weights)}});
 for(const reading of source.excludedReadings??[])next.push({reading:structuredClone(reading),test:{name:reading.variable,weights:{}}});
 return {reports:reports.filter(r=>reportKey(r)!==key),unassignedAssayReadings:next};
}
