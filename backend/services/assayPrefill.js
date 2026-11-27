import {ASSAY_COMPONENTS,calculateAssayReport} from "../../shared/assay.js";
import {parseVariableName} from "../../shared/reportNames.js";

function referenceSlots(readings, count, variable, component) {
 const rows=structuredClone(readings??[]);
 for(let inj=1;inj<=count;inj++)if(!rows.some(r=>r.inj===inj))rows.push({variable,component,inj,area:""});
 return rows.sort((a,b)=>a.inj-b.inj);
}
export function mapAssayVariables(saved){
 const byComponent=new Map(),batches=new Map(),unmappedVariables=[];
 for(const [sourceIndex,raw] of saved.variables.entries()){
  const component=String(raw.component??"Unspecified component").trim();
  const row={variable:raw.variable,inj:Number(raw.inj),area:String(raw.area),sourceComponent:component,component:ASSAY_COMPONENTS.find(c=>c.toLowerCase()===component.toLowerCase())??component,sourceKey:String(raw._id??sourceIndex),
    ...(raw._id?{sourceVariableId:String(raw._id)}:{})};
  if(!byComponent.has(row.component))byComponent.set(row.component,{standard:[],standard2:[],brackets:[]});
  const group=byComponent.get(row.component);
  const parsed=parseVariableName(row.variable);
  if(parsed?.kind==="standard" && [1,2].includes(parsed.number)){group[parsed.number===1?"standard":"standard2"].push(row);continue;}
  if(parsed?.kind==="bracket" || /^(?:b[_. ]*(?:standard|std)|bkt[_. ]*(?:standard|std))$/i.test(row.variable)){group.brackets.push(row);continue;}
  if(parsed?.kind==="blank")continue;
  if(/^(?:(?:b[_. -]*)?(?:standard|std)|bkt|bracket)/i.test(row.variable)){
   unmappedVariables.push({...row,reason:"Reference name does not match Standard Solution-1, Standard Solution-2 or a bracket rule."});continue;
  }
  const split=row.variable.indexOf("_");
  const knownBatch=row.variable.match(/^\d+[-_][a-z]+[-_]\d+(?=$|[-_])/i)?.[0];
  const batch=parsed?.kind==="assay"?parsed.batchNo:knownBatch??(split<0?row.variable:row.variable.slice(0,split));
  if(!batches.has(batch))batches.set(batch,new Map());
  const tests=batches.get(batch);
  const testKey=row.variable+"|"+row.inj;
  if(!tests.has(testKey))tests.set(testKey,{name:row.variable,sourceName:row.variable,sourceTestKey:testKey,inj:row.inj,weights:{},readings:[]});
  tests.get(testKey).readings.push(row);
 }
 const componentNames=[...byComponent].filter(([,v])=>v.standard.length||v.standard2.length).map(([name])=>name);
 componentNames.sort((a,b)=>(ASSAY_COMPONENTS.indexOf(a)<0?99:ASSAY_COMPONENTS.indexOf(a))-(ASSAY_COMPONENTS.indexOf(b)<0?99:ASSAY_COMPONENTS.indexOf(b)));
 const reports=[...batches].map(([batchNo,tests],index)=>calculateAssayReport({
  reportType:"assay",formulaVersion:"assay-template-v1",sourceVariablesId:String(saved._id),
  sourceBatchNo:batchNo,sourceReportKey:"assay|"+encodeURIComponent(batchNo),batchNo,sampleNumber:index+1,
  product:"",condition:"",pack:"",timePoints:[],resultPlaces:1,
  components:componentNames.map(name=>{
   const source=[...byComponent].find(([key])=>key.toLowerCase()===name.toLowerCase())?.[1]??{};
   return {name,standard:referenceSlots(source.standard,5,"Standard Solution-1",name),
    standard2:referenceSlots(source.standard2,2,"Standard Solution-2",name),brackets:structuredClone(source.brackets??[]).sort((a,b)=>(parseVariableName(a.variable)?.number??0)-(parseVariableName(b.variable)?.number??0)||a.inj-b.inj),weights:{},wrsNo:"",useBefore:""};
  }),
  tests:[...tests.values()].map(t=>({...t,name:[...tests.values()].filter(s=>s.sourceName===t.sourceName).length>1?t.name+" (Injection "+t.inj+")":t.name,readings:t.readings.filter(r=>componentNames.includes(r.component))})),
  excludedReadings:[...tests.values()].flatMap(t=>t.readings.filter(r=>!componentNames.includes(r.component))),
  warnings:["Readings without reference standards are retained for review. Sorbic bracket RSD follows the supplied workbook's asymmetric denominator range; review source condition labels."],
 }));
 return {reportType:"assay",filename:saved.filename,extractedVariablesId:String(saved._id),sampleCount:reports.length,
  sampleOrder:reports.map(r=>r.batchNo),reports,unmappedVariables};
}
