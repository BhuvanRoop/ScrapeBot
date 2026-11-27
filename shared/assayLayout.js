import {ASSAY_STANDARD_FIELDS,ASSAY_TEST_FIELDS} from "./assay.js";
import {dateText} from "./dates.js";
export function assayTables(r){
 const componentNames=r.components.map(c=>c.name);
 const c=r.components??[],t=r.tests??[],text=v=>v==null?"":String(v);
 return [
  {title:"Reference details",head:["Component","WRS No.","Use before"],body:c.map(v=>[v.name,v.wrsNo??"",dateText(v.useBefore)])},
  {title:"Standard replicate details",head:["Component","Inj 1","Inj 2","Inj 3","Inj 4","Inj 5","Average","%RSD"],body:c.map(v=>[v.name,...[1,2,3,4,5].map(i=>text(v.standard.find(s=>Number(s.inj)===i)?.area)),text(v.averageArea),text(v.rsdPercent)])},
  {title:"Similarity factor",head:["Component","STD-2 weight","AREA 1","AREA 2","Average STD-2","Similarity"],body:c.map(v=>[v.name,text(v.weights.Ws2),...v.standard2.map(s=>text(s.area)),text(v.averageArea2),text(v.similarityFactor)])},
  {title:"Standard weights and dilutions",head:["Component",...ASSAY_STANDARD_FIELDS],body:c.map(v=>[v.name,...ASSAY_STANDARD_FIELDS.map(k=>text(v.weights[k]))])},
  {title:"Test weights and dilutions",head:["Test / condition",...ASSAY_TEST_FIELDS],body:t.map(v=>[v.name,...ASSAY_TEST_FIELDS.map(k=>text(v.weights[k]))])},
  {title:"Test AREA",head:["Test / condition",...componentNames],body:t.map(v=>[v.name,...componentNames.map(n=>text(v.readings.find(s=>s.component===n)?.area))])},
  {title:"Results - % of labelled amount",head:["Test / condition",...componentNames],body:t.map(v=>[v.name,...componentNames.map(n=>text(v.results[n]))])},
  {title:"Result statistics",head:["Metric",...componentNames],body:[["average","Average %"],["standardDeviation","Standard deviation"],["rsdPercent","%RSD"]].map(([k,l])=>[l,...componentNames.map(n=>r.statistics[n]?.[k]??"NA")])},
  {title:"Bracketing standard details",head:["Component","AREA","%RSD"],body:c.flatMap(v=>v.brackets.map(b=>[v.name,text(b.area),text(b.rsdPercent)]))},
  {title:"Sign-off",body:[["Analysed by",r.analysedBy??"","Checked by",r.checkedBy??""],["Analysed date",dateText(r.analysedDate),"Checked date",dateText(r.checkedDate)]]},
 ];
}
export {ASSAY_FORMULA,ASSAY_NOTES} from "./assay.js";
