import DateInput from "./DateInput.jsx";
import {dateText} from "../../../shared/dates.js";
import {ASSAY_STANDARD_FIELDS,ASSAY_TEST_FIELDS,ASSAY_NOTES} from "../../../shared/assay.js";
export default function AssaySheet({report,editable=false,onChange=()=>{},standardsLocked=false}){
 const componentNames=report.components.map(c=>c.name);
 function field(label,value,path,computed=false,date=false){
  if(!editable)return <span className="sheet-value">{date?dateText(value):value??""}</span>;
  if(date)return <DateInput aria-label={label} value={value} onChange={e=>onChange(path,dateText(e.target.value))}/>;
  return <input aria-label={label} value={value??""} readOnly={computed} onChange={e=>onChange(path,e.target.value)}/>;
 }
 const table=(title,head,body)=><div className="sheet-table-scroll"><table className="sheet-table"><caption>{title}</caption>
  <thead><tr>{head.map((v,i)=><th key={i}>{v}</th>)}</tr></thead><tbody>{body.map((row,i)=><tr key={i}>{row.map((v,j)=><td key={j}>{v}</td>)}</tr>)}</tbody></table></div>;
 return <div className="report-paper">
  <div className="sheet-header"><div>{field("Organisation",report.organisationName,["organisationName"])}{field("Location",report.organisationLocation,["organisationLocation"])}</div>
   <h3>ASSAY CALCULATION SHEET<br/>Multiple Components</h3><img src="/logo.png" alt="Organisation logo"/></div>
  {table("Report details",["Field","Value"],[...[ ["product","Product"],["batchNo","Batch number"],["condition","Condition"],["pack","Pack"],["protocolNo","Protocol"],["experimentNo","Experiment number"]].map(([key,label])=>[label,field(label,report[key],[key])]),
   ["Date of analysis",field("Analysis date",report.analysisDate,["analysisDate"],false,true)]])}
  {table("Reference details",["Component","WRS No.","Use before"],report.components.map((c,i)=>[c.name,field(c.name+" WRS",c.wrsNo,["components",i,"wrsNo"]),field(c.name+" use before",c.useBefore,["components",i,"useBefore"],false,true)]))}
  {report.components.map((c,i)=><div key={c.name}>
   {table(c.name+" - Standard replicate details",["Injection","Standard 1 AREA"],c.standard.map((r,j)=>[
    r.inj,field(c.name+" standard AREA "+r.inj,r.area,["components",i,"standard",j,"area"],standardsLocked)]))}
   {table(c.name+" - Average, RSD and similarity",["Mean STD-1","%RSD","STD-2 AREA 1","STD-2 AREA 2","Mean STD-2","Similarity factor"],[[
    c.averageArea,c.rsdPercent,...[0,1].map(j=>field(c.name+" second standard AREA "+(j+1),c.standard2[j]?.area,["components",i,"standard2",j,"area"],standardsLocked)),c.averageArea2,c.similarityFactor]] )}
  </div>)}
  {table("Standard weights and dilution details",["Component",...ASSAY_STANDARD_FIELDS],report.components.map((c,i)=>[c.name,...ASSAY_STANDARD_FIELDS.map(key=>field(c.name+" "+key,c.weights[key],["components",i,"weights",key]))]))}
  {table("Observations - test weights and dilutions",["Test / condition",...ASSAY_TEST_FIELDS],report.tests.map((t,i)=>[
   field("Test name "+(i+1),t.name,["tests",i,"name"]),...ASSAY_TEST_FIELDS.map(key=>field(t.name+" "+key,t.weights[key],["tests",i,"weights",key]))]))}
  {table("Test AREA",["Test / condition",...componentNames],report.tests.map((t,i)=>[t.name,...componentNames.map(name=>{
   const index=t.readings.findIndex(r=>r.component===name);
   return index<0?"Missing AREA":field(t.name+" "+name+" AREA",t.readings[index].area,["tests",i,"readings",index,"area"]);
  })]))}
  {/* {ASSAY_NOTES.map(note=><p className="sheet-calculation-note" key={note}>{note}</p>)} */}
  {table("Results - % of labelled amount",["Test / condition",...componentNames],report.tests.map(t=>[t.name,...componentNames.map(n=>t.results[n]??"")]))}
  {table("Result statistics",["Metric",...componentNames],[ ["average","Average %"],["standardDeviation","Standard deviation"],["rsdPercent","%RSD"]].map(([k,l])=>[l,...componentNames.map(n=>report.statistics[n]?.[k]??"NA")]))}
  {table("Bracketing standard details",["Component","AREA","%RSD"],report.components.flatMap((c,i)=>c.brackets.map((b,j)=>[
   c.name,field(c.name+" bracket "+(j+1),b.area,["components",i,"brackets",j,"area"],standardsLocked),b.rsdPercent??"NA"])))}
  <div className="sheet-signatures">{[["analysedBy","Analysed by"],["checkedBy","Checked by"],["analysedDate","Analysed date"],["checkedDate","Checked date"]].map(([k,l])=><label key={k}>{l}{field(l,report[k],[k],false,k.endsWith("Date"))}</label>)}</div>
 </div>;
}
