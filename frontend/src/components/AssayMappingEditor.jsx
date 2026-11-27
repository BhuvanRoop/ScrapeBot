import {useState} from "react";
import {assayMappingRows} from "../utils/assayMapping.js";
import {reportKey,reportLabel} from "../../../shared/reportNames.js";
import "./AssayMappingEditor.css";
function MappingRow({row,reports,busy,onApply,rows}){
 const [target,setTarget]=useState(row.reportKey),[component,setComponent]=useState(row.reading.component),[area,setArea]=useState(row.reading.area);
 const test=row.test.name;
 const names=[...new Set(reports.flatMap(r=>r.components.map(c=>c.name)))];
 const disabled=busy||row.saved;
 return <tr><td>{row.reading.variable}</td><td>{row.reading.sourceComponent??row.reading.component}</td><td>{row.reading.inj}</td>
  <td><input aria-label={row.id+" AREA"} value={area} disabled={disabled} onChange={e=>setArea(e.target.value)}/></td>
  <td><select aria-label={row.id+" report"} value={target} disabled={disabled} onChange={e=>setTarget(e.target.value)}>
   <option value="">Unassigned</option>{reports.map(r=><option key={reportKey(r)} value={reportKey(r)} disabled={Boolean(r.savedId)}>{reportLabel(r)}</option>)}
  </select></td>
  <td><select aria-label={row.id+" component"} value={component} disabled={disabled} onChange={e=>setComponent(e.target.value)}>
   {!names.includes(component)&&<option value={component}>{component} (no reference standards)</option>}
   {names.map(n=><option key={n}>{n}</option>)}
  </select></td><td>
   <button type="button" disabled={disabled} onClick={()=>onApply([{id:row.id,target,test,component,area}])}>Apply mapping</button>
   {/* <button type="button" disabled={disabled||!target||!row.reportKey} onClick={()=>onApply(rows.filter(r=>r.reportKey===row.reportKey&&r.test.name===row.test.name).map(r=>({id:r.id,target,test,component:r.reading.component,area:r.id===row.id?area:r.reading.area})))}>Move whole test</button> */}
  </td></tr>;
}
export default function AssayMappingEditor({reports,unassigned=[],template,busy,onAdd,onApply}){
 const [batch,setBatch]=useState("");
 const rows=assayMappingRows(reports,unassigned);
 const references=reports[0]??template;
 return <section className="common-mapping-editor" aria-label="Assay variable mapping">
  <h2>Review and map assay variables</h2>
  <form onSubmit={e=>{e.preventDefault();onAdd(batch);setBatch("");}}>
   <label>New report batch number<input aria-label="New assay batch number" value={batch} disabled={busy} onChange={e=>setBatch(e.target.value)}/></label>
   <button type="submit" disabled={busy||!batch.trim()}>Create new assay report</button>
  </form>
  <p>Assign individual readings in a report. Duplicate component readings remain visible and must be resolved before saving. Empty drafts must be deleted or populated.</p>
  <div className="sheet-table-scroll">
    <table className="sheet-table assay-mapping-table">
     <colgroup>
      <col className="assay-mapping-variable"/><col className="assay-mapping-original-component"/>
      <col className="assay-mapping-injection"/><col className="assay-mapping-area"/>
      <col className="assay-mapping-report"/><col className="assay-mapping-component"/><col className="assay-mapping-action"/>
     </colgroup>
     <thead><tr>{["Original variable","Original component","Inj","AREA","Report","Mapped component","Action"].map(n=><th key={n}>{n}</th>)}</tr></thead>
   <tbody>{rows.map(row=><MappingRow key={[row.id,row.reportKey,row.test.name,row.reading.component,row.reading.area].join(":")} row={row} rows={rows} reports={reports} busy={busy} onApply={onApply}/>)}</tbody>
  </table></div>
  <details><summary>Common variables </summary>
   <div className="sheet-table-scroll"><table className="sheet-table"><thead><tr><th>Component</th><th>Type</th><th>Variable</th><th>Inj</th><th>AREA</th></tr></thead><tbody>
    {(references?.components??[]).flatMap(c=>["standard","standard2","brackets"].flatMap(type=>(c[type]??[]).map((r,i)=><tr key={c.name+type+i}><td>{c.name}</td><td>{type}</td><td>{r.variable}</td><td>{r.inj}</td><td>{r.area}</td></tr>)))}
   </tbody></table></div>
  </details>
 </section>;
}
