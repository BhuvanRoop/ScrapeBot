import {useState} from "react";
import ReportSheet from "./ReportSheet.jsx";
import {createReportForm,recalculateForm,getReportProblems,toReportPayload} from "../utils/reportForm.js";

export default function SavedReportEditor({report,onSave,onCancel}) {
  const [draft,setDraft]=useState(()=>createReportForm(report));
  const [remarks,setRemarks]=useState("");
  const [saving,setSaving]=useState(false),[error,setError]=useState("");
  function change(path,value){
    setDraft(previous=>{
      const next=structuredClone(previous);let object=next;
      for(const key of path.slice(0,-1))object=object[key];
      object[path.at(-1)]=value;
      return recalculateForm(next);
    });setError("");
  }
  async function submit(event){
    event.preventDefault();if(saving)return;
    const problems=getReportProblems(draft);
    if(!remarks.trim())problems.push("Edit remarks are compulsory.");
    if(problems.length){setError(problems.join(" "));return;}
    setSaving(true);setError("");
    try{
      const values=toReportPayload(draft);
      for(const key of ["editHistory","revision","_id","__v","createdAt","updatedAt"])delete values[key];
      await onSave({report:values,remarks:remarks.trim(),revision:report.revision??0});
    }
    catch(err){setError(err.response?.data?.errors?.map(e=>e.path+": "+e.message).join(" ")||err.response?.data?.message||err.message||"Unable to save changes.");}
    finally{setSaving(false);}
  }
  return <form className="saved-report-editor" aria-label={"Edit report for "+report.batchNo} onSubmit={submit}>
    <fieldset className="sheet-fields" disabled={saving}>
      <ReportSheet report={draft} editable onChange={change}/>
      <label className="edit-remarks">Edit remarks (required)
        <textarea aria-label="Edit remarks" required maxLength={2000} rows={3} value={remarks}
          onChange={e=>setRemarks(e.target.value)} placeholder="Describe what changed and why"/>
      </label>
    </fieldset>
    {error&&<p className="sheet-notice" role="alert">{error}</p>}
    <div className="report-edit-actions">
      <button className="btn btn-secondary" type="button" disabled={saving} onClick={onCancel}>Cancel</button>
      <button className="btn btn-primary" type="submit" disabled={saving}>{saving?"Saving changes...":"Save changes"}</button>
    </div>
  </form>;
}
