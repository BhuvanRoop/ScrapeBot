import {useId} from "react";
import "./uploadOptions.css";

function MultipleInputs({label,values,onChange,placeholder}) {
  const id=useId();
  return <div className="upload-multiple-inputs">
    <h3>{label}</h3>
    {values.map((value,index)=><div className="upload-option-row" key={index}>
      <label htmlFor={id+index}>{label} {index+1}</label>
      <input id={id+index} value={value} maxLength={200} placeholder={placeholder}
        onChange={event=>onChange(values.map((v,i)=>i===index?event.target.value:v))}/>
      <button className="btn btn-secondary" type="button" aria-label={"Remove "+label+" "+(index+1)}
        onClick={()=>onChange(values.length===1?[""]:values.filter((_,i)=>i!==index))}>Remove</button>
    </div>)}
    <button className="btn btn-secondary" type="button" onClick={()=>onChange([...values,""])}>Add {label.toLowerCase()}</button>
  </div>;
}

export default function UploadOptions({value,onChange,disabled=false}) {
  const update=(key,next)=>onChange({...value,[key]:next});
  return <fieldset className="upload-options" disabled={disabled}>
    <legend>Report details for extraction</legend>
    <label className="upload-report-type">Report type
      <select value={value.reportType} onChange={event=>update("reportType",event.target.value)}>
        <option value="dissolution">Dissolution</option><option value="assay">Assay</option>
      </select>
    </label>
    <MultipleInputs label="Batch number" values={value.batchNumbers} onChange={next=>update("batchNumbers",next)} placeholder="e.g. 030-A-012"/>
    <p>Enter the batch IDs of the tests you want to extract.</p>
    {value.reportType==="assay"&&<>
      <MultipleInputs label="Component" values={value.components} onChange={next=>update("components",next)} placeholder="Component name from the summary table"/>
      <p>Enter each component to include, using its name in the summary report. </p>
    </>}
  </fieldset>;
}
