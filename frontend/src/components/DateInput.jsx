import {dateText,toIsoDate} from "../../../shared/dates.js";

// Native date inputs require ISO values and choose their display format from
// browser locale. Report dates must consistently display and accept DD-MM-YYYY.
export default function DateInput({value,onChange, ...props}) {
  return <span style={{display:"inline-flex",position:"relative",width:"100%"}}>
    <input {...props} type="text" value={dateText(value)} onChange={onChange}
    style={{...props.style,paddingRight:32}}
    placeholder="DD-MM-YYYY" pattern="[0-9]{2}-[0-9]{2}-[0-9]{4}"
    maxLength={10} title="Enter a valid date in DD-MM-YYYY format" />
    {!props.readOnly && <>
      <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
        style={{position:"absolute",right:8,top:"50%",transform:"translateY(-50%)",width:16,height:16,pointerEvents:"none"}}>
        <rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 11h18"/>
      </svg>
      <input type="date" aria-label={(props["aria-label"] ?? "Date")+" calendar"}
        value={toIsoDate(value)} onChange={onChange} disabled={props.disabled}
        style={{position:"absolute",right:0,top:0,width:32,height:"100%",opacity:0,cursor:"pointer"}} />
    </>}
  </span>;
}
