import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import toast from "react-hot-toast";
import Navbar from "../components/Navbar.jsx";
import ReportSheet from "../components/ReportSheet.jsx";
import SavedReportEditor from "../components/SavedReportEditor.jsx";
import ReportEditHistory from "../components/ReportEditHistory.jsx";
import useAxios from "../../useAxios.js";
import "./createReport.css";
import "./allReports.css";
import { dateText, toIsoDate } from "../../../shared/dates.js";

const emptyFilters = {product:"",batchNo:"",analysisDate:"",reportType:"dissolution"};
function validDate(value) {
  if (!value) return true;
  return /^\d{2}\/\d{2}\/\d{4}$/.test(value) && Boolean(toIsoDate(value));
}

export default function AllReports() {
  const api = useAxios();
  const [searchParams]=useSearchParams();
  const [filters,setFilters] = useState(()=>({...emptyFilters,reportType:searchParams.get("reportType")==="assay"?"assay":"dissolution"}));
  const requestKey = JSON.stringify(filters);
  const [data,setData] = useState({key:null,reports:[],suggestions:{},error:""});
  const [exporting,setExporting] = useState("");
  const [editing,setEditing]=useState(null),[opening,setOpening]=useState("");
  const [refresh,setRefresh]=useState(0);
  const dateIsValid = validDate(filters.analysisDate);
  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    const timer = setTimeout(async () => {
      try {
        const options = {params:JSON.parse(requestKey),signal:controller.signal};
        const [result,suggestions] = await Promise.all([
          dateIsValid ? api.get("/reports",options) : Promise.resolve({data:{reports:[]}}),
          api.get("/reports/suggestions",options),
        ]);
        if (active) setData({
          key:requestKey,reports:result.data.reports,suggestions:suggestions.data,error:"",
        });
      } catch(error) {
        if (!active || controller.signal.aborted) return;
        setData({key:requestKey,reports:[],suggestions:{},
          error:error.response?.data?.message ?? "Unable to load reports."});
      }
    },200);
    return () => {active=false;clearTimeout(timer);controller.abort();};
  },[api,requestKey,dateIsValid,refresh]);

  const loading = data.key !== requestKey;
  const reports = loading || !dateIsValid ? [] : data.reports;
  const suggestions = data.key === requestKey ? data.suggestions : {};
  function changeFilter(key,value) {setFilters(previous=>({...previous,[key]:value}));}
  async function openEditor(id){
    if(editing||opening)return;setOpening(id);
    try{const response=await api.get("/reports/"+encodeURIComponent(id));setEditing(response.data.report);
      setData(previous=>({...previous,reports:previous.reports.map(r=>r._id===id?response.data.report:r)}));}
    catch(err){toast.error(err.response?.data?.message??"Unable to open the report.");}
    finally{setOpening("");}
  }
  async function saveEdit(payload){
    const response=await api.put("/reports/"+encodeURIComponent(editing._id),payload);
    setData(previous=>({...previous,reports:previous.reports.map(r=>r._id===response.data.report._id?response.data.report:r)}));
    setEditing(null);setRefresh(value=>value+1);toast.success("Report changes saved.");
  }
  async function download(type) {
    if (loading || exporting || !dateIsValid || !reports.length) return;
    setExporting(type);
    try {
      const response = await api.get("/reports/export/"+type,{params:filters,responseType:"blob"});
      const url = URL.createObjectURL(response.data);
      const link = document.createElement("a");
      link.href=url;
      link.download=filters.reportType+"-reports."+(type==="pdf"?"pdf":"xlsx");
      document.body.appendChild(link);link.click();link.remove();
      setTimeout(()=>URL.revokeObjectURL(url),1000);
      toast.success("Exported "+reports.length+" matching report(s).");
    } catch(error) {
      let body=error.response?.data;
      if (body instanceof Blob) {
        try{body=JSON.parse(await body.text());}catch{body=null;}
      }
      toast.error(body?.message ?? "Unable to export reports.");
    } finally {setExporting("");}
  }

  return <div className="app create-report-page">
    <Navbar />
    <main className="create-reports all-reports-page">
      <div className="create-reports-heading">
        <div><h1>Reports</h1><p>Submitted dissolution and assay calculation sheets</p></div>
        <Link className="btn btn-secondary" to="/upload">Upload a new report</Link>
      </div>
      <section className="reports-filters" aria-label="Report filters">
        <label>Report type
          <select aria-label="Report type filter" value={filters.reportType} disabled={Boolean(exporting||editing||opening)}
            onChange={event=>changeFilter("reportType",event.target.value)}>
            <option value="dissolution">Dissolution</option><option value="assay">Assay</option>
          </select>
        </label>
        {[
          ["product","Product","products","Type a product"],
          ["batchNo","Batch No.","batchNumbers","Type a batch number"],
          ["analysisDate","Date of analysis","analysisDates","DD/MM/YYYY"],
        ].map(([key,label,suggestionKey,placeholder]) => <label key={key}>{label}
          <input aria-label={label+" filter"} value={filters[key]} list={"report-suggestions-"+key}
            placeholder={placeholder} maxLength={key === "analysisDate" ? 10 : 200} disabled={Boolean(exporting||editing||opening)} autoComplete="off"
            onChange={event=>changeFilter(key,event.target.value)} />
          <datalist id={"report-suggestions-"+key}>
            {(suggestions[suggestionKey]??[]).map(value=><option value={key === "analysisDate" ? dateText(value) : value} key={value}/>)}
          </datalist>
        </label>)}
        <button className="btn btn-secondary" type="button" disabled={Boolean(exporting||editing||opening)}
          onClick={()=>setFilters({...emptyFilters})}>Clear filters</button>
      </section>
      {!dateIsValid && <p className="sheet-notice" role="status">Enter a complete valid analysis date in DD/MM/YYYY format, or clear the date filter.</p>}
      {loading && dateIsValid && <p role="status">Loading matching reports...</p>}
      {!loading && data.error && <p className="sheet-notice" role="alert">{data.error}</p>}
      <div className="reports-export-bar">
        <p aria-live="polite">{reports.length} matching report(s)</p>
        <div>
          <button className="btn btn-primary" type="button"
            disabled={loading || Boolean(exporting) || !dateIsValid || !reports.length}
            onClick={()=>download("pdf")}>{exporting==="pdf"?"Exporting PDF...":"Download PDFs"}</button>
          <button className="btn btn-secondary" type="button"
            disabled={loading || Boolean(exporting) || !dateIsValid || !reports.length}
            onClick={()=>download("excel")}>{exporting==="excel"?"Exporting Excel...":"Download Excel"}</button>
        </div>
      </div>
      {!loading && !data.error && dateIsValid && !reports.length &&
        <p role="status">No submitted reports match these filters.</p>}
      {reports.map(report=><article className="calculation-report submitted-report" key={report._id}
        aria-label={"Submitted report for "+report.batchNo}>
        <div className="report-batch-heading"><h2>Batch {report.batchNo}</h2>
          <button className="btn btn-secondary" type="button" disabled={Boolean(editing||opening||exporting)}
            onClick={()=>openEditor(report._id)}>{opening===report._id?"Opening...":"Edit report"}</button>
        </div>
        {editing?._id===report._id?<SavedReportEditor key={editing._id+":"+(editing.revision??0)} report={editing} onSave={saveEdit} onCancel={()=>setEditing(null)}/>:<ReportSheet report={{
          ...report,standard:report.standard??{readings:[]},
          bracketingStandards:report.bracketingStandards??[],
          timePoints:report.timePoints??[],
        }} collapsible />}
        <ReportEditHistory history={report.editHistory??[]}/>
      </article>)}
    </main>
  </div>;
}
