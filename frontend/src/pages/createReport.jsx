import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import toast from "react-hot-toast";
import Navbar from "../components/Navbar.jsx";
import useAxios from "../../useAxios.js";
import {
  UNITS, createReportForm, formatTime, getReportProblems, recalculateForm, toReportPayload,
} from "../utils/reportForm.js";
import "./createReport.css";
import ReportSheet from "../components/ReportSheet.jsx";
import AssayMappingEditor from "../components/AssayMappingEditor.jsx";
import {addAssayDraft,moveAssayReading,removeAssayDraft} from "../utils/assayMapping.js";
import {extractionFullySubmitted} from "../../../shared/dissolution.js";
import {reportKey,reportLabel} from "../../../shared/reportNames.js";
import {
  editMappedReading, getMappedReadings, moveBatchReadings,
  moveMappedReading, removeBatchReport,
} from "../utils/reportMapping.js";

function Field({ label, value, onChange, required = false, type = "text", ...props }) {
  return <input
    aria-label={label}
    type={type}
    inputMode={type === "text" && props.decimal ? "decimal" : undefined}
    value={value ?? ""}
    required={required}
    onChange={event => onChange(event.target.value)}
    {...Object.fromEntries(Object.entries(props).filter(([key]) => key !== "decimal"))}
  />;
}

export default function CreateReport() {
  const api = useAxios();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const id = searchParams.get("_id") ?? "";
  const sampleOrder = searchParams.get("sampleOrder") ?? "";
  const requestKey = id + ":" + sampleOrder;
  const [data, setData] = useState({ key: null, reports: [], error: "" });
  const [saving, setSaving] = useState({});
  const [saveErrors, setSaveErrors] = useState({});
  const [deleting, setDeleting] = useState("");

  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    let active = true;
    async function fetchPrefill() {
      try {
        const response = await api.get("/reports/prefill/" + encodeURIComponent(id), {
          signal: controller.signal,
          params: sampleOrder ? { sampleOrder } : undefined,
        });
        if (!Array.isArray(response.data.reports)) throw new Error("Invalid prefill response.");
        if (active) {
          setData({
            ...response.data, key: requestKey, error: "",
            assayTemplate:response.data.reportType==="assay"?response.data.reports[0]:null,
            unassignedAssayReadings:[],
            reports: response.data.reports.map(report => createReportForm({
              ...report,
              organisationName: report.organisationName || "CONCRESCO PHARMA TECH PVT LTD",
              organisationLocation: report.organisationLocation || "HYDERABAD",
              sheetNo: report.sheetNo || "VESMDR002-00",
              sopNo: report.sopNo || "ARD073-00",
            })),
            unassignedReadings: [],
          });
          setSaveErrors({});
          setSaving({});
        }
      } catch (error) {
        if (!active || controller.signal.aborted) return;
        setData({
          key: requestKey, reports: [],
          error: error.response?.data?.message ?? error.message ?? "Unable to load report data.",
        });
      }
    }
    fetchPrefill();
    return () => { active = false; controller.abort(); };
  }, [api, id, sampleOrder, requestKey]);

  const loading = Boolean(id) && data.key !== requestKey;
  const reports = loading ? [] : data.reports;
  const busy = Boolean(deleting) || Object.values(saving).some(Boolean);
  const mappingRows = loading ? [] : getMappedReadings(reports, data.unassignedReadings ?? []);
  useEffect(() => {
    if (data.key === requestKey && !data.error && !deleting &&
      !Object.values(saving).some(Boolean) && extractionFullySubmitted(data.reports)) {
      navigate(data.reportType==="assay"?"/reports?reportType=assay":"/reports", {replace:true});
    }
  }, [data, requestKey, saving, deleting, navigate]);

  function update(index, change) {
    const key = reportKey(reports[index]);
    setData(previous => ({
      ...previous,
      reports: previous.reports.map(report =>
        reportKey(report) === key ? recalculateForm(change(structuredClone(report))) : report
      ),
    }));
    setSaveErrors(previous => ({ ...previous, [key]: "" }));
  }

  function changeSheet(index, path, value) {
    if(reports[index].reportType==="assay" && path[0]==="components" && ["standard","standard2","brackets"].includes(path[2])){
      if(reports.some(r=>r.savedId)){toast.error("Delete saved assay reports before editing their shared standards.");return;}
      const component=reports[index].components[path[1]].name;
      setData(previous=>({...previous,reports:previous.reports.map(r=>{
        if(r.reportType!=="assay")return r;
        const next=structuredClone(r),c=next.components.find(c=>c.name===component);
        let object=c;for(const k of path.slice(2,-1))object=object[k];object[path.at(-1)]=value;
        return recalculateForm(next);
      })}));return;
    }
    if (path.length === 1 && path[0] === "batchNo" && value.trim() &&
      reports.some((report, otherIndex) => otherIndex !== index && report.batchNo.trim() === value.trim() &&
        (reports[index].reportType==="assay" || ((report.condition ?? "") === (reports[index].condition ?? "") && (report.pack ?? "") === (reports[index].pack ?? ""))))) {
      toast.error("That batch already has a report. Use the common mapping editor to move its readings.");
      return;
    }
    update(index, report => {
      let object = report;
      for (const key of path.slice(0,-1)) object = object[key];
      object[path.at(-1)] = value;
      return report;
    });
  }

  async function handleSubmit(event, index) {
    event.preventDefault();
    const form = reports[index];
    const key = reportKey(form);
    if (saving[key] || form.savedId || deleting) return;
    const problems = getReportProblems(form);
    if (problems.length) {
      setSaveErrors(previous => ({ ...previous, [key]: problems.join(" ") }));
      return;
    }
    setSaving(previous => ({ ...previous, [key]: true }));
    setSaveErrors(previous => ({ ...previous, [key]: "" }));
    try {
      const response = await api.post("/reports", { report: toReportPayload(form) });
      setData(previous => previous.key !== requestKey ? previous : {
        ...previous,
        reports: previous.reports.map(report =>
          reportKey(report) === key ? { ...report, batchNo: response.data.batchNo, savedId: response.data.id } : report
        ),
      });
      toast.success("Report saved for batch " + response.data.batchNo);
    } catch (error) {
      const body = error.response?.data;
      const message = body?.errors?.map(item => item.path + ": " + item.message).join(" ")
        || body?.message || "Unable to save this report.";
      setSaveErrors(previous => ({ ...previous, [key]: message }));
      toast.error(message);
    } finally {
      setSaving(previous => ({ ...previous, [key]: false }));
    }
  }

  function applyMapping(change) {
    if (busy) return;
    if (reports.some(report => !report.batchNo.trim())) {
      toast.error("Fill each batch number before mapping readings.");
      return;
    }
    try {
      const next = change(reports, data.unassignedReadings ?? []);
      next.reports = next.reports.map(report => report.savedId ? report : recalculateForm(report));
      setData(previous => previous.key === requestKey ? { ...previous, ...next } : previous);
      setSaveErrors({});
    } catch (error) {
      toast.error(error.message);
    }
  }

  function handleMoveAll(event) {
    event.preventDefault();
    const values = new FormData(event.currentTarget);
    applyMapping((current, unassigned) => moveBatchReadings(
      current, unassigned, values.get("sourceBatch"), values.get("targetBatch"),
    ));
  }

  async function handleDelete(report) {
    if (busy) return;
    const message = "Delete " + (report.savedId ? "the saved MongoDB report" : "the draft report") +
      " for batch " + reportLabel(report) + "? "
      // " readings will remain in the common editor as unassigned. The original extraction is retained.";
    if (!window.confirm(message)) return;
    setDeleting(reportKey(report));
    try {
      if (report.savedId) await api.delete("/reports/" + encodeURIComponent(report.savedId), {
        params: { sourceVariablesId: id },
      });
      setData(previous => previous.key === requestKey ? {
        ...previous,
        ...(report.reportType==="assay"?{...removeAssayDraft(previous.reports,previous.unassignedAssayReadings??[],reportKey(report)),assayTemplate:report}:removeBatchReport(previous.reports, previous.unassignedReadings ?? [], reportKey(report))),
      } : previous);
      setSaveErrors(previous => ({ ...previous, [reportKey(report)]: "" }));
      toast.success("Report deleted for batch " + report.batchNo);
    } catch (error) {
      toast.error(error.response?.data?.message ?? error.message ?? "Unable to delete this report.");
    } finally {
      setDeleting("");
    }
  }

  return <div className="app create-report-page">
    <Navbar />
    <main className="create-reports">
      <div className="create-reports-heading">
        <div><h1>Create calculation reports</h1>
          {/* <p>One sheet per batch, stability condition and pack. Extracted readings, weights and dilution details, and both sign-off names are required.</p> */}
        </div>
        <Link className="btn btn-secondary" to="/upload">Back to upload</Link>
      </div>

      {!id && <p role="alert">No extraction ID was supplied. Open this page from the upload results.</p>}
      {loading && <p role="status">Loading saved extraction and mapping samples…</p>}
      {!loading && data.error && <p className="sheet-notice" role="alert">{data.error}</p>}

      {reports.length > 0 && <>
        <p>{data.filename} · {reports.length} batch reports</p>
        {/* <p>All batches use Standard Solution-1. B.Standard readings are shared in numerical order.</p> */}
      </>}
      {!loading && !data.error && id && data.key === requestKey && !reports.length &&
        <p role="status">{data.sampleCount > 0
          ? data.reportType==="assay"?"No batch reports remain. Create a new assay report below and map the retained readings to it.":"No batch reports remain. Reload the page to restore drafts from the original extraction."
          : "No batch readings matched the report naming rules."}</p>}
      {!loading && data.unmappedVariables?.length > 0 &&
        <details className="sheet-notice">
          <summary>{data.unmappedVariables.length} variables left unmapped — these warnings do not prevent saving reports</summary>
          <ul>{data.unmappedVariables.map((row, index) =>
            <li key={index}>{row.variable}: {row.reason}</li>
          )}</ul>
        </details>}

      {reports.map((report, index) => {
        const problems = getReportProblems(report);
        const key = reportKey(report);
        return <form className="calculation-report" key={requestKey + ":" + key}
          aria-label={"Calculation report for " + reportLabel(report)}
          onSubmit={event => handleSubmit(event, index)}>
          <div className="report-batch-heading">
            <h2>Sample {report.sampleNumber} · Batch {reportLabel(report)}</h2>
            {report.savedId && <span role="status">Saved · {report.savedId}</span>}
            <button className="btn report-delete-button" type="button"
              aria-label={"Delete report for " + reportLabel(report)}
              disabled={busy} onClick={() => handleDelete(report)}>
              {deleting === key ? "Deleting..." : "Delete report"}
            </button>
          </div>
          {/* {report.warnings?.length > 0 && <div className="sheet-notice" role="status">
            <strong>Warnings — saving is allowed</strong>
            <ul>{report.warnings.map((warning, warningIndex) => <li key={warningIndex}>{warning}</li>)}</ul>
          </div>} */}
          {problems.length > 0 && <div className="sheet-notice" role="status">
            <strong>Review before saving</strong>
            <ul>{problems.map((problem, issueIndex) => <li key={issueIndex}>{problem}</li>)}</ul>
          </div>}
          <fieldset className="sheet-fields" disabled={Boolean(saving[key] || report.savedId || deleting)}>
            <ReportSheet report={report} editable standardsLocked={reports.some(r=>r.reportType==="assay"&&r.savedId)} onChange={(path,value) => changeSheet(index,path,value)} />
          </fieldset>
          {saveErrors[key] && <p className="sheet-notice" role="alert">{saveErrors[key]}</p>}
          <div className="report-submit">
            <button className="btn btn-primary" type="submit"
              disabled={Boolean(saving[key] || report.savedId || deleting)}>
              {saving[key] ? "Saving…" : report.savedId ? "Report saved" : "Save report for " + report.batchNo}
            </button>
          </div>
        </form>;
      })}
      {data.reportType==="assay" && <AssayMappingEditor reports={reports} template={data.assayTemplate}
        unassigned={data.unassignedAssayReadings??[]} busy={busy}
        onAdd={batch=>{try{const next=addAssayDraft(reports,batch,crypto.randomUUID(),data.assayTemplate);setData(p=>({...p,reports:next}));setSaveErrors({});}catch(e){toast.error(e.message);}}}
        onApply={changes=>{try{
          let state={reports,unassignedAssayReadings:data.unassignedAssayReadings??[]};
          for(const c of changes)state=moveAssayReading(state.reports,state.unassignedAssayReadings,c.id,c.target,c.test,c.component,c.area);
          setData(p=>({...p,...state}));setSaveErrors({});
        }catch(e){toast.error(e.message);}}}/>}
      {mappingRows.length > 0 && <section className="common-mapping-editor" aria-label="Common variable mapping">
        <h2>Review and map variables for all batches</h2>
        {/* <p>Select the correct batch for each reading. Its original variable name is kept for reference.
          Moving or editing a reading clears calculated results for the affected sheets.</p> */}
        <form className="batch-merge-form" onSubmit={handleMoveAll}>
          <label>Move all readings from
            <select name="sourceBatch" aria-label="Source batch for bulk mapping" required disabled={busy}>
              <option value="">Select source batch</option>
              {reports.map(report => <option key={reportKey(report)} value={reportKey(report)} disabled={Boolean(report.savedId)}>
                {reportLabel(report)}
              </option>)}
            </select>
          </label>
          <label>To batch
            <select name="targetBatch" aria-label="Target batch for bulk mapping" required disabled={busy}>
              <option value="">Select target batch</option>
              {reports.map(report => <option key={reportKey(report)} value={reportKey(report)} disabled={Boolean(report.savedId)}>
                {reportLabel(report)}
              </option>)}
            </select>
          </label>
          <button type="submit" className="btn btn-secondary" disabled={busy || reports.length < 2}>Move readings</button>
        </form>
        {(data.unassignedReadings?.length ?? 0) > 0 && <p className="sheet-notice" role="status">
          {data.unassignedReadings.length} readings have no assigned batch. Select a batch below to include them in a report.
        </p>}
        <div className="sheet-table-scroll"><table className="sheet-table common-mapping-table">
          <thead><tr><th>Original variable</th><th>Batch No.</th><th>Time</th><th>Inj</th><th>Unit</th><th>AREA</th></tr></thead>
          <tbody>{mappingRows.map((row, rowIndex) => <tr key={row.id}>
            <td>{row.reading.variable}</td>
            <td><select aria-label={"Batch for " + row.reading.variable + ", reading " + (rowIndex + 1)}
              value={row.reportKey} disabled={busy || row.saved}
              onChange={event => {
                const target = event.target.value;
                applyMapping((current, unassigned) => moveMappedReading(current, unassigned, row.id, target));
              }}>
              <option value="">Unassigned</option>
              {reports.map(report => <option key={reportKey(report)} value={reportKey(report)} disabled={Boolean(report.savedId)}>
                {reportLabel(report)}
              </option>)}
            </select></td>
            <td>{formatTime(row)}</td><td>{row.reading.inj}</td>
            <td><select aria-label={"Unit for " + row.reading.variable + ", reading " + (rowIndex + 1)}
              value={row.reading.unit} disabled={busy || row.saved}
              onChange={event => {
                const unit = event.target.value;
                applyMapping((current, unassigned) => editMappedReading(current, unassigned, row.id, "unit", unit));
              }}>
              {UNITS.map(unit => <option value={unit} key={unit}>UNIT-{unit}</option>)}
            </select></td>
            <td><Field label={"AREA for " + row.reading.variable + ", reading " + (rowIndex + 1)}
              value={row.reading.area} decimal disabled={busy || row.saved}
              onChange={value => applyMapping((current, unassigned) =>
                editMappedReading(current, unassigned, row.id, "area", value)
              )} /></td>
          </tr>)}</tbody>
        </table></div>
      </section>}
    </main>
  </div>;
}
