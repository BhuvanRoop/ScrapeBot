import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import toast from "react-hot-toast";
import Navbar from "../components/Navbar.jsx";
import useAxios from "../../useAxios.js";
import {
  UNITS, createReportForm, formatTime, getReportProblems, toReportPayload,
} from "../utils/reportForm.js";
import "./createReport.css";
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

function UnitTable({ report, title, section, change, corrected = false }) {
  return <div className="sheet-table-scroll">
    <table className="sheet-table">
      <caption>{title}</caption>
      <thead><tr>
        <th scope="col">TIME</th>
        {UNITS.map(unit => <th scope="col" key={unit}>UNIT-{unit}</th>)}
        {corrected && ["AVG", "MIN", "MAX", "%RSD"].map(label =>
          <th scope="col" key={label}>{label}</th>
        )}
      </tr></thead>
      <tbody>{report.timePoints.map((point, pointIndex) =>
        <tr key={point.timeUnit + ":" + point.timeValue}>
          <th scope="row">{formatTime(point)}</th>
          {UNITS.map(unit => {
            const label = title + ", " + formatTime(point) + ", unit " + unit;
            if (section === "testAreas") {
              const matches = point.readings
                .map((row, index) => ({ row, index }))
                .filter(({ row }) => Number(row.unit) === unit);
              return <td key={unit} className="sheet-extracted">
                {matches.length === 1 ? <Field
                  label={label} value={matches[0].row.area} required decimal
                  onChange={value => change(pointIndex, matches[0].index, value)}
                /> : <span className={matches.length > 1 ? "sheet-conflict" : ""}>
                  {matches.length > 1 ? "Review duplicates" : "—"}
                </span>}
              </td>;
            }
            return <td key={unit}><Field label={label} decimal
              value={corrected ? point.correctedResults.units["unit" + unit] : point[section]["unit" + unit]}
              onChange={value => change(pointIndex, "unit" + unit, value)}
            /></td>;
          })}
          {corrected && ["average", "minimum", "maximum", "rsdPercent"].map(key =>
            <td key={key}><Field decimal
              label={title + ", " + formatTime(point) + ", " + key}
              value={point.correctedResults[key]}
              onChange={value => change(pointIndex, key, value)}
            /></td>
          )}
        </tr>
      )}</tbody>
    </table>
  </div>;
}

export default function CreateReport() {
  const api = useAxios();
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
  function update(index, change) {
    const batchNo = reports[index].batchNo;
    setData(previous => ({
      ...previous,
      reports: previous.reports.map(report =>
        report.batchNo === batchNo ? change(structuredClone(report)) : report
      ),
    }));
    setSaveErrors(previous => ({ ...previous, [batchNo]: "" }));
  }

  function updatePoint(index, pointIndex, section, key, value) {
    update(index, report => {
      const point = report.timePoints[pointIndex];
      if (section === "readings") point.readings[key].area = value;
      else if (section === "correctedResults") {
        if (key.startsWith("unit")) point.correctedResults.units[key] = value;
        else point.correctedResults[key] = value;
      } else point[section][key] = value;
      return report;
    });
  }

  async function handleSubmit(event, index) {
    event.preventDefault();
    const form = reports[index];
    const batchNo = form.batchNo;
    if (saving[batchNo] || form.savedId || deleting) return;
    const problems = getReportProblems(form);
    if (problems.length) {
      setSaveErrors(previous => ({ ...previous, [batchNo]: problems.join(" ") }));
      return;
    }
    setSaving(previous => ({ ...previous, [batchNo]: true }));
    setSaveErrors(previous => ({ ...previous, [batchNo]: "" }));
    try {
      const response = await api.post("/reports", { report: toReportPayload(form) });
      setData(previous => previous.key !== requestKey ? previous : {
        ...previous,
        reports: previous.reports.map(report =>
          report.batchNo === batchNo ? { ...report, savedId: response.data.id } : report
        ),
      });
      toast.success("Report saved for batch " + form.batchNo);
    } catch (error) {
      const body = error.response?.data;
      const message = body?.errors?.map(item => item.path + ": " + item.message).join(" ")
        || body?.message || "Unable to save this report.";
      setSaveErrors(previous => ({ ...previous, [batchNo]: message }));
      toast.error(message);
    } finally {
      setSaving(previous => ({ ...previous, [batchNo]: false }));
    }
  }

  function applyMapping(change) {
    if (busy) return;
    try {
      const next = change(reports, data.unassignedReadings ?? []);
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
    const count = report.timePoints.reduce((total, point) => total + point.readings.length, 0);
    const message = "Delete " + (report.savedId ? "the saved MongoDB report" : "the draft report") +
      " for batch " + report.batchNo + "? "  
      // " readings will remain in the common editor as unassigned. The original extraction is retained.";
    if (!window.confirm(message)) return;
    setDeleting(report.batchNo);
    try {
      if (report.savedId) await api.delete("/reports/" + encodeURIComponent(report.savedId), {
        params: { sourceVariablesId: id },
      });
      setData(previous => previous.key === requestKey ? {
        ...previous,
        ...removeBatchReport(previous.reports, previous.unassignedReadings ?? [], report.batchNo),
      } : previous);
      setSaveErrors(previous => ({ ...previous, [report.batchNo]: "" }));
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
          <p>One sheet per batch. Extracted values are required; other fields are optional.</p>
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
          ? "No batch reports remain. Reload the page to restore drafts from the original extraction."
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
        const setField = (key, value) => update(index, next => { next[key] = value; return next; });
        const standardChange = (rowIndex, key, value) => update(index, next => {
          next.standard.readings[rowIndex][key] = value; return next;
        });
        return <form className="calculation-report" key={requestKey + ":" + report.batchNo}
          aria-label={"Calculation report for " + report.batchNo}
          onSubmit={event => handleSubmit(event, index)}>
          <div className="report-batch-heading">
            <h2>Sample {report.sampleNumber} · Batch {report.batchNo}</h2>
            {report.savedId && <span role="status">Saved · {report.savedId}</span>}
            <button className="btn report-delete-button" type="button"
              aria-label={"Delete report for " + report.batchNo}
              disabled={busy} onClick={() => handleDelete(report)}>
              {deleting === report.batchNo ? "Deleting..." : "Delete report"}
            </button>
          </div>
          {report.warnings?.length > 0 && <div className="sheet-notice" role="status">
            <strong>Warnings — saving is allowed</strong>
            <ul>{report.warnings.map((warning, warningIndex) => <li key={warningIndex}>{warning}</li>)}</ul>
          </div>}
          {problems.length > 0 && <div className="sheet-notice" role="status">
            <strong>Review before saving</strong>
            <ul>{problems.map((problem, issueIndex) => <li key={issueIndex}>{problem}</li>)}</ul>
          </div>}
          <fieldset className="sheet-fields" disabled={Boolean(saving[report.batchNo] || report.savedId || deleting)}>
            <div className="report-paper">
              <div className="sheet-header">
                <div>
                  <Field label="Organisation name" value={report.organisationName}
                    placeholder="CONCRESCO PHARMA TECH PVT LTD" onChange={value => setField("organisationName", value)} />
                  <Field label="Organisation location" value={report.organisationLocation}
                    placeholder="HYDERABAD" onChange={value => setField("organisationLocation", value)} />
                </div>
                <h3>DISSOLUTION PROFILE<br />CALCULATION SHEET</h3>
                <img src="/logo.png" alt="Organisation logo" />
              </div>

              <div className="sheet-table-scroll"><table className="sheet-table sheet-metadata"><tbody>
                <tr><th>Product</th><td><Field label="Product" value={report.product} onChange={value => setField("product", value)} /></td>
                  <th>Expt.No. / AR No.</th><td><Field label="Experiment number" value={report.experimentNo} onChange={value => setField("experimentNo", value)} /></td></tr>
                <tr><th>Batch No.</th><td><Field label="Batch number" value={report.batchNo} required readOnly onChange={() => {}} /></td>
                  <th>Date of analysis</th><td><Field label="Analysis date" type="date" value={report.analysisDate} onChange={value => setField("analysisDate", value)} /></td></tr>
                {/* <tr>
                  <th>Condition</th>
                  <td>
                    <Field label="Condition" value={report.condition} readOnly onChange={() => {}} /></td>
                  {/* <th>Sample number</th><td>{report.sampleNumber}</td> */}
                  {/* </tr> */} 
                <tr><th>WRS No.</th><td><Field label="WRS number" value={report.wrsNo} onChange={value => setField("wrsNo", value)} /></td>
                  <th>Use before</th><td><Field label="Use before" type="date" value={report.useBefore} onChange={value => setField("useBefore", value)} /></td></tr>
              </tbody></table></div>

              <div className="sheet-table-scroll"><table className="sheet-table">
                <caption>Weights and dilution details</caption>
                <tbody>{[
                  [["P", "P"], ["Ws", "Ws mg"], ["V2", "V₂ mL"], ["Tv", "Tv mL"], ["V5", "V₅ mL"]],
                  [["averageArea", "S.A."], ["V1", "V₁ mL"], ["V3", "V₃ mL"], ["L", "L mg"], ["V4", "V₄ mL"]],
                ].map((fields, rowIndex) => <tr key={rowIndex}>{fields.map(([key, label]) =>
                  <td key={key}><label>{label}<Field label={label} decimal
                    value={key === "averageArea" ? report.standard.averageArea : report.weightsAndDilutions[key]}
                    onChange={value => update(index, next => {
                      if (key === "averageArea") next.standard.averageArea = value;
                      else next.weightsAndDilutions[key] = value;
                      return next;
                    })} /></label></td>
                )}</tr>)}</tbody>
              </table></div>

              <div className="sheet-table-scroll"><table className="sheet-table">
                <caption>Standard Area — Standard Solution-1</caption>
                <thead><tr>{report.standard.readings.map((row, rowIndex) =>
                  <th key={rowIndex}> <Field label={"Standard injection " + (rowIndex + 1)}
                    type="number" min="1" step="1" required value={row.inj}
                    onChange={value => standardChange(rowIndex, "inj", value)} /></th>
                )}<th>Average</th><th>%RSD</th></tr></thead>
                <tbody><tr>{report.standard.readings.map((row, rowIndex) =>
                  <td className="sheet-extracted" key={rowIndex}>
                    <Field label={"Standard AREA, injection " + row.inj}
                      value={row.area} required decimal onChange={value => standardChange(rowIndex, "area", value)} />
                    {/* <small>{row.variable}</small> */}
                  </td>
                )}<td><Field label="Standard average AREA" value={report.standard.averageArea} decimal
                  onChange={value => update(index, next => { next.standard.averageArea = value; return next; })} /></td>
                  <td><Field label="Standard RSD percent" value={report.standard.rsdPercent} decimal
                    onChange={value => update(index, next => { next.standard.rsdPercent = value; return next; })} /></td>
                </tr></tbody>
              </table></div>
              {/* <button className="sheet-small-button" type="button" onClick={() => update(index, next => {
                let inj = 1;
                while (next.standard.readings.some(row => Number(row.inj) === inj)) inj++;
                next.standard.readings.push({
                  variable: "Standard Solution-1", inj, area: "",
                });
                return next;
              })}>Add standard reading</button> */}

              <h4 className="sheet-section-title">Observations</h4>
              <div className="sheet-observations">
                <UnitTable report={report} title="TEST AREA (An)" section="testAreas"
                  change={(point, reading, value) => updatePoint(index, point, "readings", reading, value)} />
                <div className="sheet-table-scroll"><table className="sheet-table">
                  <caption>B.Standard Area</caption>
                  <thead><tr><th>AREA</th></tr></thead>
                  <tbody>{report.bracketingStandards.map((row, rowIndex) => <tr key={rowIndex}>
                    {/* <th scope="row">{row.variable}</th> */}
                    <td className="sheet-extracted"><Field
                      label={row.variable + ", injection " + row.inj + ", AREA"} decimal required
                      value={row.area} onChange={value => update(index, next => {
                        next.bracketingStandards[rowIndex].area = value; return next;
                      })} /></td>
                  </tr>)}</tbody>
                </table></div>
              </div>


              <div className="sheet-formula">
                <span>% drug dissolved (Dn) =</span>
                <span className="sheet-fraction"><span>An × Ws × V₂ × Tv × V₅ × P × 100</span>
                  <span>As × V₁ × V₃ × L × V₄ × 100</span></span>
              </div>
              <p className="sheet-calculation-note">Calculation fields below are optional and can be filled in when available.</p>
              <div className="sheet-observations">
                <UnitTable report={report} title="% DRUG DISSOLVED (Dn)" section="drugDissolvedPercent"
                  change={(point, key, value) => updatePoint(index, point, "drugDissolvedPercent", key, value)} />
                <div className="sheet-table-scroll"><table className="sheet-table">
                  {/* <caption>% RSD BKT STD</caption> */}
                  <thead><tr>
                    {/* <th>B.Standard</th> */}
                  <th>% RSD BKT STD</th></tr>
                  </thead>
                  <tbody>{report.bracketingStandards.map((row, rowIndex) =>
                    <tr key={rowIndex}>
                      {/* <th scope="row">{row.variable} / Inj {row.inj}</th> */}
                    <td><Field
                      label={row.variable + ", injection " + row.inj + ", RSD percent"} decimal value={row.rsdPercent}
                      onChange={value => update(index, next => {
                        next.bracketingStandards[rowIndex].rsdPercent = value; return next;
                      })} /></td></tr>
                  )}</tbody>
                </table></div>
              </div>
              <UnitTable report={report} title="CORRECTION FACTORS" section="correctionFactors"
                change={(point, key, value) => updatePoint(index, point, "correctionFactors", key, value)} />
              <UnitTable report={report} title="CORRECTED RESULTS" corrected section="correctedResults"
                change={(point, key, value) => updatePoint(index, point, "correctedResults", key, value)} />

              <div className="sheet-signatures">
                {[
                  ["analysedBy", "Analysed by", "text"], ["checkedBy", "Checked by", "text"],
                  ["analysedDate", "Analysed date", "date"], ["checkedDate", "Checked date", "date"]
                  // [, "Sheet No.", "text"], ["sopNo", "SOP No.", "text"],
                ].map(([key, label, type]) => <label key={key}>{label}
                  <Field label={label} type={type} value={report[key]} onChange={value => setField(key, value)} />
                </label>)}
                <label>Sheet No.<Field label="Sheet No." type="text" value="VESMDR002-00" onChange={value => setField("sheetNo", value)} /></label>
                <label>SOP No.<Field label="SOP No." type="text" value="ARD073-00" onChange={value => setField("sopNo", value)} /></label>
              </div>
            </div>
          </fieldset>
          {saveErrors[report.batchNo] && <p className="sheet-notice" role="alert">{saveErrors[report.batchNo]}</p>}
          <div className="report-submit">
            <button className="btn btn-primary" type="submit"
              disabled={Boolean(saving[report.batchNo] || report.savedId || deleting)}>
              {saving[report.batchNo] ? "Saving…" : report.savedId ? "Report saved" : "Save report for " + report.batchNo}
            </button>
          </div>
        </form>;
      })}
      {mappingRows.length > 0 && <section className="common-mapping-editor" aria-label="Common variable mapping">
        <h2>Review and map variables for all batches</h2>
        {/* <p>Select the correct batch for each reading. Its original variable name is kept for reference.
          Moving or editing a reading clears calculated results for the affected sheets.</p> */}
        <form className="batch-merge-form" onSubmit={handleMoveAll}>
          <label>Move all readings from
            <select name="sourceBatch" aria-label="Source batch for bulk mapping" required disabled={busy}>
              <option value="">Select source batch</option>
              {reports.map(report => <option key={report.batchNo} value={report.batchNo} disabled={Boolean(report.savedId)}>
                {report.batchNo}
              </option>)}
            </select>
          </label>
          <label>To batch
            <select name="targetBatch" aria-label="Target batch for bulk mapping" required disabled={busy}>
              <option value="">Select target batch</option>
              {reports.map(report => <option key={report.batchNo} value={report.batchNo} disabled={Boolean(report.savedId)}>
                {report.batchNo}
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
              value={row.batchNo} disabled={busy || row.saved}
              onChange={event => {
                const target = event.target.value;
                applyMapping((current, unassigned) => moveMappedReading(current, unassigned, row.id, target));
              }}>
              <option value="">Unassigned</option>
              {reports.map(report => <option key={report.batchNo} value={report.batchNo} disabled={Boolean(report.savedId)}>
                {report.batchNo}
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
