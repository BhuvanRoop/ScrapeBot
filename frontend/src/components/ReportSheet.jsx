import { useState } from "react";
import {
  UNITS, WEIGHT_ROWS, SIGNATURE_FIELDS, RESULT_KEYS, RESULT_LABELS,
  valueText, dateText, timeText, weightValue, formatCorrectedValue,
} from "../../../shared/reportLayout.js";
import {dnInputsReady} from "../../../shared/dissolution.js";

export default function ReportSheet({ report, editable = false, onChange = () => {}, collapsible = false }) {
  const [expanded, setExpanded] = useState(false);
  function field(label, value, path, options = {}) {
    const text = options.whole ? formatCorrectedValue(value) : options.type === "date" ? dateText(value) : valueText(value);
    if (!editable) return <span className="sheet-value">{text}</span>;
    return <input aria-label={label} type={options.type === "date" ? "text" : options.type ?? "text"}
      placeholder={options.type === "date" ? "DD-MM-YYYY" : undefined}
      pattern={options.type === "date" ? "[0-9]{2}-[0-9]{2}-[0-9]{4}" : undefined}
      maxLength={options.type === "date" ? 10 : undefined}
      title={options.type === "date" ? "Enter a valid date in DD-MM-YYYY format" : undefined}
      value={text} inputMode={options.decimal ? "decimal" : undefined}
      required={Boolean(options.required)} readOnly={Boolean(options.readOnly)}
      min={options.type === "number" ? 1 : undefined} step={options.type === "number" ? 1 : undefined}
      onChange={event => onChange(path, event.target.value)} />;
  }
  function units(title, section, corrected = false, computed = false) {
    return <div className="sheet-table-scroll"><table className="sheet-table">
      <caption>{title}</caption>
      <thead><tr><th scope="col">TIME</th>
        {UNITS.map(unit => <th key={unit} scope="col">UNIT-{unit}</th>)}
        {corrected && RESULT_LABELS.map(label => <th key={label} scope="col">{label}</th>)}
      </tr></thead>
      <tbody>{report.timePoints.map((point, pointIndex) =>
        <tr key={(point.timeUnit ?? "hours") + ":" + (point.timeValue ?? point.timeHours)}>
          <th scope="row">{timeText(point)}</th>
          {UNITS.map(unit => {
            const label = title + ", " + timeText(point) + ", unit " + unit;
            if (section === "testAreas") {
              const matches = (point.readings ?? []).map((reading, index) => ({reading,index}))
                .filter(({reading}) => Number(reading.unit) === unit);
              return <td key={unit} className="sheet-extracted">
                {editable ? matches.length === 1
                  ? field(label, matches[0].reading.area,
                    ["timePoints",pointIndex,"readings",matches[0].index,"area"],{required:true,decimal:true})
                  : <span className={matches.length > 1 ? "sheet-conflict" : "sheet-value"}>
                    {matches.length > 1 ? "Review duplicates" : "—"}
                  </span>
                  : field(label,point.testAreas?.["unit"+unit],[])}
              </td>;
            }
            return <td key={unit}>{field(label,
              corrected ? point.correctedResults?.units?.["unit"+unit] : point[section]?.["unit"+unit],
              corrected ? ["timePoints",pointIndex,"correctedResults","units","unit"+unit]
                : ["timePoints",pointIndex,section,"unit"+unit],
              {decimal:true,readOnly:computed,whole:corrected})}</td>;
          })}
          {corrected && RESULT_KEYS.map(key => <td key={key}>{field(
            title + ", " + timeText(point) + ", " + key,point.correctedResults?.[key],
            ["timePoints",pointIndex,"correctedResults",key],{decimal:true,readOnly:computed,whole:key!=="rsdPercent"}
          )}</td>)}
        </tr>
      )}</tbody>
    </table></div>;
  }
  const expandedContent = !collapsible || expanded;
  return <div className="report-paper">
    <div className="sheet-header">
      <div>
        {field("Organisation name",report.organisationName,["organisationName"])}
        {field("Organisation location",report.organisationLocation,["organisationLocation"])}
      </div>
      <h3>DISSOLUTION PROFILE<br />CALCULATION SHEET</h3>
      <img src="/logo.png" alt="Organisation logo" />
    </div>
    <div className="sheet-table-scroll"><table className="sheet-table sheet-metadata"><tbody>
      <tr><th>Product</th><td>{field("Product",report.product,["product"])}</td>
        <th>Expt.No. / AR No.</th><td>{field("Experiment number",report.experimentNo,["experimentNo"])}</td></tr>
      <tr><th>Batch No.</th><td>{field("Batch number",report.batchNo,["batchNo"],{required:true})}</td>
        <th>Date of analysis</th><td>{field("Analysis date",report.analysisDate,["analysisDate"],{type:"date"})}</td></tr>
      {(report.condition || report.pack) && <tr><th>Condition / Pack</th><td colSpan="3">
        <span className="sheet-value">{[report.condition,report.pack].filter(Boolean).join(" · ")}</span>
      </td></tr>}
      <tr><th>WRS No.</th><td>{field("WRS number",report.wrsNo,["wrsNo"])}</td>
        <th>Use before</th><td>{field("Use before",report.useBefore,["useBefore"],{type:"date"})}</td></tr>
    </tbody></table></div>
    <div className="sheet-table-scroll"><table className="sheet-table">
      <caption>Weights and dilution details</caption>
      <tbody>{WEIGHT_ROWS.map((row,index) => <tr key={index}>{row.map(([key,label]) =>
        <td key={key}><label>{label}{field(label,weightValue(report,key),
          key==="averageArea"?["standard","averageArea"]:["weightsAndDilutions",key],
          {decimal:true,required:true,readOnly:key==="averageArea" && report.standard.readings.length===5}
        )}</label></td>
      )}</tr>)}</tbody>
    </table></div>
    {collapsible && <button type="button" className="btn btn-secondary report-display-toggle"
      aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>
      {expanded ? "Hide observations and calculations" : "Show observations and calculations"}
    </button>}
    {expandedContent && <>
      <div className="sheet-table-scroll"><table className="sheet-table">
        <caption>Standard Area — Standard Solution-1</caption>
        <thead><tr>{report.standard.readings.map((reading,index) => <th key={index}>
          {field("Standard injection " + (index+1),reading.inj,["standard","readings",index,"inj"],
            {type:"number",required:true})}
        </th>)}<th>Average</th><th>%RSD</th></tr></thead>
        <tbody><tr>{report.standard.readings.map((reading,index) => <td key={index} className="sheet-extracted">
          {field("Standard AREA, injection " + reading.inj,reading.area,["standard","readings",index,"area"],
            {required:true,decimal:true})}
        </td>)}<td>{field("Standard average AREA",report.standard.averageArea,["standard","averageArea"],
          {decimal:true,required:true,readOnly:report.standard.readings.length===5})}</td>
          <td>{field("Standard RSD percent",report.standard.rsdPercent,["standard","rsdPercent"],{decimal:true,readOnly:true})}</td>
        </tr></tbody>
      </table></div>
      <h4 className="sheet-section-title">Observations</h4>
      <div className="sheet-observations">
        {units("TEST AREA (An)","testAreas")}
        <div className="sheet-table-scroll"><table className="sheet-table">
          <caption>B.Standard Area</caption><thead><tr><th>AREA</th></tr></thead>
          <tbody>{report.bracketingStandards.map((reading,index) => <tr key={index}><td className="sheet-extracted">
            {field(reading.variable + ", injection " + reading.inj + ", AREA",reading.area,
              ["bracketingStandards",index,"area"],{required:true,decimal:true})}
          </td></tr>)}</tbody>
        </table></div>
      </div>
      <div className="sheet-formula">
        <span>% drug dissolved (Dn) =</span><span className="sheet-fraction">
          <span>An × Ws × V2 × Tv × V5 × P × 100</span><span>As × V1 × V3 × L × V4 × 100</span>
        </span>
      </div>
      {editable && <p className="sheet-calculation-note">
        {dnInputsReady(report)
          ? "Dn updates automatically for each measured unit (one decimal place)."
          : "Fill P, Ws, V1–V5, Tv, L and the average standard AREA to calculate Dn. These values and both sign-off names are required to save."}
      </p>}
      <div className="sheet-observations">
        {units("% DRUG DISSOLVED (Dn)","drugDissolvedPercent",false,true)}
        <div className="sheet-table-scroll"><table className="sheet-table">
          <thead><tr><th>% RSD BKT STD</th></tr></thead>
          <tbody>{report.bracketingStandards.map((reading,index) => <tr key={index}><td>
            {field(reading.variable + ", injection " + reading.inj + ", RSD percent",reading.rsdPercent,
              ["bracketingStandards",index,"rsdPercent"],{decimal:true,readOnly:true})}
          </td></tr>)}</tbody>
        </table></div>
      </div>
      {editable && <p className="sheet-calculation-note">
        Correction factor = Dn × 10 / Tv. Corrected result = current Dn plus all earlier factors for that unit,
        displayed as a whole number (.5 rounds up). Statistics use unrounded values across all six units;
        unused units count as zero. The 24-hour result repeats the 4-hour factor, matching the supplied Excel sheet.
      </p>}
      {units("CORRECTION FACTORS","correctionFactors",false,true)}
      {units("CORRECTED RESULTS","correctedResults",true,true)}
      <div className="sheet-signatures">{SIGNATURE_FIELDS.map(([key,label,type]) =>
        <label key={key}>{label}{field(label,report[key],[key],{type,required:key==="analysedBy" || key==="checkedBy"})}</label>
      )}</div>
    </>}
  </div>;
}
