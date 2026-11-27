import { useState } from "react";
import DateInput from "./DateInput.jsx";
import AssaySheet from "./AssaySheet.jsx";
import {
  UNITS, WEIGHT_ROWS, SIGNATURE_FIELDS, RESULT_KEYS, RESULT_LABELS,
  valueText, dateText, timeText, weightValue, formatCorrectedValue,
  BKT_RSD_NUMERATOR, BKT_RSD_DENOMINATOR,
  STANDARD2_WEIGHT_ROWS,
} from "../../../shared/reportLayout.js";

export default function ReportSheet({ report, editable = false, onChange = () => {}, collapsible = false, standardsLocked=false }) {
  const [expanded, setExpanded] = useState(false);
  if(report.reportType==="assay")return <AssaySheet report={report} editable={editable} onChange={onChange} standardsLocked={standardsLocked}/>;
  function field(label, value, path, options = {}) {
    const text = options.whole ? formatCorrectedValue(value) : options.type === "date" ? dateText(value) : valueText(value);
    if (!editable) return <span className="sheet-value">{text}</span>;
    if (options.type === "date") return <DateInput aria-label={label} value={value}
      required={Boolean(options.required)} 
      type={options.type ?? "date"}
      onChange={event=>onChange(path,dateText(event.target.value))} />;
    return <input aria-label={label} type={options.type ?? "text"}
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
      {(editable || report.condition || report.pack) && <tr>
        <th>Condition</th><td>{field("Condition",report.condition,["condition"])}</td>
        <th>Pack</th><td>{field("Pack",report.pack,["pack"])}</td>
      </tr>}
      <tr><th>WRS No.</th><td>{field("WRS number",report.wrsNo,["wrsNo"])}</td>
        <th>Use before</th><td>{field("Use before",report.useBefore,["useBefore"],{type:"date"})}</td></tr>
    </tbody></table></div>
    <div className="sheet-table-scroll"><table className="sheet-table">
      <caption>STANDARD 1 - Weights and dilution details</caption>
      <tbody>{WEIGHT_ROWS.map((row,index) => <tr key={index}>{row.map(([key,label]) =>
        <td key={key}><label>{label}{field(label,weightValue(report,key),
          key==="averageArea"?["standard","averageArea"]:["weightsAndDilutions",key],
          {decimal:true,required:true,readOnly:key==="averageArea" && report.standard.readings.length===5}
        )}</label></td>
      )}</tr>)}</tbody>
    </table></div>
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
      <div className="sheet-table-scroll"><table className="sheet-table">
        <caption>STANDARD 2 - Weights and dilution details</caption>
        <tbody>{STANDARD2_WEIGHT_ROWS.map((row,index)=><tr key={index}>{row.map(([key,label])=><td key={key}>
          <label>{label}{field("Standard 2 " + label,
            key==="averageArea"?report.standard2?.averageArea:report.standard2?.weightsAndDilutions?.[key],
            key==="averageArea"?["standard2","averageArea"]:["standard2","weightsAndDilutions",key],
            {decimal:true,required:Boolean(report.standard2),readOnly:key==="averageArea"})}</label>
        </td>)}</tr>)}</tbody>
      </table></div>
      <div className="sheet-table-scroll"><table className="sheet-table">
        <caption>STANDARD 2 AREA - Standard Solution-2</caption>
        <thead><tr>{(report.standard2?.readings ?? [{inj:1},{inj:2}]).map((reading,index)=><th key={index}>
          {field("Standard 2 injection " + (index+1),reading.inj,["standard2","readings",index,"inj"],
            {type:"number",required:Boolean(report.standard2)})}
        </th>)}<th>Average</th><th>SIMILARITY FACTOR</th></tr></thead>
        <tbody><tr>{(report.standard2?.readings ?? [{inj:1},{inj:2}]).map((reading,index)=><td key={index} className="sheet-extracted">
          {field("Standard 2 AREA, injection " + reading.inj,reading.area,["standard2","readings",index,"area"],
            {decimal:true,required:Boolean(report.standard2)})}
        </td>)}<td>{field("Standard 2 average AREA",report.standard2?.averageArea,["standard2","averageArea"],{readOnly:true})}</td>
          <td>{field("Similarity factor",report.similarityFactor,["similarityFactor"],{readOnly:true})}</td>
        </tr></tbody>
      </table></div>
      {/* <div className="sheet-formula" aria-label="Similarity factor formula">
        <span>Similarity factor =</span><span className="sheet-fraction">
          <span>Average AREA of STD-2</span><span>Average AREA of STD-1</span>
        </span><span>&times;</span><span className="sheet-fraction">
          <span>STD-1 weight in mg</span><span>STD-2 weight in mg</span>
        </span>
      </div> */}
    {collapsible && <button type="button" className="btn btn-secondary report-display-toggle"
      aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>
      {expanded ? "Hide observations and calculations" : "Show observations and calculations"}
    </button>}
    {expandedContent && <>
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
        <span>% RSD BKT STD </span>
        <span className="sheet-fraction">
          <span>{BKT_RSD_NUMERATOR} &times; 100</span>
          <span>{BKT_RSD_DENOMINATOR}</span>
        </span>
      </div>
      {/* {editable && <p className="sheet-calculation-note">
        {dnInputsReady(report)
          ? "Dn updates automatically for each measured unit (one decimal place)."
          : "Fill P, Ws, V1–V5, Tv, L and the average standard AREA to calculate Dn. These values and both sign-off names are required to save."}
      </p>} */}
      <div className="sheet-observations">
        {units("% DRUG DISSOLVED (Dn)","drugDissolvedPercent",false,true)}
        <div className="sheet-table-scroll">

          {/* <span></span> */}


          <table className="sheet-table">
                <caption>% RSD BKT STD</caption>
          <tbody>{report.bracketingStandards.map((reading,index) => <tr key={index}><td>
            {field(reading.variable + ", injection " + reading.inj + ", RSD percent",reading.rsdPercent,
              ["bracketingStandards",index,"rsdPercent"],{whole:true,readOnly:true})}
          </td></tr>)}</tbody>
        </table></div>
      </div>
      {/* <div className="sheet-formula" aria-label="Bracket standard RSD formula">
        <span>% RSD BKT STD </span>
        <span className="sheet-fraction">
          <span>{BKT_RSD_NUMERATOR} &times; 100</span>
          <span>{BKT_RSD_DENOMINATOR}</span>
        </span>
      </div> */}
      {/* <p className="sheet-calculation-note">{BKT_RSD_NOTE} Round to a whole number: below .5 down, .5 and above up.</p> */}
      {/* {editable && <p className="sheet-calculation-note">
        Correction factor = Dn × 10 / Tv. Corrected result = current Dn plus all earlier factors for that unit,
        rounded to a whole number (.5 rounds up). Corrections use unrounded Dn and include each earlier withdrawal once.
        Statistics use all six rounded corrected units; unused units count as zero.
      </p>} */}
      {units("CORRECTION FACTORS","correctionFactors",false,true)}
      {units("CORRECTED RESULTS","correctedResults",true,true)}
      <div className="sheet-signatures">{SIGNATURE_FIELDS.map(([key,label,type]) =>
        <label key={key}>{label}{field(label,report[key],[key],{type,required:key==="analysedBy" || key==="checkedBy"})}</label>
      )}</div>
    </>}
  </div>;
}
