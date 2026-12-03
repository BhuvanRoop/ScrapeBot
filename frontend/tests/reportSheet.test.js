import assert from "node:assert/strict";
import {before,after,test} from "node:test";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import React from "react";
import {renderToStaticMarkup} from "react-dom/server";
import {createServer} from "vite";
import react from "@vitejs/plugin-react";
import {dateText} from "../../shared/dates.js";

let server,ReportSheet,DateInput,SavedReportEditor,ReportEditHistory;
before(async()=>{
  server=await createServer({root:fileURLToPath(new URL("../",import.meta.url)),
    configFile:false,cacheDir:join(tmpdir(),"codex-report-ui-tests"),plugins:[react()],
    server:{middlewareMode:true,watch:null},optimizeDeps:{noDiscovery:true,include:[]},appType:"custom"});
  ({default:ReportSheet}=await server.ssrLoadModule("/src/components/ReportSheet.jsx"));
  ({default:DateInput}=await server.ssrLoadModule("/src/components/DateInput.jsx"));
  ({default:SavedReportEditor}=await server.ssrLoadModule("/src/components/SavedReportEditor.jsx"));
  ({default:ReportEditHistory}=await server.ssrLoadModule("/src/components/ReportEditHistory.jsx"));
});
after(async()=>{await server?.close();});
const render=(component,props)=>renderToStaticMarkup(React.createElement(component,props));
const inputs=html=>html.match(/<input\b[^>]*>/g) ?? [];
function report(){return {batchNo:"031-A-001",condition:"Initial",pack:"Reviewed HDPE pack",
  analysisDate:"2026-11-03T00:00:00.000Z",useBefore:"04/12/2027",
  analysedDate:"2026-11-05",checkedDate:"06/11/2026",
  standard:{readings:[]},bracketingStandards:[],timePoints:[]};}

test("all four editable report dates are text controls displaying DD/MM/YYYY",()=>{
  const html=render(ReportSheet,{report:report(),editable:true});
  for(const [label,value] of [["Analysis date","03/11/2026"],["Use before","04/12/2027"],
    ["Analysed date","05/11/2026"],["Checked date","06/11/2026"]]){
    const input=inputs(html).find(input=>input.includes(`aria-label="${label}"`));
    assert.ok(input,label);
    assert.ok(input.includes('type="text"'),input);
    assert.ok(input.includes(`value="${value}"`),input);
    assert.ok(input.includes('placeholder="DD/MM/YYYY"'),input);
  }
  const calendar=inputs(html).find(input=>input.includes('aria-label="Analysis date calendar"'));
  assert.ok(calendar.includes('type="date"'));
  assert.ok(calendar.includes('value="2026-11-03"'));
});

test("visible dates preserve partial edits while the calendar always receives a valid ISO value",()=>{
  for(const [value,expected] of [["2026-11-03","03/11/2026"],["03-11-","03-11-"],["",""]]){
    const html=render(DateInput,{type:"date",value,onChange:()=>{}});
    assert.ok(html.includes('type="text"'));
    assert.ok(html.includes(`value="${expected}"`));
    const calendar=inputs(html).find(input=>input.includes('type="date"'));
    assert.ok(calendar.includes(`value="${value === "2026-11-03" ? value : ""}"`));
  }
});

test("calendar selection stays visible after the controlled input rerenders and can be cleared",()=>{
  let selected="";
  const onChange=event=>{selected=dateText(event.target.value);};
  const control=DateInput({value:selected,onChange,"aria-label":"Analysis date"});
  const calendar=control.props.children[1].props.children[1];
  calendar.props.onChange({target:{value:"2026-11-25"}});
  assert.equal(selected,"25/11/2026");
  const rendered=render(DateInput,{value:selected,onChange,"aria-label":"Analysis date"});
  const fields=inputs(rendered);
  assert.ok(fields.find(input=>input.includes('type="text"')).includes('value="25/11/2026"'));
  assert.ok(fields.find(input=>input.includes('type="date"')).includes('value="2026-11-25"'));
  calendar.props.onChange({target:{value:""}});
  assert.equal(selected,"");
});

test("Pack is editable and saved report presentation shows the reviewed value including a cleared value",()=>{
  const html=render(ReportSheet,{report:report(),editable:true});
  const pack=inputs(html).find(input=>input.includes('aria-label="Pack"'));
  assert.ok(pack.includes('value="Reviewed HDPE pack"'));
  assert.ok(!pack.includes("readOnly"));
  const saved=render(ReportSheet,{report:report()});
  assert.ok(saved.includes("Reviewed HDPE pack"));
  const cleared=render(ReportSheet,{report:{...report(),pack:""}});
  assert.ok(!cleared.includes("Reviewed HDPE pack"));
});

test("saved report date presentation uses the same day-first format as the editable sheet",()=>{
  const html=render(ReportSheet,{report:report()});
  for(const value of ["03/11/2026","04/12/2027","05/11/2026","06/11/2026"]) assert.ok(html.includes(value));
  assert.ok(!html.includes("2026-11-03"));
});
test("the saved-report editor shows exactly one report form with compulsory remarks",()=>{
  const source={...report(),weightsAndDilutions:{},standard:{readings:[]},bracketingStandards:[],timePoints:[]};
  const html=render(SavedReportEditor,{report:source,onSave:async()=>{},onCancel:()=>{}});
  assert.equal((html.match(/<form\b/g)??[]).length,1);
  assert.ok(/<textarea[^>]*aria-label="Edit remarks"[^>]*required/.test(html));
  assert.ok(html.includes("Save changes"));assert.ok(html.includes("Cancel"));
  assert.ok(html.includes('value="03/11/2026"'));
});
test("edit history renders user, slash-formatted date, local time and escaped remarks outside ReportSheet",()=>{
  const history=[{userCode:"USER-7",userName:"Reviewer",editedAt:"2026-12-04T12:00:00Z",remarks:"Area correction <script>"}];
  const html=render(ReportEditHistory,{history});
  assert.ok(html.includes("Reviewer (USER-7)"));assert.ok(/\d{2}\/\d{2}\/\d{4}/.test(html));
  assert.ok(/\d{2}:\d{2}:\d{2}/.test(html));assert.ok(html.includes("Area correction &lt;script&gt;"));
  assert.ok(!render(ReportSheet,{report:{...report(),editHistory:history}}).includes("Area correction"));
  assert.ok(render(ReportEditHistory,{}).includes("No edits recorded."));
});
