import assert from "node:assert/strict";
import {before,after,test} from "node:test";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import React from "react";
import {renderToStaticMarkup} from "react-dom/server";
import {createServer} from "vite";
import react from "@vitejs/plugin-react";

let server,ReportSheet,DateInput;
before(async()=>{
  server=await createServer({root:fileURLToPath(new URL("../",import.meta.url)),
    configFile:false,cacheDir:join(tmpdir(),"codex-report-ui-tests"),plugins:[react()],
    server:{middlewareMode:true,watch:null},optimizeDeps:{noDiscovery:true,include:[]},appType:"custom"});
  ({default:ReportSheet}=await server.ssrLoadModule("/src/components/ReportSheet.jsx"));
  ({default:DateInput}=await server.ssrLoadModule("/src/components/DateInput.jsx"));
});
after(async()=>{await server?.close();});
const render=(component,props)=>renderToStaticMarkup(React.createElement(component,props));
const inputs=html=>html.match(/<input\b[^>]*>/g) ?? [];
function report(){return {batchNo:"031-A-001",condition:"Initial",pack:"Reviewed HDPE pack",
  analysisDate:"2026-11-03T00:00:00.000Z",useBefore:"04-12-2027",
  analysedDate:"2026-11-05",checkedDate:"06-11-2026",
  standard:{readings:[]},bracketingStandards:[],timePoints:[]};}

test("all four editable report dates are text controls displaying DD-MM-YYYY",()=>{
  const html=render(ReportSheet,{report:report(),editable:true});
  for(const [label,value] of [["Analysis date","03-11-2026"],["Use before","04-12-2027"],
    ["Analysed date","05-11-2026"],["Checked date","06-11-2026"]]){
    const input=inputs(html).find(input=>input.includes(`aria-label="${label}"`));
    assert.ok(input,label);
    assert.ok(input.includes('type="text"'),input);
    assert.ok(input.includes(`value="${value}"`),input);
    assert.ok(input.includes('placeholder="DD-MM-YYYY"'),input);
  }
  assert.ok(!html.includes('type="date"'));
});

test("date control cannot revert to native date mode and preserves partial edits and optional blanks",()=>{
  for(const [value,expected] of [["2026-11-03","03-11-2026"],["03-11-","03-11-"],["",""]]){
    const html=render(DateInput,{type:"date",value,onChange:()=>{}});
    assert.ok(html.includes('type="text"'));
    assert.ok(html.includes(`value="${expected}"`));
    assert.ok(!html.includes('type="date"'));
  }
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
  for(const value of ["03-11-2026","04-12-2027","05-11-2026","06-11-2026"]) assert.ok(html.includes(value));
  assert.ok(!html.includes("2026-11-03"));
});
