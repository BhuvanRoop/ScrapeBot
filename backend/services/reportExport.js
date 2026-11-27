import { readFile } from "node:fs/promises";
import { jsPDF } from "jspdf";
import { autoTable } from "jspdf-autotable";
import ExcelJS from "exceljs";
import {writeAssayExcel} from "./assayExcel.js";
import {assayTables,ASSAY_NOTES} from "../../shared/assayLayout.js";
import {
  dateText, SIGNATURE_FIELDS, unitTable, valueText, WEIGHT_ROWS, weightValue,
  formatCorrectedValue, BKT_RSD_FORMULA, BKT_RSD_NOTE,
  STANDARD2_WEIGHT_ROWS, SIMILARITY_FORMULA,
} from "../../shared/reportLayout.js";

const logoFile = new URL("../assets/logo.png", import.meta.url);
async function logo() {
  try { return await readFile(logoFile); } catch { return null; }
}
function metadata(report) {
  return [
    ["Product", valueText(report.product), "Expt.No. / AR No.", valueText(report.experimentNo)],
    ["Batch No.", valueText(report.batchNo), "Date of analysis", dateText(report.analysisDate)],
    [report.pack ? "Condition / Pack" : "Condition", [report.condition,report.pack].filter(Boolean).join(" | "), "", ""],
    ["WRS No.", valueText(report.wrsNo), "Use before", dateText(report.useBefore)],
  ];
}
function standardTable(report) {
  const readings = report.standard?.readings ?? [];
  return {
    title: "Standard Area - Standard Solution-1",
    head: [...readings.map(row => "Inj " + row.inj), "Average", "%RSD"],
    body: [[...readings.map(row => valueText(row.area)), valueText(report.standard?.averageArea), valueText(report.standard?.rsdPercent)]],
  };
}
function bracketTable(report, rsd = false) {
  return {
    title: rsd ? "% RSD BKT STD" : "B.Standard Area",
    head: [rsd ? "% RSD BKT STD" : "AREA"],
    body: (report.bracketingStandards ?? []).map(row => [rsd ? formatCorrectedValue(row.rsdPercent) : valueText(row.area)]),
  };
}
function standard2Value(report,key) {
  return key==="averageArea"?report.standard2?.averageArea:report.standard2?.weightsAndDilutions?.[key];
}
function standard2Table(report) {
  const readings=report.standard2?.readings ?? [{inj:1},{inj:2}];
  return {title:"STANDARD 2 AREA - Standard Solution-2",
    head:[...readings.map(row=>"Inj " + row.inj),"Average","SIMILARITY FACTOR"],
    body:[[...readings.map(row=>valueText(row.area)),valueText(report.standard2?.averageArea),valueText(report.similarityFactor)]]};
}

export async function createReportsPdf(reports) {
  const image = await logo();
  const createDocument=()=>new jsPDF({unit:"mm",format:"a4",orientation:"portrait"});
  const profiles=[
    {fontSize:7,padding:1.2,minHeight:5},
    {fontSize:7,padding:0.7,minHeight:4.3},
    {fontSize:6.5,padding:0.45,minHeight:3.6},
  ];
  function drawReport(doc,report,profile,newPage=false) {
  if(newPage)doc.addPage();
  const firstPage=doc.getCurrentPageInfo().pageNumber;
  let fits=true;
  function page(report, subtitle) {
    doc.setDrawColor(0);
    doc.rect(8, 8, 194, 281);
    doc.setFont("helvetica", "bold").setFontSize(9);
    doc.text(valueText(report.organisationName) || (report.reportType==="assay"?"Assay":"Dissolution profile"), 12, 16, {maxWidth:66});
    doc.setFontSize(8);
    doc.text(valueText(report.organisationLocation), 12, 26);
    doc.text(report.reportType==="assay"?"ASSAY - MULTIPLE COMPONENTS":"DISSOLUTION PROFILE", 115, 16, {align:"center"});
    doc.text("CALCULATION SHEET", 115, 22, {align:"center"});
    if (image) {
      const height=30*image.readUInt32BE(20)/image.readUInt32BE(16);
      doc.addImage(new Uint8Array(image), "PNG", 165, 12+(10-height)/2, 30, height);
    }
    doc.setFont("helvetica", "normal").setFontSize(7);
    const lines=doc.splitTextToSize("Batch: " + valueText(report.batchNo) + " | " + subtitle,186);
    doc.text(lines,12,33);
    return Math.max(36,33+lines.length*3);
  }
  function table(data, y, x = 12, width = 186, extracted = false) {
    doc.setFont("helvetica","bold").setFontSize(8);
    if(data.title&&report.reportType!=="assay")doc.text(data.title,x,y+3);
    const pageBefore=doc.getCurrentPageInfo().pageNumber;
    autoTable(doc, {
      startY: y + (data.title?5:0), margin: {left:x,right:210-x-width,bottom:12,top:report.reportType==="assay"?45:10}, tableWidth:width,
      head: data.head?.length ? [data.head] : undefined, body:data.body,
      theme:"grid",
      pageBreak:"avoid",rowPageBreak:"avoid",
      styles:{fontSize:profile.fontSize,cellPadding:{vertical:profile.padding,horizontal:1},
        lineColor:0,lineWidth:0.15,textColor:0,minCellHeight:profile.minHeight,halign:"center"},
      headStyles:{fillColor:255,textColor:0,fontStyle:"bold"},
      bodyStyles:{fillColor:extracted ? [224,224,224] : 255},
      willDrawPage:hook=>{
        if(report.reportType==="assay"){
          const newPage=doc.getCurrentPageInfo().pageNumber!==pageBefore;
          if(newPage)page(report,"Continued");
          if(data.title){
            doc.setFont("helvetica","bold").setFontSize(8);
            doc.text(data.title+(hook.pageNumber>1?" (continued)":""),x,newPage?41:y+3);
          }
        }
      },
    });
    if(doc.getCurrentPageInfo().pageNumber!==pageBefore || doc.lastAutoTable.finalY>285)fits=false;
    return doc.lastAutoTable.finalY;
  }
      if(report.reportType==="assay"){
        const tables=assayTables(report);
        let y=page(report,"Standards and similarity");
        y=table({body:[["Product",report.product??""],["Batch",report.batchNo],["Condition",report.condition??""],["Pack",report.pack??""],["Protocol / experiment",[report.protocolNo,report.experimentNo].filter(Boolean).join(" / ")],["Analysis date",dateText(report.analysisDate)]]},y);
        for(const data of tables.slice(0,4))y=table(data,y+2);
        doc.setFont("helvetica","normal").setFontSize(6.5);
        const formula=doc.splitTextToSize(ASSAY_NOTES.join("\n"),186);doc.text(formula,12,y+5);
        if(y+5+formula.length*3>285)fits=false;
        if(doc.getCurrentPageInfo().pageNumber!==firstPage)fits=false;
        doc.addPage();y=page(report,"Observations and results");
        for(const data of tables.slice(4))y=table(data,y+2);
        return fits && doc.getCurrentPageInfo().pageNumber===firstPage+1;
      }
      let y=page(report,"Observations");
      y = table({body:metadata(report).map((row,index)=>index===2
          ? [{content:row[0],styles:{fontStyle:"bold"}},{content:row[1],colSpan:3,styles:{fillColor:[224,224,224]}}]
          : row.map((value,column)=>({content:value,styles:column%2
            ? {fillColor:[224,224,224]} : {fontStyle:"bold"}})))},y);
        y = table({title:"STANDARD 1 - Weights and dilution details",body:WEIGHT_ROWS.map(row =>
          row.flatMap(([key,label]) => [label,valueText(weightValue(report,key))])
        )}, y + 2);
        y = table(standardTable(report), y + 2, 12, 186, true);
        y = table({title:"STANDARD 2 - Weights and dilution details",body:STANDARD2_WEIGHT_ROWS.map(row=>
          row.flatMap(([key,label])=>[label,valueText(standard2Value(report,key))]))},y+2,12,186,true);
        y = table(standard2Table(report),y+2,12,186,true);
        doc.setFont("helvetica","normal").setFontSize(7);
        // const similarity = doc.splitTextToSize(SIMILARITY_FORMULA,186);
        // doc.text(similarity,12,y+5);
        // y += 5 + similarity.length * 3;
      y += 3;
      const left = table(unitTable(report,"testAreas","TEST AREA (An)"), y, 12, 138, true);
      const right = table(bracketTable(report), y, 163, 35, true);
      y = Math.max(left,right) + 8;
      doc.setFont("helvetica","normal").setFontSize(7);
      doc.text("Dn = An x Ws x V2 x Tv x V5 x P / (As x V1 x V3 x L x V4)",12,y);
      y += 5;
      const formula = doc.splitTextToSize(BKT_RSD_FORMULA,186);
      doc.text(formula,12,y);
      y += formula.length * 3 + 1;
      // const note = doc.splitTextToSize(BKT_RSD_NOTE,186);
      // doc.text(note,12,y);
      // y += note.length * 3;
      table(unitTable(report,"drugDissolvedPercent","% DRUG DISSOLVED (Dn)"),y,12,138);
      table(bracketTable(report,true),y,163,35);
      if(doc.getCurrentPageInfo().pageNumber!==firstPage)fits=false;

      doc.addPage();
      y=page(report,"Correction factors and corrected results");
      y = table(unitTable(report,"correctionFactors","CORRECTION FACTORS"),y+2);
      y = table(unitTable(report,"correctedResults","CORRECTED RESULTS",true),y+6);
        table({title:"Sign-off",body:[
          [SIGNATURE_FIELDS[0],SIGNATURE_FIELDS[1]],
          [SIGNATURE_FIELDS[2],SIGNATURE_FIELDS[3]],
          [SIGNATURE_FIELDS[4],SIGNATURE_FIELDS[5]],
        ].map(fields=>fields.flatMap(([key,label,type])=>[label,type==="date"?dateText(report[key]):valueText(report[key])]))},y+8);
      return fits && doc.getCurrentPageInfo().pageNumber===firstPage+1;
  }
  // Measure complete reports before drawing the final PDF. Tighten row padding
  // only when necessary; never split time-point tables or discard readings.
  const layouts=reports.map(report=>{
    for(const profile of profiles){
      if(drawReport(createDocument(),report,profile))return profile;
    }
    // Assay reports may contain any number of tests. Continue their tables on
    // additional pages instead of imposing the dissolution two-page limit.
    if(report.reportType==="assay")return profiles[0];
    throw Object.assign(new Error("Report "+valueText(report.batchNo)+
      " has more content than can fit legibly on two A4 pages. Reduce long metadata or use the Excel export."),{status:422});
  });
  const doc=createDocument();
  for(const [index,report] of reports.entries()){
    drawReport(doc,report,layouts[index],index>0);
  }
  return Buffer.from(doc.output("arraybuffer"));
}

function excelValue(value) {
  const text = valueText(value);
  if (!text) return null;
  if (/^\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?$/.test(text) &&
      text.split(/[Ee]/)[0].replace(/[.]/g,"").replace(/^0+/,"").length <= 15 &&
      Number.isFinite(Number(text))) return Number(text);
  return text;
}

export async function createReportsExcel(reports) {
  const workbook = new ExcelJS.Workbook();
  workbook.creator = "Dissolution Profile Management System";
  const image = await logo();
  const imageId = image ? workbook.addImage({buffer:image,extension:"png"}) : null;
  const names = new Set();
  for (const [index,report] of reports.entries()) {
    const base = (report.batchNo || "Report").replace(/[\\/*?:[\]]/g,"_").slice(0,25);
    let name = base;
    let suffix = 1;
    while (names.has(name.toLowerCase())) name = base + "_" + ++suffix;
    names.add(name.toLowerCase());
    const sheet = workbook.addWorksheet(name, {
      pageSetup:{paperSize:9,orientation:"portrait",fitToPage:true,fitToWidth:1,fitToHeight:0,
        margins:{left:0.2,right:0.2,top:0.3,bottom:0.3,header:0.1,footer:0.1}},
    });
    if(report.reportType==="assay"){
      writeAssayExcel(sheet,report,{excelValue,image,imageId});
      continue;
    }
    sheet.columns = Array.from({length:11},(_,column)=>({width:column===0?17:12}));
    let row = 1;
    function cell(r,c,value,header=false,gray=false) {
      const target = sheet.getCell(r,c);
      target.value = excelValue(value);
      target.font = {name:"Arial",size:10,bold:header};
      target.alignment = {vertical:"middle",horizontal:header?"center":"left",wrapText:true,shrinkToFit:true};
      target.border = Object.fromEntries(["top","left","bottom","right"].map(side=>[side,{style:"thin"}]));
      if (gray) target.fill={type:"pattern",pattern:"solid",fgColor:{argb:"FFE0E0E0"}};
      sheet.getRow(r).height=23;
    }
    function merged(r,start,end,value,header=false,gray=false) {
      if (start!==end) sheet.mergeCells(r,start,r,end);
      for(let c=start;c<=end;c++)cell(r,c,c===start?value:null,header,gray);
      // Merged slaves share their master's value; set it after styling.
      sheet.getCell(r,start).value=excelValue(value);
    }
    merged(row,1,4,report.organisationName,true);
    merged(row,5,8,"DISSOLUTION PROFILE",true);
    merged(row,9,11,"",true);
    if(imageId!==null)sheet.addImage(imageId,{tl:{col:8,row:0},ext:{width:120,height:120*image.readUInt32BE(20)/image.readUInt32BE(16)}});
    row++;
    merged(row,1,4,report.organisationLocation,true);
    merged(row,5,8,"CALCULATION SHEET",true);merged(row,9,11,"",true);row++;
    for(const [metadataIndex,[label,value,label2,value2]] of metadata(report).entries()){
      if(metadataIndex===2){merged(row,1,2,label,true);merged(row,3,11,value,false,true);row++;continue;}
      merged(row,1,2,label,true);merged(row,3,6,value,false,true);
      merged(row,7,8,label2,true);merged(row,9,11,value2,false,true);row++;
    }
    merged(row++,1,11,"STANDARD 1 - Weights and dilution details",true);
    for(const fields of WEIGHT_ROWS){
      for(const [fieldIndex,[key,label]] of fields.entries()){
        cell(row,fieldIndex*2+1,label,true);
        cell(row,fieldIndex*2+2,weightValue(report,key),false,true);
      }
      cell(row,11,"");row++;
    }
    const std=standardTable(report);
    merged(row++,1,11,std.title,true);
    for(const [tableRow,values] of [std.head,...std.body].entries()){
      values.forEach((value,c)=>cell(row,c+1,value,tableRow===0,tableRow>0));row++;
    }
    merged(row++,1,11,"STANDARD 2 - Weights and dilution details",true);
    for(const fields of STANDARD2_WEIGHT_ROWS){
      for(const [fieldIndex,[key,label]] of fields.entries()){
        cell(row,fieldIndex*2+1,label,true);
        cell(row,fieldIndex*2+2,standard2Value(report,key),false,true);
      }
      row++;
    }
    const std2=standard2Table(report);
    merged(row++,1,11,std2.title,true);
    for(const [tableRow,values] of [std2.head,...std2.body].entries()){
      values.forEach((value,c)=>{
        cell(row,c+1,value,tableRow===0,tableRow>0);
        if(tableRow>0 && c===values.length-1) sheet.getCell(row,c+1).numFmt="0.00";
      });row++;
    }
    // merged(row,1,11,SIMILARITY_FORMULA);sheet.getRow(row++).height=36;
    function leftTable(data,start,gray=false){
      merged(start,1,7,data.title,true);
      data.head.forEach((value,c)=>cell(start+1,c+1,value,true));
      data.body.forEach((values,r)=>values.forEach((value,c)=>{
        cell(start+2+r,c+1,value,false,gray);
        if(c>0 && data.title.includes("DRUG DISSOLVED")) sheet.getCell(start+2+r,c+1).numFmt="0.0";
        if(c>0 && data.title==="CORRECTION FACTORS") sheet.getCell(start+2+r,c+1).numFmt="0.000";
      }));
      return start+2+data.body.length;
    }
    function rightTable(data,start,gray=false){
      merged(start,9,11,data.title,true);
      merged(start+1,9,11,data.head[0],true);
      data.body.forEach((values,r)=>{
        merged(start+2+r,9,11,values[0],false,gray);
        if(data.title.includes("RSD")) sheet.getCell(start+2+r,9).numFmt="0";
      });
      return start+2+data.body.length;
    }
    row++;
    row=Math.max(leftTable(unitTable(report,"testAreas","TEST AREA (An)"),row,true),
      rightTable(bracketTable(report),row,true))+1;
    merged(row++,1,11,"Dn = An x Ws x V2 x Tv x V5 x P / (As x V1 x V3 x L x V4)");
    merged(row,1,11,BKT_RSD_FORMULA);sheet.getRow(row++).height=36;
    // merged(row,1,11,BKT_RSD_NOTE);sheet.getRow(row++).height=36;
    row=Math.max(leftTable(unitTable(report,"drugDissolvedPercent","% DRUG DISSOLVED (Dn)"),row),
      rightTable(bracketTable(report,true),row))+2;
    row=leftTable(unitTable(report,"correctionFactors","CORRECTION FACTORS"),row)+1;
    const corrected=unitTable(report,"correctedResults","CORRECTED RESULTS",true,true);
    merged(row++,1,11,corrected.title,true);
    corrected.head.forEach((value,c)=>cell(row,c+1,value,true));row++;
    corrected.body.forEach(values=>{
      values.forEach((value,c)=>{
        cell(row,c+1,value);
        // Store rounded corrected units and their numeric statistics. Raw AREA
        // strings keep their original precision through excelValue.
        if(c>=1 && value!=="" && Number.isFinite(Number(value)))sheet.getCell(row,c+1).value=Number(value);
        if(c>=1 && c<=9)sheet.getCell(row,c+1).numFmt="0";
        if(c===10)sheet.getCell(row,c+1).numFmt="0.00";
      });row++;
    });
    row++;
    for(let i=0;i<SIGNATURE_FIELDS.length;i+=2){
      for(const [j,[key,label,type]] of SIGNATURE_FIELDS.slice(i,i+2).entries()){
        merged(row,j*6+1,j*6+2,label,true);
        merged(row,j*6+3,j===0?6:11,type==="date"?dateText(report[key]):report[key]);
      }row++;
    }
    sheet.pageSetup.printArea="A1:K"+(row-1);
    sheet.headerFooter.oddFooter="Report "+(index+1)+" | Page &P of &N";
  }
  return Buffer.from(await workbook.xlsx.writeBuffer());
}
