import {dateText} from "../../shared/dates.js";
import {ASSAY_NOTES,ASSAY_TEST_FIELDS} from "../../shared/assay.js";

// Coordinates and widths follow the supplied multi-component assay workbooks.
// Extra components/tests extend the same sections instead of dropping readings.
const WIDTHS=[3,2.28515625,25,19.85546875,14.5703125,17.7109375,17.42578125,13.42578125,
  19.7109375,18.7109375,14,18.5703125,17.28515625,18.5703125,13.85546875,17.140625,4,1.7109375];
const THIN={style:"thin",color:{argb:"FF000000"}};
const GRAY={type:"pattern",pattern:"solid",fgColor:{argb:"FFD9D9D9"}};
const areaFormat=value=>{
  const decimals=String(value??"").match(/^\d+\.(\d+)$/)?.[1];
  return decimals?"0."+"0".repeat(Math.min(15,decimals.length)):"0";
};

export function writeAssayExcel(sheet,report,{excelValue,image,imageId}) {
  const components=report.components??[],tests=report.tests??[];
  const componentSlots=Math.max(4,components.length),testSlots=Math.max(6,tests.length);
  const resultsEnd=3+components.length,bracketStart=Math.max(9,resultsEnd+2);
  const bracketEnd=bracketStart+components.length;
  const dataEnd=Math.max(16,11+components.length,bracketEnd),lastCol=Math.max(17,dataEnd);
  const stdTitle=12+componentSlots,stdHeader=stdTitle+1,stdData=stdHeader+1;
  const weightHeader=stdData+componentSlots+2,weightData=weightHeader+1;
  const observations=weightData+componentSlots+1,observationHeader=observations+2,observationData=observationHeader+2;
  const resultsTitle=observationData+testSlots+1,resultHeader=resultsTitle+3,resultData=resultHeader+2;
  const statistics=resultData+testSlots;
  const bracketCount=Math.max(1,...components.map(c=>c.brackets?.length??0));
  const signoff=Math.max(statistics+2,resultHeader+bracketCount*2-1)+4,footer=signoff+5;
  sheet.columns=Array.from({length:lastCol+1},(_,i)=>({
    width:i===lastCol?1.7109375:i>=16&&i<dataEnd?20:WIDTHS[i]??17,
  }));
  sheet.properties.defaultRowHeight=12.95;
  sheet.views=[{showGridLines:false,zoomScale:70}];
  sheet.pageSetup={...sheet.pageSetup,orientation:"landscape",paperSize:9,fitToPage:true,
    fitToWidth:1,fitToHeight:tests.length<=6&&components.length<=4?1:0,
    horizontalCentered:true,printArea:`A1:${sheet.getColumn(lastCol+1).letter}${footer}`,
    margins:{left:0.25,right:0.25,top:0.3,bottom:0.3,header:0.1,footer:0.1}};
  sheet.headerFooter.oddHeader="&RPage &P of &N";

  function cell(row,col,value,{bold=false,gray=false,format="General",area=false,text=false,border=true,align="center",size=10}={}) {
    const c=sheet.getCell(row,col);
    c.value=text?(value==null?null:String(value)):excelValue(value);
    c.font={name:"Arial",size,bold,color:{argb:"FF000000"}};
    c.alignment={horizontal:align,vertical:"middle",wrapText:true};
    c.numFmt=area?areaFormat(value):format;
    c.border=border?{top:THIN,bottom:THIN,left:THIN,right:THIN}:{};
    if(gray)c.fill=GRAY;
    return c;
  }
  function merged(row,start,end,value,options={},endRow=row) {
    if(start!==end||row!==endRow)sheet.mergeCells(row,start,endRow,end);
    for(let r=row;r<=endRow;r++)for(let c=start;c<=end;c++)cell(r,c,null,options);
    const master=sheet.getCell(row,start);master.value=options.text?(value==null?null:String(value)):excelValue(value);return master;
  }
  function height(row,value) {sheet.getRow(row).height=value;}
  const nameHeight=name=>Math.max(13,Math.ceil(String(name??"").length/25)*13);
  const componentHeaderHeight=start=>Math.max(28,...components.map((c,i)=>
    Math.ceil(c.name.length/Math.max(8,Math.floor(sheet.getColumn(start+i).width*0.8)))*13));

  height(1,9);for(let r=2;r<=5;r++)height(r,15.95);height(6,6.75);height(7,9.95);
  const organisation=merged(2,2,4,[report.organisationName,report.organisationLocation].filter(Boolean).join("\n"),{bold:true,size:12},6);
  organisation.font={...organisation.font,name:"Times New Roman"};
  const title=merged(4,6,10,"Calculation Excel Sheet-Assay (Multiple Components)",{bold:true,border:false,size:12});
  title.font={...title.font,name:"Times New Roman"};
  merged(2,14,17,"",{border:false},4);
  if(imageId!==null&&imageId!==undefined)sheet.addImage(imageId,{tl:{col:13,row:1},ext:{width:220,height:220*image.readUInt32BE(20)/image.readUInt32BE(16)}});

  for(const [row,left,value,right,value2] of [
    [8,"Name of Product",report.product,"Test",`Assay (${components.map(c=>c.name).join(", ")})`],
    [9,"Protocol Number/Parameter",report.protocolNo,"Expt. No./AR. No.",report.experimentNo],
    [10,"Batch No.",report.batchNo,"Date of Analysis",dateText(report.analysisDate)],
  ]){
    merged(row,2,4,left,{bold:true,align:"left"});merged(row,5,9,value,{gray:true,text:true});
    cell(row,10,right,{bold:true});merged(row,11,16,value2,{gray:true,text:true});
    height(row,row===8?28:24);
  }
  for(let i=0;i<componentSlots;i++){
    const row=11+i,c=components[i];
    cell(row,5,c?.name,{gray:Boolean(c),align:"left"});cell(row,6,c?"WRS. No.":null,{bold:true});
    cell(row,7,c?.wrsNo,{gray:Boolean(c),text:true});cell(row,8,c?"Use Before":null,{bold:true});
    cell(row,9,c?dateText(c.useBefore):null,{gray:Boolean(c)});height(row,c?Math.max(16,nameHeight(c.name)):13);
  }
  cell(11,10,"Condition",{bold:true});merged(11,11,16,report.condition,{gray:true,text:true});
  cell(12,10,"Pack",{bold:true});merged(12,11,16,report.pack,{gray:true,text:true});

  merged(stdTitle,2,11,"Standard Replicate details",{bold:true});merged(stdTitle,12,16,"Similarity Factor",{bold:true});
  merged(stdHeader,2,3,"No. Of Inj",{bold:true});
  [1,2,3,4,5,6,"Average","%RSD","2nd Std. Wt","Area (1)","Area (2)","Average area","Similarity factor"]
    .forEach((v,i)=>cell(stdHeader,i+4,v,{bold:true}));height(stdHeader,26);
  for(let i=0;i<componentSlots;i++){
    const row=stdData+i,c=components[i];merged(row,2,3,c?.name);
    for(let inj=1;inj<=6;inj++)cell(row,inj+3,c?.standard?.find(s=>Number(s.inj)===inj)?.area,{gray:Boolean(c),area:true});
    cell(row,10,c?.averageArea,{format:"0"});cell(row,11,c?.rsdPercent,{format:"0.0"});
    cell(row,12,c?.weights?.Ws2,{gray:Boolean(c)});
    cell(row,13,c?.standard2?.find(s=>Number(s.inj)===1)?.area,{gray:Boolean(c),area:true});
    cell(row,14,c?.standard2?.find(s=>Number(s.inj)===2)?.area,{gray:Boolean(c),area:true});
    cell(row,15,c?.averageArea2,{format:"0.0"});cell(row,16,c?.similarityFactor,{bold:true,format:"0.00"});
    height(row,c?Math.max(16,nameHeight(c.name)):13);
  }
  merged(weightHeader,2,3,"Standard Name",{bold:true});
  ["Wt. of WS/RS in mg","V1 mL","V2 mL","V3 mL","V4 mL","V5 mL","AW/Wt/mL in mg","LC","Potency"]
    .forEach((v,i)=>cell(weightHeader,4+i,v,{bold:true}));height(weightHeader,28);
  for(let i=0;i<componentSlots;i++){
    const row=weightData+i,c=components[i];merged(row,2,3,c?.name);
    ["Ws","V1","V2","V3","V4","V5","AW","LC","P"].forEach((key,j)=>cell(row,j+4,c?.weights?.[key],{gray:Boolean(c)}));
    height(row,c?Math.max(16,nameHeight(c.name)):13);
  }
  merged(observations,2,4,"Observations:",{bold:true,align:"left",border:false});
  ["Test. Name/No.","Weight of test sample or number of tabs/caps added",...Array.from({length:7},(_,i)=>`V${i+6} (mL)`)]
    .forEach((v,i)=>merged(observationHeader,i+3,i+3,v,{bold:true},observationHeader+1));
  if(components.length)merged(observationHeader,12,11+components.length,"Test sample Area/Abs.",{bold:true});
  components.forEach((c,i)=>cell(observationHeader+1,12+i,c.name,{bold:true}));
  height(observationHeader,20);height(observationHeader+1,componentHeaderHeight(12));
  for(let i=0;i<testSlots;i++){
    const row=observationData+i,t=tests[i];cell(row,3,t?.name,{gray:Boolean(t)});
    ASSAY_TEST_FIELDS.forEach((key,j)=>cell(row,4+j,t?.weights?.[key],{gray:Boolean(t)}));
    components.forEach((c,j)=>cell(row,12+j,t?.readings?.find(r=>r.component===c.name)?.area,{gray:Boolean(t),area:true}));
    height(row,t?nameHeight(t.name):13);
  }
  merged(resultsTitle,2,3,"Results :",{bold:true,align:"left",border:false}).note=ASSAY_NOTES.join("\n");
  merged(resultsTitle+1,3,4,"% of labelled amount round off:",{bold:true,align:"right",border:false});
  cell(resultsTitle+1,5,report.resultPlaces??1);
  merged(resultHeader,3,3,"Sample",{bold:true},resultHeader+1);
  if(components.length)merged(resultHeader,4,resultsEnd,"% of labeled Amount",{bold:true});
  components.forEach((c,i)=>cell(resultHeader+1,4+i,c.name,{bold:true}));
  height(resultHeader,20);height(resultHeader+1,componentHeaderHeight(4));
  const decimals="0"+(Number(report.resultPlaces??1)?"."+"0".repeat(Number(report.resultPlaces??1)):"");
  for(let i=0;i<testSlots;i++){
    const row=resultData+i,t=tests[i];cell(row,3,t?.name);
    components.forEach((c,j)=>cell(row,4+j,t?.results?.[c.name]??"NA",{format:decimals}));
    height(row,t?nameHeight(t.name):13);
  }
  for(const [i,[key,label]] of [["average","% Average"],["standardDeviation","Standard Deviation"],["rsdPercent","%RSD"]].entries()){
    cell(statistics+i,3,label,{bold:true});
    components.forEach((c,j)=>cell(statistics+i,4+j,report.statistics?.[c.name]?.[key]??"NA",{bold:true,format:"0.0"}));
    height(statistics+i,key==="standardDeviation"?27:16);
  }
  merged(resultsTitle+1,bracketStart,bracketEnd,"Bracketing Standard Details",{bold:true});
  cell(resultsTitle+2,bracketStart,"Component Name",{bold:true});
  components.forEach((c,i)=>cell(resultsTitle+2,bracketStart+1+i,c.name,{bold:true}));height(resultsTitle+2,componentHeaderHeight(bracketStart+1));
  for(let i=0;i<bracketCount;i++){
    const row=resultHeader+i*2;
    cell(row,bracketStart,bracketCount===1?"Area":`Area ${i+1}`,{bold:true});
    cell(row+1,bracketStart,bracketCount===1?"%RSD":`%RSD ${i+1}`,{bold:true});
    components.forEach((c,j)=>{
      const reading=c.brackets?.[i];
      const area=cell(row,bracketStart+j+1,reading?.area,{gray:Boolean(reading),area:true});
      if(reading)area.note=`${reading.variable}; Inj ${reading.inj}`;
      cell(row+1,bracketStart+j+1,reading?.rsdPercent??"NA",{format:"0.0"});
    });
  }
  cell(signoff,3,"Analyst:",{bold:true,border:false,align:"right",size:9});merged(signoff,4,7,report.analysedBy,{border:false,align:"left",size:9});
  cell(signoff+1,3,"Date:",{bold:true,border:false,align:"right",size:9});merged(signoff+1,4,7,dateText(report.analysedDate),{border:false,align:"left",size:9});
  cell(signoff,13,"Reviewed by:",{bold:true,border:false,align:"right",size:9});merged(signoff,14,16,report.checkedBy,{border:false,align:"left",size:9});
  cell(signoff+1,13,"Date:",{bold:true,border:false,align:"right",size:9});merged(signoff+1,14,16,dateText(report.checkedDate),{border:false,align:"left",size:9});
  merged(footer,3,7,"Sheet No. "+(report.sheetNo??""),{border:false,align:"left",size:9});
  merged(footer,13,16,"SOP No. "+(report.sopNo??""),{border:false,align:"left",size:9});
  for(let row=2;row<=footer;row++)for(const col of [2,lastCol]){
    const c=sheet.getCell(row,col);c.border={...c.border,[col===2?"left":"right"]:THIN};
  }
  for(let col=2;col<=lastCol;col++)for(const row of [2,footer]){
    const c=sheet.getCell(row,col);c.border={...c.border,[row===2?"top":"bottom"]:THIN};
  }
}
