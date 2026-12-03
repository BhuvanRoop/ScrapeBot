import Report from "../models/report.js";
import {buildReportFilter,dateRange,readFilters,serializeReport} from "../services/reportQuery.js";
import {createReportsExcel,createReportsPdf} from "../services/reportExport.js";
import {calculateReportResults} from "../../shared/dissolution.js";
import {dateText} from "../../shared/dates.js";
import {calculateAssayReport} from "../../shared/assay.js";

function failure(res,error) {
  if (error.status) return res.status(error.status).json({message:error.message});
  console.error("Report retrieval/export failed:",error);
  return res.status(500).json({message:"Unable to load or export reports."});
}
async function matching(query) {
  const reports = await Report.find(buildReportFilter(query)).sort({createdAt:-1,_id:-1}).lean();
  return reports.map(report => report.reportType==="assay"?calculateAssayReport(serializeReport(report)):calculateReportResults(serializeReport(report)));
}
export async function getAllReports(req,res) {
  try {
    const reports=await matching(req.query);
    return res.status(200).json({reports,count:reports.length});
  }catch(error){return failure(res,error);}
}
export async function getReportSuggestions(req,res) {
  try {
    const filters=readFilters(req.query);
    const base={...filters,analysisDate:dateRange(filters.analysisDate)?filters.analysisDate:""};
    const filter=buildReportFilter(base);
    const [products,batches,dates]=await Promise.all([
      Report.distinct("product",filter),
      Report.distinct("batchNo",filter),
      Report.distinct("analysisDate",buildReportFilter({...base,analysisDate:""})),
    ]);
    const texts=items=>[...new Set(items.filter(Boolean).map(String))].sort((a,b)=>a.localeCompare(b)).slice(0,25);
    const isoPrefix=/^\d{4}(?:-|$)/.test(filters.analysisDate);
    const analysisDates=[...new Set(dates.filter(Boolean).map(value=>new Date(value).toISOString().slice(0,10)))]
      .filter(day=>(isoPrefix?day:dateText(day)).startsWith(filters.analysisDate)).sort().slice(0,25);
    return res.status(200).json({products:texts(products),batchNumbers:texts(batches),analysisDates});
  }catch(error){return failure(res,error);}
}
async function exportReports(req,res,type) {
  try {
    const reports=await matching(req.query);
    if(!reports.length)return res.status(404).json({message:"No reports match these filters."});
    const exportData=reports.map(({editHistory,...report})=>{void editHistory;return report;});
    const buffer=type==="pdf"?await createReportsPdf(exportData):await createReportsExcel(exportData);
    res.setHeader("Content-Type",type==="pdf"?"application/pdf":"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet");
    res.setHeader("Content-Disposition",'attachment; filename="'+(readFilters(req.query).reportType||"dissolution")+'-reports.'+(type==="pdf"?"pdf":"xlsx")+'"');
    return res.status(200).send(buffer);
  }catch(error){return failure(res,error);}
}
export const exportReportsPdf=(req,res)=>exportReports(req,res,"pdf");
export const exportReportsExcel=(req,res)=>exportReports(req,res,"excel");
