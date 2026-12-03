import Report from "../models/report.js";
import AssayReport from "../models/assayReport.js";
import {prepareDissolutionReport} from "../services/dissolutionSubmission.js";
import {prepareAssayReport} from "./assayReportController.js";
import {calculateReportResults} from "../../shared/dissolution.js";
import {calculateAssayReport} from "../../shared/assay.js";
import {serializeReport} from "../services/reportQuery.js";
import {handleError} from "./reportControllers.js";

const validId=id=>typeof id==="string"&&/^[a-f\d]{24}$/i.test(id);
function displayReport(value){
  const report=serializeReport(value);
  report.revision??=0;report.editHistory??=[];
  return report.reportType==="assay"?calculateAssayReport(report):calculateReportResults(report);
}
function sourceIdentity(report){
  const reading=r=>[r.variable,String(r.inj),String(r.sourceKey??r.sourceVariableId??""),r.component??"",r.unit??"",r.number??""];
  if(report.reportType==="assay")return JSON.stringify({
    components:report.components.map(c=>[c.name,...["standard","standard2","brackets"].map(k=>(c[k]??[]).map(reading))]),
    tests:report.tests.map(t=>t.readings.map(reading)),
  });
  return JSON.stringify({standard:report.standard.readings.map(reading),standard2:(report.standard2?.readings??[]).map(reading),
    brackets:report.bracketingStandards.map(reading),
    points:report.timePoints.map(p=>[p.timeUnit??"hours",Number(p.timeValue??p.timeHours),p.readings.map(reading)]),
  });
}
export async function getSavedReport(req,res){
  try{
    if(!validId(req.params.id))return res.status(400).json({message:"Invalid report ID."});
    const report=await Report.findById(req.params.id).lean();
    if(!report)return res.status(404).json({message:"Report not found."});
    return res.status(200).json({report:displayReport(report)});
  }catch(error){return handleError(res,error,"Unable to load this report.");}
}
export async function updateSavedReport(req,res){
  try{
    if(typeof req.user!=="string"||!req.user.trim())return res.status(401).json({message:"A logged-in user is required to edit reports."});
    if(!validId(req.params.id))return res.status(400).json({message:"Invalid report ID."});
    const {report:data,remarks,revision}=req.body??{};
    if(typeof remarks!=="string"||!remarks.trim()||remarks.trim().length>2000)
      return res.status(422).json({message:"Edit remarks are compulsory (up to 2000 characters)."});
    if(!data||typeof data!=="object"||Array.isArray(data)||!Number.isSafeInteger(revision)||revision<0)
      return res.status(400).json({message:"Supply a complete report and its revision number."});
    const stored=await Report.findById(req.params.id).lean();
    if(!stored)return res.status(404).json({message:"Report not found."});
    if(revision!==(stored.revision??0))return res.status(409).json({message:"This report was edited by another user. Reopen it before saving."});
    const trusted=serializeReport(stored),input=structuredClone(data);
    // The edit form changes values and metadata; extracted source identities stay fixed.
    for(const k of ["reportType","sourceVariablesId","sourceBatchNo","sourceReportKey","sampleNumber"]){
      if(trusted[k]!==undefined)input[k]=trusted[k];else delete input[k];
    }
    try{
      if(sourceIdentity(input)!==sourceIdentity(trusted))return res.status(422).json({message:"Keep the saved report's mapped variables, components and time points when editing."});
    }catch{return res.status(422).json({message:"Supply the saved report's complete reading arrays."});}
    const sourceBatchNo=trusted.sourceBatchNo??trusted.batchNo;
    const mapped={reports:[{...trusted,batchNo:sourceBatchNo}]};
    let candidate;
    if(trusted.reportType==="assay")candidate=await prepareAssayReport(input,mapped,{excludeReportId:stored._id});
    else candidate=prepareDissolutionReport({...input,sourceBatchNo},mapped,{editing:true});
    await candidate.validate();
    const payload=candidate.toObject();
    for(const k of ["_id","__v","createdAt","updatedAt","editHistory","revision"])delete payload[k];
    const unset={};
    for(const key of ["analysisDate","useBefore","analysedDate","checkedDate"])
      if(!Object.hasOwn(payload,key)&&Object.hasOwn(stored,key))unset[key]=1;
    const entry={userCode:req.user.trim(),userName:typeof req.userName==="string"?req.userName:"",
      editedAt:new Date(),remarks:remarks.trim()};
    const Model=trusted.reportType==="assay"?AssayReport:Report;
    const match={_id:stored._id,...(revision===0?{$or:[{revision:0},{revision:{$exists:false}}]}:{revision})};
    const updated=await Model.findOneAndUpdate(match,{$set:payload,$push:{editHistory:entry},$inc:{revision:1},
      ...(Object.keys(unset).length?{$unset:unset}:{})},{new:true}).lean();
    if(!updated)return res.status(409).json({message:"This report changed while you were editing. Reopen it before saving."});
    return res.status(200).json({message:"Report changes saved.",report:displayReport(updated)});
  }catch(error){return handleError(res,error,"Unable to save report changes.");}
}
