import mongoose from "mongoose";
import {reportAuditFields} from "./reportAudit.js";
import {assayProblems} from "../../shared/assay.js";
const schema=new mongoose.Schema({
 ...reportAuditFields,
 reportType:{type:String,enum:["assay"],required:true},formulaVersion:{type:String,default:"assay-template-v1"},
 sourceVariablesId:{type:mongoose.Schema.Types.ObjectId,required:true},sourceReportKey:{type:String,required:true},
 sourceBatchNo:String,batchNo:{type:String,required:true,trim:true},sampleNumber:Number,
 product:String,condition:String,pack:String,experimentNo:String,protocolNo:String,
 organisationName:String,organisationLocation:String,analysisDate:Date,
 analysedBy:String,checkedBy:String,analysedDate:Date,checkedDate:Date,sheetNo:String,sopNo:String,
 components:{type:[mongoose.Schema.Types.Mixed],required:true},tests:{type:[mongoose.Schema.Types.Mixed],required:true},
 excludedReadings:[mongoose.Schema.Types.Mixed],warnings:[String],statistics:mongoose.Schema.Types.Mixed,
 readingKeys:[String],
 resultPlaces:{type:Number,enum:[0,1,2,3],default:1},
},{timestamps:true,collection:"reports"});
schema.pre("validate",function(){for(const message of assayProblems(this.toObject()))this.invalidate("assay",message);});
schema.index({sourceVariablesId:1,readingKeys:1},{unique:true,partialFilterExpression:{reportType:"assay","readingKeys.0":{$exists:true}}});
export default mongoose.models.AssayReport??mongoose.model("AssayReport",schema);
