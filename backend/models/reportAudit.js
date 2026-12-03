import mongoose from "mongoose";

export const reportEditSchema=new mongoose.Schema({
  userCode:{type:String,required:true},
  userName:{type:String,required:false},
  editedAt:{type:Date,required:true},
  remarks:{type:String,required:true,trim:true,maxlength:2000},
},{_id:false});

export const reportAuditFields={
  revision:{type:Number,default:0,min:0},
  editHistory:{type:[reportEditSchema],default:[]},
};
