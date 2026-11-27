import mongoose from "mongoose";

const varSchema = new mongoose.Schema({
  component: {type:String,required:false,trim:true},
  variable: { type: String, required: true },
  inj: { type: String, required: true },
  area: { type: String, required: true },
//   refreshToken: { type: String, select: false },
});

const varsSchema= new mongoose.Schema({
  filename:{ type: String, required: true, unique: true },
  reportType:{type:String,enum:["dissolution","assay"],required:false},
  batchNumbers:[String],
  components:[String],
  extractionWarnings:[String],
  variables:{type:[varSchema],
    validate: [
        (val) => val.length > 0,
        "Must have atleast 1 variable",
      ],}
})

const Variables = mongoose.model("Variables", varsSchema);

export default Variables;
