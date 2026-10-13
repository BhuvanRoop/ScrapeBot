import mongoose from "mongoose";

const varSchema = new mongoose.Schema({
  variable: { type: String, required: true },
  inj: { type: String, required: true },
  area: { type: String, required: true },
//   refreshToken: { type: String, select: false },
});

const varsSchema= new mongoose.Schema({
  filename:{ type: String, required: true, unique: true },
  variables:{type:[varSchema],
    validate: [
        (val) => val.length > 0,
        "Must have atleast 1 variable",
      ],}
})

const Variables = mongoose.model("Variables", varsSchema);

export default Variables;
