import mongoose from "mongoose";
import {reportAuditFields} from "./reportAudit.js";

const { Schema } = mongoose;

function decimalField({ required = false, positive = false } = {}) {
  return {
    type: Schema.Types.Decimal128,
    required,
    ...(required ? {} : { default: null }),
    validate: {
      validator(value) {
        if (value == null) return !required;
        const text = value.toString();
        if (/NaN|Infinity/i.test(text)) return false;
        const coefficient = text.split(/[Ee]/)[0];
        const nonzero = /[1-9]/.test(coefficient);
        return (!coefficient.startsWith("-") || !nonzero) && (!positive || nonzero);
      },
      message: positive
        ? "{PATH} must be a finite decimal greater than zero."
        : "{PATH} must be a finite, nonnegative decimal.",
    },
  };
}

const positiveInteger = {
  type: Number, required: true, min: 1,
  validate: { validator: Number.isSafeInteger, message: "{PATH} must be a positive integer." },
};
const optionalText = { type: String, required: false, trim: true };

const unitValuesSchema = new Schema(Object.fromEntries(
  [1, 2, 3, 4, 5, 6].map(unit => ["unit" + unit, decimalField()])
), { _id: false });

const sourceReadingFields = {
  variable: { type: String, required: true, trim: true },
  inj: { ...positiveInteger },
  area: decimalField({ required: true }),
  sourceVariableId: { type: Schema.Types.ObjectId, required: false },
};

const testReadingSchema = new Schema({
  ...sourceReadingFields,
  unit: { ...positiveInteger, max: 6 },
}, { _id: false });

const standardReadingSchema = new Schema({
  ...sourceReadingFields,
  area: decimalField({ required: true, positive: true }),
}, { _id: false });

const bracketSchema = new Schema({
  ...sourceReadingFields,
  number: { ...positiveInteger },
  area: decimalField({ required: true, positive: true }),
  rsdPercent: decimalField(), // Calculated; optional, unrelated to time intervals.
}, { _id: false });

const correctedResultsSchema = new Schema({
  units: { type: unitValuesSchema, required: false, default: undefined },
  average: decimalField(),
  minimum: decimalField(),
  maximum: decimalField(),
  rsdPercent: decimalField(),
}, { _id: false });

const timePointSchema = new Schema({
  timeValue: {
    type: Number, required: true, min: 0,
    validate: { validator: Number.isFinite, message: "timeValue must be finite." },
  },
  timeUnit: { type: String, enum: ["minutes", "hours"], required: true },
  timeHours: {
    type: Number, required: false, min: 0,
    validate: { validator: Number.isFinite, message: "timeHours must be finite." },
  },
  readings: {
    type: [testReadingSchema], required: true, default: undefined,
    validate: {
      validator: rows => Array.isArray(rows) && rows.length > 0 &&
        new Set(rows.map(row => row.unit)).size === rows.length,
      message: "Each time point needs readings with distinct units. Resolve duplicate units before saving.",
    },
  },
  testAreas: {
    type: unitValuesSchema, required: true,
    validate: {
      validator(values) {
        if (!values || !this.readings?.length) return false;
        const units = new Set(this.readings.map(row => row.unit));
        return this.readings.every(row =>
          row.area != null && values["unit" + row.unit] != null &&
          row.area.toString() === values["unit" + row.unit].toString()
        ) && [1, 2, 3, 4, 5, 6].every(unit =>
          units.has(unit) || values["unit" + unit] == null
        );
      },
      message: "Test AREA cells must match the mapped readings; unmeasured units must remain blank.",
    },
  },
  drugDissolvedPercent: { type: unitValuesSchema, required: false, default: undefined },
  correctionFactors: { type: unitValuesSchema, required: false, default: undefined },
  correctedResults: { type: correctedResultsSchema, required: false, default: undefined },
}, { _id: false });

const standardSchema = new Schema({
  readings: {
    type: [standardReadingSchema], required: true, default: undefined,
    validate: {
      validator: rows => Array.isArray(rows) && rows.length > 0 &&
        new Set(rows.map(row => row.inj)).size === rows.length,
      message: "Provide standard readings with distinct injection numbers.",
    },
  },
  averageArea: decimalField({ required: true, positive: true }),
  rsdPercent: decimalField(),
}, { _id: false });

const weightsAndDilutionsSchema = new Schema(Object.fromEntries(
  ["P", "Ws", "V1", "V2", "V3", "V4", "V5", "Tv", "L"].map(
    field => [field, decimalField({ required: true, positive: true })]
  )
), { _id: false });
const standard2Schema = new Schema({
  readings: {
    type:[standardReadingSchema], required:true, default:undefined,
    validate:{validator:rows=>Array.isArray(rows) && rows.length===2 &&
      new Set(rows.map(row=>row.inj)).size===2 && rows.every(row=>[1,2].includes(row.inj)),
      message:"Standard Solution-2 requires exactly two readings, injections 1 and 2."},
  },
  averageArea:decimalField({required:true,positive:true}),
  weightsAndDilutions:{type:new Schema(Object.fromEntries(
    ["P","Ws","V1","V2","V3"].map(key=>[key,decimalField({required:true,positive:true})])
  ),{_id:false}),required:true,default:undefined},
},{_id:false});

const reportSchema = new Schema({
  ...reportAuditFields,
  sourceVariablesId: { type: Schema.Types.ObjectId, ref: "Variables", required: false, index: true },
  sampleNumber: { ...positiveInteger },
  batchNo: { type: String, required: true, trim: true },
  sourceBatchNo: optionalText, // Original extracted label; batchNo is the reviewed label.
  sourceReportKey: optionalText,
  condition: optionalText,
  pack: optionalText,

  organisationName: optionalText,
  organisationLocation: optionalText,
  product: optionalText,
  experimentNo: optionalText,
  analysisDate: { type: Date, required: false },
  wrsNo: optionalText,
  useBefore: { type: Date, required: false },
  weightsAndDilutions: { type: weightsAndDilutionsSchema, required: true, default: undefined },

  standard: { type: standardSchema, required: true },
  // Optional in the schema so historical reports remain readable; required for new submissions.
  standard2:{type:standard2Schema,required:false,default:undefined},
  similarityFactor:decimalField(),
  bracketingStandards: {
    type: [bracketSchema], required: true, default: undefined,
    validate: {
      validator: rows => Array.isArray(rows) && rows.length > 0 &&
        new Set(rows.map(row => row.number + ":" + row.inj)).size === rows.length &&
        rows.every((row, index) => index === 0 ||
          rows[index - 1].number < row.number ||
          (rows[index - 1].number === row.number && rows[index - 1].inj < row.inj)),
      message: "Provide B.Standard readings in numerical name order with distinct number/injection pairs.",
    },
  },
  timePoints: {
    type: [timePointSchema], required: true, default: undefined,
    validate: {
      validator: points => Array.isArray(points) && points.length > 0 &&
        new Set(points.map(point => point.timeUnit + ":" + point.timeValue)).size === points.length,
      message: "Provide nonempty, distinct dissolution time points.",
    },
  },

  analysedBy: { type: String, required: true, trim: true },
  analysedDate: { type: Date, required: false },
  checkedBy: { type: String, required: true, trim: true },
  checkedDate: { type: Date, required: false },
  sheetNo: optionalText,
  sopNo: optionalText,
}, { timestamps: true });

const Report = mongoose.models.Report || mongoose.model("Report", reportSchema);
export default Report;
