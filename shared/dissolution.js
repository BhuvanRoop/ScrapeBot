export const UNIT_NUMBERS = [1, 2, 3, 4, 5, 6];
export const DILUTION_FIELDS = ["P", "Ws", "V1", "V2", "V3", "V4", "V5", "Tv", "L"];
export const STANDARD2_FIELDS = ["P", "Ws", "V1", "V2", "V3"];
function decimal(value) {
  if (value == null || String(value).trim() === "") return null;
  const match = String(value).trim().replaceAll(",", "").match(/^(\d+)(?:\.(\d+))?(?:[Ee]([+-]?\d+))?$/);
  if (!match) return null;
  const exponent = Number(match[3] ?? 0);
  if (!Number.isSafeInteger(exponent) || Math.abs(exponent) > 1000) return null;
  return { integer: BigInt(match[1] + (match[2] ?? "")), scale: (match[2] ?? "").length - exponent };
}
function decimalText(integer, scale, fixed = false) {
  if (scale < 0) return (integer * 10n ** BigInt(-scale)).toString();
  if (!scale) return integer.toString();
  const digits = integer.toString().padStart(scale + 1, "0");
  const split = digits.length - scale;
  const fraction = fixed ? digits.slice(split) : digits.slice(split).replace(/0+$/, "");
  return digits.slice(0, split) + (fraction ? "." + fraction : "");
}
export function averageStandardArea(readings = [], count = 5) {
  if (![2, 5].includes(count) || readings.length !== count ||
    new Set(readings.map(row => Number(row.inj))).size !== count ||
    readings.some(row => !Number.isInteger(Number(row.inj)) || Number(row.inj) < 1 || Number(row.inj) > count)) return null;
  const values = readings.map(row => decimal(row.area));
  if (values.some(value => !value || value.integer <= 0n)) return null;
  const scale = Math.max(0, ...values.map(value => value.scale));
  const sum = values.reduce((total, value) => total + value.integer * 10n ** BigInt(scale - value.scale), 0n);
  return decimalText(sum * (count === 5 ? 2n : 5n), scale + 1);
}
export function calculateSimilarityFactor(average1, average2, weight1, weight2) {
  const values = [average1, average2, weight1, weight2].map(fraction);
  if (values.some(value => !value || value.top <= 0n)) return null;
  const [a1, a2, w1, w2] = values;
  return rounded({top:a2.top * w1.top * a1.bottom * w2.bottom,
    bottom:a2.bottom * w1.bottom * a1.top * w2.top}, 2);
}
export function dnInputsReady(report) {
  const average = decimal(report.standard?.averageArea);
  return Boolean(average && average.integer > 0n && DILUTION_FIELDS.every(key => {
    const value = decimal(report.weightsAndDilutions?.[key]);
    return value && value.integer > 0n;
  }));
}
// Factors of 100 in the sheet's numerator and denominator cancel.
// Dn = An * Ws * V2 * Tv * V5 * P / (As * V1 * V3 * L * V4).
// Keep the exact ratio for dependent calculations; round Dn only for display.
function dnFraction(area, average, weights) {
  const numerator = [area, weights?.Ws, weights?.V2, weights?.Tv, weights?.V5, weights?.P].map(decimal);
  const denominator = [average, weights?.V1, weights?.V3, weights?.L, weights?.V4].map(decimal);
  if (numerator.some(value => !value) || denominator.some(value => !value || value.integer <= 0n) ||
    numerator.slice(1).some(value => value.integer <= 0n)) return null;
  let top = numerator.reduce((total, value) => total * value.integer, 1n);
  let bottom = denominator.reduce((total, value) => total * value.integer, 1n);
  const power = denominator.reduce((total, value) => total + value.scale, 0) -
    numerator.reduce((total, value) => total + value.scale, 0);
  if (power >= 0) top *= 10n ** BigInt(power);
  else bottom *= 10n ** BigInt(-power);
  return {top,bottom};
}
export function calculateDn(area, average, weights, places = 1) {
  const value = dnFraction(area,average,weights);
  return value ? rounded(value,places) : null;
}
function fraction(value) {
  const parsed = decimal(value);
  if (!parsed) return null;
  return parsed.scale >= 0
    ? { top: parsed.integer, bottom: 10n ** BigInt(parsed.scale) }
    : { top: parsed.integer * 10n ** BigInt(-parsed.scale), bottom: 1n };
}
function add(left, right) {
  return { top: left.top * right.bottom + right.top * left.bottom, bottom: left.bottom * right.bottom };
}
export function calculateRatio(numerator,denominator,places=1) {
  const top=numerator.map(fraction),bottom=denominator.map(fraction);
  if(top.some(v=>!v)||bottom.some(v=>!v||v.top<=0n))return null;
  const multiply=(a,b)=>({top:a.top*b.top,bottom:a.bottom*b.bottom});
  const a=top.reduce(multiply,{top:1n,bottom:1n}),b=bottom.reduce(multiply,{top:1n,bottom:1n});
  return rounded({top:a.top*b.bottom,bottom:a.bottom*b.top},places);
}
function rounded(value, places = 0) {
  const top = value.top * 10n ** BigInt(places);
  // Exact half-up rounding: fractions below .5 down, .5 and above up.
  return decimalText((2n * top + value.bottom) / (2n * value.bottom), places, true);
}
function correction(dn, tv) {
  return correctionFraction(fraction(dn),tv);
}
function correctionFraction(amount, tv) {
  const volume = fraction(tv);
  if (!amount || !volume || volume.top <= 0n) return null;
  return { top: amount.top * 10n * volume.bottom, bottom: amount.bottom * volume.top };
}
export function calculateCorrectionFactor(dn, tv) {
  const value = correction(dn, tv);
  return value ? rounded(value, 3) : null;
}
export function calculateCorrectedResult(dn, earlierDn = [], tv, places = 0) {
  const value = correctedFraction(fraction(dn),earlierDn.map(fraction),tv);
  if (!value) return null;
  const text = rounded(value, places);
  return places ? text.replace(/\.?0+$/, "") : text;
}
function correctedFraction(current, earlierDn, tv) {
  if (!current) return null;
  let total = { top: 0n, bottom: 1n };
  for (const value of earlierDn) {
    if (!value) return null;
    total = add(total, value);
  }
  // Add each earlier withdrawal correction once, using full-precision Dn.
  const volume = fraction(tv);
  const previousCorrection = !earlierDn.length ? total : volume?.top > 0n
    ? { top: total.top * 10n * volume.bottom, bottom: total.bottom * volume.top } : null;
  if (!previousCorrection) return null;
  return add(current, previousCorrection);
}
export function formatCorrectedValue(value) {
  const parsed = fraction(value);
  return parsed ? rounded(parsed) : "";
}
// Excel STDEV uses the sample (n - 1) standard deviation. Center decimal
// integers before conversion to avoid losing small differences in large AREAs.
export function calculateRsd(values = [], places = 2) {
  if (values.length < 2) return null;
  const parsed = values.map(decimal);
  if (parsed.some(value => !value)) return null;
  const scale = Math.max(0, ...parsed.map(value => value.scale));
  const integers = parsed.map(value => value.integer * 10n ** BigInt(scale - value.scale));
  const sum = integers.reduce((total, value) => total + value, 0n);
  if (sum <= 0n) return null;
  const n = BigInt(integers.length);
  const squared = integers.reduce((total, value) => {
    const relative = Number((value * n - sum) * 10n ** 24n / sum) / 1e24;
    return total + relative * relative;
  }, 0);
  return (Math.sqrt(squared / (integers.length - 1)) * 100).toFixed(places);
}
function resultStatistics(point) {
  const values = UNIT_NUMBERS.map(unit => point.correctedResults.units["unit" + unit]);
  // Source formulas ROUND each corrected unit before AVERAGE/MIN/MAX/STDEV.
  // Blank unit references become zero, and all six cells participate.
  if (values.some(value => value == null)) {
    return { average: null, minimum: null, maximum: null, rsdPercent: null };
  }
  const fractions = values.map(fraction);
  const sum = fractions.reduce(add, { top: 0n, bottom: 1n });
  const average = rounded({ top: sum.top, bottom: sum.bottom * 6n }, 18).replace(/\.?0+$/, "");
  const compare = (left, right) => left.top * right.bottom < right.top * left.bottom;
  const minimum = fractions.reduce((min, value) => compare(value, min) ? value : min);
  const maximum = fractions.reduce((max, value) => compare(max, value) ? value : max);
  return {
    average,
    minimum: rounded(minimum, 18).replace(/\.?0+$/, ""),
    maximum: rounded(maximum, 18).replace(/\.?0+$/, ""),
    rsdPercent: calculateRsd(values),
  };
}
function minutes(point) {
  const value = Number(point.timeValue ?? point.timeHours);
  return point.timeUnit === "minutes" ? value : value * 60;
}
export function calculateReportResults(report) {
  const result = structuredClone(report);
  if (result.standard?.readings?.length === 5) result.standard.averageArea = averageStandardArea(result.standard.readings);
  const completeStandards = averageStandardArea(result.standard?.readings ?? []) != null;
  if (result.standard2) {
    result.standard2.averageArea = averageStandardArea(result.standard2.readings ?? [], 2);
  }
  result.similarityFactor = completeStandards ? calculateSimilarityFactor(
    result.standard.averageArea, result.standard2?.averageArea,
    result.weightsAndDilutions?.Ws, result.standard2?.weightsAndDilutions?.Ws
  ) : null;
  const standardAreas = (result.standard?.readings ?? []).map(row => row.area);
  if (result.standard) result.standard.rsdPercent = completeStandards ? calculateRsd(standardAreas) : null;
  for (const bracket of result.bracketingStandards ?? []) {
    const area = decimal(bracket.area);
    bracket.rsdPercent = completeStandards && area?.integer > 0n
      ? calculateRsd([...standardAreas, bracket.area], 0) : null;
  }
  const exactDn = new Map();
  for (const point of result.timePoints ?? []) {
    const areas = point.readings ? Object.fromEntries(UNIT_NUMBERS.map(unit => {
      const rows = point.readings.filter(row => Number(row.unit) === unit);
      return ["unit" + unit, rows.length === 1 ? rows[0].area : null];
    })) : point.testAreas ?? {};
    const raw = Object.fromEntries(UNIT_NUMBERS.map(unit=>["unit"+unit,
      dnFraction(areas["unit"+unit],result.standard?.averageArea,result.weightsAndDilutions)]));
    exactDn.set(point,raw);
    point.drugDissolvedPercent = Object.fromEntries(UNIT_NUMBERS.map(unit => [
      "unit" + unit, raw["unit"+unit] ? rounded(raw["unit"+unit],1) : null,
    ]));
    point.correctionFactors = Object.fromEntries(UNIT_NUMBERS.map(unit => {
      const factor=correctionFraction(raw["unit"+unit],result.weightsAndDilutions?.Tv);
      return ["unit"+unit,factor ? rounded(factor,3) : null];
    }));
  }
  const ordered = [...(result.timePoints ?? [])].sort((a, b) => minutes(a) - minutes(b));
  const ready = dnInputsReady(result);
  function hasUnit(point, unit) {
    return point.readings ? point.readings.some(row => Number(row.unit) === unit)
      : point.testAreas?.["unit" + unit] != null && String(point.testAreas["unit" + unit]).trim() !== "";
  }
  function worksheetDn(point, unit) {
    return hasUnit(point, unit) ? exactDn.get(point)["unit" + unit] : {top:0n,bottom:1n};
  }
  for (const [index, point] of ordered.entries()) {
    const earlier = ordered.slice(0, index);
    const hasResult = ready && Object.values(point.drugDissolvedPercent).some(value => value != null);
    point.correctedResults = {units:Object.fromEntries(UNIT_NUMBERS.map(unit=>{
      const corrected=hasResult ? correctedFraction(worksheetDn(point,unit),
        earlier.map(previous=>worksheetDn(previous,unit)),result.weightsAndDilutions?.Tv) : null;
      return ["unit"+unit,corrected ? rounded(corrected) : null];
    }))};
    Object.assign(point.correctedResults, resultStatistics(point));
  }
  return result;
}
// Keep existing callers compatible; the calculation now fills every result.
export const calculateReportDn = calculateReportResults;
export function extractionFullySubmitted(reports) {
  return reports.length > 0 && reports.every(report =>
    Boolean(report.savedId) && (report.reportType==="assay"?report.tests?.some(row=>row.readings?.length>0):report.timePoints?.some(point => point.readings?.length > 0))
  );
}
