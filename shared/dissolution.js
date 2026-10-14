export const UNIT_NUMBERS = [1, 2, 3, 4, 5, 6];
export const DILUTION_FIELDS = ["P", "Ws", "V1", "V2", "V3", "V4", "V5", "Tv", "L"];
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
export function averageStandardArea(readings = []) {
  if (readings.length !== 5 || new Set(readings.map(row => Number(row.inj))).size !== 5 ||
    readings.some(row => ![1, 2, 3, 4, 5].includes(Number(row.inj)))) return null;
  const values = readings.map(row => decimal(row.area));
  if (values.some(value => !value || value.integer <= 0n)) return null;
  const scale = Math.max(0, ...values.map(value => value.scale));
  const sum = values.reduce((total, value) => total + value.integer * 10n ** BigInt(scale - value.scale), 0n);
  return decimalText(sum * 2n, scale + 1);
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
// Round only the final value to the sheet's one-decimal format.
export function calculateDn(area, average, weights, places = 1) {
  const numerator = [area, weights?.Ws, weights?.V2, weights?.Tv, weights?.V5, weights?.P].map(decimal);
  const denominator = [average, weights?.V1, weights?.V3, weights?.L, weights?.V4].map(decimal);
  if (numerator.some(value => !value) || denominator.some(value => !value || value.integer <= 0n) ||
    numerator.slice(1).some(value => value.integer <= 0n)) return null;
  let top = numerator.reduce((total, value) => total * value.integer, 1n);
  let bottom = denominator.reduce((total, value) => total * value.integer, 1n);
  const power = places + denominator.reduce((total, value) => total + value.scale, 0) -
    numerator.reduce((total, value) => total + value.scale, 0);
  if (power >= 0) top *= 10n ** BigInt(power);
  else bottom *= 10n ** BigInt(-power);
  return decimalText((top + bottom / 2n) / bottom, places, true);
}
export function calculateReportDn(report) {
  const result = structuredClone(report);
  if (result.standard?.readings?.length === 5) result.standard.averageArea = averageStandardArea(result.standard.readings);
  for (const point of result.timePoints ?? []) {
    const areas = point.readings ? Object.fromEntries(UNIT_NUMBERS.map(unit => {
      const rows = point.readings.filter(row => Number(row.unit) === unit);
      return ["unit" + unit, rows.length === 1 ? rows[0].area : null];
    })) : point.testAreas ?? {};
    point.drugDissolvedPercent = Object.fromEntries(UNIT_NUMBERS.map(unit => [
      "unit" + unit, calculateDn(areas["unit" + unit], result.standard?.averageArea, result.weightsAndDilutions),
    ]));
  }
  return result;
}
export function extractionFullySubmitted(reports) {
  return reports.length > 0 && reports.every(report =>
    Boolean(report.savedId) && report.timePoints?.some(point => point.readings?.length > 0)
  );
}
