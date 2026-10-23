// Parse metadata without rewriting the original instrument variable name.
const separators = String.raw`[\s_.-]*`;
const standard = new RegExp(String.raw`^(?:STD|STANDARD)(?:[\s_.-]+SOLUTION)?${separators}(\d+)$`, "i");
const bracket = new RegExp(String.raw`^(?:B[\s_.-]*(?:STD|STANDARD)|BKT[\s_.-]*(?:STD|STANDARD)|BRACKET(?:ING)?[\s_.-]+(?:STD|STANDARD)(?:[\s_.-]+SOLUTION)?)${separators}(\d+)$`, "i");
const dissolution = /^(?<prefix>.+?)[_-](?<time>\d+(?:\.\d+)?)\s*(?<timeUnit>hours?|hrs?|h|minutes?|mins?|m)[_-](?<unit>\d+)(?:\s*\([^)]*\))?$/i;
const packSuffix = /(?:^|[_-])(?<pack>Glass[\s_]+bottle|HDPE[\s_]+bottle|PVC\s*\/\s*ACLAR|ALU\s*\/\s*ALU)$/i;

function sampleMetadata(prefix) {
  const knownBatch = prefix.match(/^\d+(?:[-_][A-Za-z]+[-_]\d+)?(?=$|[-_])/);
  let batchNo, remainder;
  if (knownBatch) {
    batchNo = knownBatch[0];
    remainder = prefix.slice(batchNo.length).replace(/^[-_]+/, "");
  } else {
    const marker = prefix.search(/[-_](?:Initial|RT|\d+(?:\.\d+)?M[-_]\d+C)(?=$|[-_/])/i);
    batchNo = marker < 0 ? prefix : prefix.slice(0, marker);
    remainder = marker < 0 ? "" : prefix.slice(marker + 1);
  }
  const packMatch = remainder.match(packSuffix);
  let pack = "";
  if (packMatch) {
    const key = packMatch.groups.pack.replace(/[\s_]+/g, " ").replace(/\s*\/\s*/g, "/").toUpperCase();
    pack = {"GLASS BOTTLE":"Glass bottle", "HDPE BOTTLE":"HDPE bottle", "PVC/ACLAR":"PVC/ACLAR", "ALU/ALU":"ALU/ALU"}[key];
    remainder = remainder.slice(0, packMatch.index).replace(/[-_]+$/, "");
  }
  let condition = remainder.replace(/^[-_]+|[-_]+$/g, "").trim();
  if (/^initial$/i.test(condition)) condition = "Initial";
  if (/^rt$/i.test(condition)) condition = "RT";
  const stability = condition.match(/^(\d+(?:\.\d+)?M)[_-](\d+C)(?:\s*\/\s*(\d+)%\s*(?:RH)?)?$/i);
  if (stability) condition = stability[1].toUpperCase() + "-" + stability[2].toUpperCase() +
    (stability[3] ? "/" + stability[3] + "%RH" : "");
  return {batchNo:batchNo.trim(), condition, pack};
}

export function parseVariableName(value) {
  const name = String(value ?? "").trim().replace(/[‐‑‒–—]/g, "-").replace(/\s*([_\/-])\s*/g, "$1");
  let match = name.match(bracket);
  if (match) return {kind:"bracket", number:Number(match[1])};
  match = name.match(standard);
  if (match) return {kind:"standard", number:Number(match[1])};
  if (/^(?:blank|diluent|media|medium)(?:[\s_.-].*)?$/i.test(name)) return {kind:"blank"};
  match = name.match(dissolution);
  if (match) {
    return {kind:"dissolution", ...sampleMetadata(match.groups.prefix),
      timeValue:Number(match.groups.time),timeUnit:/^m/i.test(match.groups.timeUnit)?"minutes":"hours",
      unit:Number(match.groups.unit)};
  }
  // Assay names have no sampling time. Never invent a zero-hour dissolution row.
  const preparation = name.match(/^(?<prefix>.+?)--(?<preparation>\d+)$/);
  if (preparation) return {kind:"assay", ...sampleMetadata(preparation.groups.prefix),
    preparation:Number(preparation.groups.preparation)};
  if (/^\d+(?:[-_][A-Za-z]+[-_]\d+)?$/.test(name)) return {kind:"assay", ...sampleMetadata(name)};
  return null;
}

export function sourceReportKey({batchNo, condition = "", pack = ""}) {
  return [batchNo,condition,pack].map(value=>encodeURIComponent(value)).join("|");
}
export const reportKey = report => report.sourceReportKey ?? report.sourceBatchNo ?? report.batchNo;
export const reportLabel = report => [report.batchNo,report.condition,report.pack].filter(Boolean).join(" · ");
