// Treat report dates as calendar dates, without local-time-zone conversion.
export function toIsoDate(value) {
  const text = value instanceof Date
    ? Number.isFinite(value.getTime()) ? value.toISOString() : ""
    : String(value ?? "").trim();
  const display = text.match(/^(\d{2})-(\d{2})-(\d{4})$/);
  const iso = display ? `${display[3]}-${display[2]}-${display[1]}`
    : /^\d{4}-\d{2}-\d{2}(?:T.*)?$/.test(text) ? text.slice(0, 10) : "";
  if (!iso || iso.startsWith("0000-")) return "";
  const date = new Date(iso + "T00:00:00.000Z");
  return Number.isFinite(date.getTime()) && date.toISOString().slice(0, 10) === iso ? iso : "";
}

export function dateText(value) {
  // const iso= new Date(value).toISOString().split("T")[0];
  const iso = toIsoDate(value).split("-").reverse().join("-");
  return iso ;
}
