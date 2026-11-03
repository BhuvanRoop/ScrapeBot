import {dateText} from "../../../shared/dates.js";

// Native date inputs require ISO values and choose their display format from
// browser locale. Report dates must consistently display and accept DD-MM-YYYY.
export default function DateInput({value, ...props}) {
  return <input {...props} type="date" value={dateText(value)}
    placeholder="DD-MM-YYYY" pattern="[0-9]{2}-[0-9]{2}-[0-9]{4}"
    maxLength={10} title="Enter a valid date in DD-MM-YYYY format" />;
}
