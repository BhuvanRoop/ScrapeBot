import assert from "node:assert/strict";
import {test} from "node:test";
import {dateText,toIsoDate} from "../../shared/dates.js";

test("dates display DD/MM/YYYY while legacy hyphen and ISO dates remain readable",()=>{
  for(const input of ["2026-12-04","2026-12-04T12:30:00Z","04-12-2026","04/12/2026",new Date("2026-12-04")]){
    assert.equal(dateText(input),"04/12/2026");assert.equal(toIsoDate(input),"2026-12-04");
  }
  assert.equal(dateText("04/12/"),"04/12/");assert.equal(dateText(""),"");
  for(const invalid of ["31/02/2026","04/13/2026","01/02-2026","29/02/2025"])assert.equal(toIsoDate(invalid),"");
  assert.equal(toIsoDate("29/02/2028"),"2028-02-29");
});
