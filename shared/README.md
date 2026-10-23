# Shared report logic

This folder is used by the React frontend and Express backend. Include `shared/`
alongside `backend/` when deploying the backend; it has no npm dependencies.

`dissolution.js` calculates Dn with decimal integer arithmetic, rounding the final
result to one decimal place as in the supplied sheet. Missing formula inputs leave
Dn blank. The backend recalculates all results before saving and when loading or
exporting existing reports, independently of client values. Reading old reports
does not modify them in the database.

New report submissions require positive P, Ws, V1-V5, Tv, L and S.A. values,
plus nonblank Analysed by and Checked by names. These rules are enforced in
the form and Mongoose schema. Other metadata and sign-off dates remain optional.
`batchNo` is the editable, reviewed label used in report displays and exports;
`sourceBatchNo` preserves the original extracted label for source validation.
`reportNames.js` recognizes the documented and legacy standard, bracket,
dissolution and assay names. Dissolution prefill uses a `sourceReportKey` for each
batch/condition/pack combination; it remains stable when a batch label is edited.
This key also identifies the exact report in the common mapping editor. Condition
and pack are displayed and exported, so separate stability readings never share
an observation cell accidentally. Assay records remain extraction-only.

`calculateReportResults` also calculates correction factors (`Dn * 10 / Tv`,
using the workbook's 10 mL withdrawal), and corrected results (current Dn plus
each earlier time point's correction for the same unit). Time points are compared
chronologically across minutes and hours. The first corrected result is Dn with
no earlier correction. To match sheet `030-A-012` exactly, the 24-hour row includes
the 4-hour correction twice, as written in B53:D53. The same durations expressed
in minutes use the same references.

Corrected values retain 18 decimal places of precision for calculation/storage;
units, AVG, MIN and MAX display whole numbers with half-up rounding, like Excel's
`0` number format. %RSD displays two decimals. Excel exports retain the underlying
fractional values, with the same cell number formats. AVG/MIN/MAX/sample %RSD use
all six **unrounded** corrected cells. Unused unit references produce zero, exactly
as the workbook's formulas do, and participate in those statistics. The raw test
AREA and Dn cells for unused units stay blank. Missing necessary inputs for a
measured unit keep dependent calculations blank rather than becoming zero.

Standard %RSD uses the five complete standard readings. Each B.Standard %RSD
uses those same five readings plus that single B.Standard AREA, exactly as
`STDEV(standards, bracket) * 100 / AVERAGE(standards, bracket)` in Excel. %RSD
displays two decimals and remains blank without enough values or a positive mean.

`reportLayout.js` provides field names and table definitions used by the report
display and PDF/Excel exports. Each Excel report occupies its own worksheet; PDF
reports include observation and corrected-result pages. Export endpoints apply
the same product, batch and analysis-date filter as the report list.
